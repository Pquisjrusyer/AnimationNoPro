# SPDX-License-Identifier: GPL-3.0-or-later
"""Receive ARKit face tracking from iPhone apps over the local network (UDP).

Live Link Face: binary packets on port 11111. The user enters this computer's address in the app.
iFacialMocap, Facemotion3d: text packets on port 49983, sent once this computer asks the phone for them.
"""
import ipaddress
import math
import re
import select
import socket
import struct
import threading
import time

from mathutils import Euler

from .live import parse_frame
from .shapes import ARKIT, normalize

LIVE_LINK = (
    "eyeBlinkLeft eyeLookDownLeft eyeLookInLeft eyeLookOutLeft eyeLookUpLeft eyeSquintLeft eyeWideLeft "
    "eyeBlinkRight eyeLookDownRight eyeLookInRight eyeLookOutRight eyeLookUpRight eyeSquintRight eyeWideRight "
    "jawForward jawLeft jawRight jawOpen mouthClose mouthFunnel mouthPucker mouthLeft mouthRight mouthSmileLeft "
    "mouthSmileRight mouthFrownLeft mouthFrownRight mouthDimpleLeft mouthDimpleRight mouthStretchLeft "
    "mouthStretchRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthPressLeft mouthPressRight "
    "mouthLowerDownLeft mouthLowerDownRight mouthUpperUpLeft mouthUpperUpRight browDownLeft browDownRight "
    "browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight noseSneerLeft "
    "noseSneerRight tongueOut"
).split()
NAMES = {n.lower(): n for n in ARKIT}
START = b"iFacialMocap_sahuasouryya9218sauhuiayeta91555dy3719|sendDataVersion=v2"
QUIET = 3.0  # seconds without data after which another phone may take over


def head_matrix(x, y, z):
    """Radians about ARKit's axes, which are MediaPipe's too: Y up, Z out of the face. Column-major 4x4."""
    if not all(map(math.isfinite, (x, y, z))):
        raise ValueError("bad angle")
    turn = Euler((x, y, z)).to_matrix().to_4x4()
    return [turn[row][column] for column in range(4) for row in range(4)]


def parse_live_link(data):
    """One packet -> (values, matrix), or None when the app sees no face. Raises ValueError on bad input."""
    try:
        version, size = struct.unpack_from("!Bi", data)
        if version != 6 or not 0 <= size <= 256:
            raise ValueError("unknown packet")
        at = 5 + size
        size, = struct.unpack_from("!i", data, at)
        if not 0 <= size <= 256:
            raise ValueError("unknown packet")
        at += 4 + size
        if len(data) <= at + 16:
            return None
        if data[at + 16] != 61:
            raise ValueError("unknown packet")
        numbers = struct.unpack_from("!61f", data, at + 17)
    except struct.error as error:
        raise ValueError("short packet") from error
    yaw, pitch, roll = numbers[52:55]  # radians; pitch counts the other way round
    return parse_frame({"b": dict(zip(LIVE_LINK, numbers)), "m": head_matrix(-pitch, yaw, roll)})


def parse_facial_mocap(data):
    """mouthSmile_R&32|...|=head#x,y,z,px,py,pz|rightEye#x,y,z|leftEye#x,y,z| with 0-100 and degrees."""
    values, _, turns = data.decode("ascii", "replace").partition("=")
    found = {}
    for item in values.split("|"):
        match = re.fullmatch(r"(\w+)[&-](-?\d+(?:\.\d+)?)", item)
        name = NAMES.get(normalize(match[1])) if match else None
        if name:
            found[name] = float(match[2]) / 100
    if not found:
        raise ValueError("no face values")
    head = re.search(r"head#([^|]*)", turns)
    angles = [math.radians(float(v)) for v in head[1].split(",")[:3]] if head else []
    return parse_frame({"b": found, "m": head_matrix(*angles) if len(angles) == 3 else None})


PORTS = {11111: parse_live_link, 49983: parse_facial_mocap}


HOST = ""  # all network cards; the tests stay on 127.0.0.1


def own_address():
    """This computer's address on the local network. Connecting a UDP socket sends nothing."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.255", 1))
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def own_addresses():
    """All of them, best first: a hotspot or a VPN gives a computer more than one."""
    first = own_address()
    try:
        others = {i[4][0] for i in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        others = set()
    return [first, *sorted(others - {first})]


class Receiver:
    def __init__(self, push, address="", ports=PORTS):
        """push(values, matrix). address: only listen to this phone, and ask it to start (iFacialMocap)."""
        self.address = str(ipaddress.ip_address(address)) if address else ""
        self.push, self.sender, self.heard = push, "", -QUIET
        self.sockets, self.busy, self.closed = {}, [], False
        self.own = own_address()
        for port, parse in ports.items():
            link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                link.bind((HOST, port))
            except OSError:
                link.close()
                self.busy.append(port)
                continue
            self.sockets[link] = parse
        if not self.sockets:
            raise OSError(f"ports {', '.join(map(str, ports))} are in use")
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        asked = -QUIET
        while not self.closed:
            now = time.monotonic()
            if self.address and now - max(asked, self.heard) > 2:
                asked = now
                for link, parse in self.sockets.items():
                    if parse is parse_facial_mocap:
                        try:
                            link.sendto(START, (self.address, 49983))
                        except OSError:
                            pass  # no network yet, asked again soon
            try:
                ready = select.select(list(self.sockets), [], [], 0.25)[0]
            except (OSError, ValueError):
                return  # closed
            for link in ready:
                try:
                    data, (host, _) = link.recvfrom(8192)
                except OSError:
                    continue  # Windows reports an unreachable phone here
                self.receive(host, data, self.sockets[link])

    def receive(self, host, data, parse):
        """Anyone on the network can send here: one known phone at a time, and only well-formed packets."""
        now = time.monotonic()
        if (self.address and host != self.address) or (host != self.sender and now - self.heard < QUIET):
            return
        try:
            frame = parse(data)
        except ValueError:
            return
        self.sender, self.heard = host, now
        if frame:
            self.push(*frame)

    def close(self):
        self.closed = True
        for link in self.sockets:
            link.close()
