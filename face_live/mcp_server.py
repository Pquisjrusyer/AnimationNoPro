# SPDX-License-Identifier: GPL-3.0-or-later
"""MCP server (stdio) that lets Claude use AnimationNoPro in a running Blender. Standard library only."""
import json
import sys
import tomllib
import urllib.error
import urllib.request
from pathlib import Path

VERSION = tomllib.loads(Path(__file__).with_name("blender_manifest.toml").read_text("utf-8"))["version"]
CONTROL = Path.home() / ".face_live" / "control.json"
NUM, STR, BOOL = {"type": "number"}, {"type": "string"}, {"type": "boolean"}
VIEW = {"type": "string", "enum": ["front", "left", "right", "front_left"]}
FRAME = {"type": "array", "items": NUM, "minItems": 4, "maxItems": 4, "description": "frame returned by capture"}


def tool(name, description, required=(), /, **properties):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": properties, "required": list(required)}}


TOOLS = [
    tool("status", "Scene objects, chosen model parts, missing landmarks, takes, settings and the state of the job (video or find_landmarks). Call first."),
    tool("setup", "Choose the model parts by object name and set options. The face must look along -Y, Z up. "
         "Empty string clears a part. smoothing 0-0.95; reduce is keyframe reduction tolerance (0 keeps all, 0.01 is safe). "
         "body: neck and spine follow the head, shoulders, arms, hands, fingers and, when the feet are in the picture, hips and legs follow the camera (needs head and head_bone).",
         face=STR, eye_left=STR, eye_right=STR, teeth=STR, tongue=STR, head=STR, head_bone=STR,
         gain=NUM, smoothing=NUM, reduce=NUM, mirror=BOOL, strength=NUM, body=BOOL),
    tool("sample", "Add a ready character with all 52 expressions and a body rig, and choose it as the model.", ["character"],
         character={"type": "string", "enum": ["man", "woman"]}),
    tool("capture", "768x768 orthographic picture of the face at rest. Pass expression to show one expression at full strength, or "
         "frame_number for a frame of the animation. crop=[left,top,right,bottom] pixels zooms into the picture taken with "
         "`frame`. Returns the frame needed by place_landmarks. In front view the character's left is on the picture's right.",
         view=VIEW, frame=FRAME, crop={"type": "array", "items": NUM, "minItems": 4, "maxItems": 4},
         expression=STR, frame_number={"type": "integer"}),
    tool("find_landmarks", "Find all landmarks on a human face without help. Opens a browser page that looks at pictures of the model. "
         "Call status until its job is done or in error, then check landmark_pixels with capture and move wrong ones with place_landmarks."),
    tool("place_landmarks", "Place landmarks from pixel positions read off a capture with the same view and frame. Zoom on "
         "eyes and mouth first for accuracy. Center: lip_up, lip_low (inner edges), chin. Per side, mirrored when given without "
         "suffix: corner, lip_up_side, lip_low_side, nostril, cheek, eye_in, eye_out, lid_up, lid_low (lid edges), brow_in, "
         "brow_out, jaw (hinge in front of the ear, best from the left view). Add _Left or _Right to place one side only.",
         ["points", "frame"], view=VIEW, frame=FRAME,
         points={"type": "object", "additionalProperties": {"type": "array", "items": NUM, "minItems": 2, "maxItems": 2}}),
    tool("generate_shape_keys", "Create the 52 ARKit shape keys from the landmarks. Existing keys are kept unless overwrite is "
         "true, which destroys hand sculpting on them: ask the user first.", overwrite=BOOL),
    tool("adjust_expression", "Reshape one ARKit expression by moving landmarks. moves: {landmark: [x, y, z]} in mouth widths, "
         "world axes (+X character's left, -Y forward, +Z up). Unlisted landmarks pin the skin. mirror also updates the other side.",
         ["expression", "moves"], expression=STR, mirror=BOOL, radius=NUM,
         moves={"type": "object", "additionalProperties": {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}}),
    tool("generate_bone_poses", "For a face moved by bones instead of shape keys: make a pose of the face bones for each of the "
         "52 expressions from the landmarks. Needs head (the armature) and head_bone from setup; the face bones are the ones "
         "below it. Existing poses are kept unless overwrite is true: ask the user first.", overwrite=BOOL),
    tool("adjust_bone_pose", "Add to the bone pose of one expression. bones: {name: {move: [x, y, z] in mouth widths, turn: "
         "[x, y, z] in degrees}}, world axes (+X character's left, -Y forward, +Z up; turning +X opens the jaw). mirror also "
         "updates the other side.", ["expression", "bones"], expression=STR, mirror=BOOL,
         bones={"type": "object", "additionalProperties": {"type": "object", "properties": {
             n: {"type": "array", "items": NUM, "minItems": 3, "maxItems": 3} for n in ("move", "turn")}}}),
    tool("custom_expression", "Add or change an expression beyond the 52, with its own shape key or bone pose. follows: the ARKit "
         "channel that drives it; together_with: a second one, multiplied, for corrective shapes. Empty string: only the control "
         "rig drives it. Shape it with adjust_expression or adjust_bone_pose. remove takes it off the list, its shape key stays.",
         ["name"], name=STR, follows=STR, together_with=STR, gain=NUM, remove=BOOL),
    tool("set_channels", "Map ARKit channels to the model's own shape key names and set per-channel gain.", ["channels"],
         channels={"type": "object", "additionalProperties": {"type": "object", "properties": {"target": STR, "gain": NUM}}}),
    tool("process_video", "Capture a face performance from a video file on this computer. Opens a browser page that detects the "
         "face, stores a take and bakes it on the model at the current frame. neutral_time: second where the face is relaxed. "
         "region: [center_x, center_y, size] as fractions of the picture's width, height and width, to pick one person.",
         ["path"], path=STR, neutral_time=NUM, audio=BOOL,
         region={"type": "array", "items": NUM, "minItems": 3, "maxItems": 3}),
    tool("live", "Live capture: open_page opens the capture page (the user picks the camera or window there), android shows a QR "
         "code for the AnimationNoPro app, iphone listens to Live Link Face or iFacialMocap (address: the iPhone's, needed for "
         "iFacialMocap), neutral takes the relaxed pose, record starts or stops recording, play plays the chosen take or goes back to live.", ["command"], address=STR,
         command={"type": "string", "enum": ["open_page", "android", "iphone", "neutral", "record", "play"]}),
    tool("take_summary", "Range, median and peak time of every channel in a take, to judge the capture.", take=STR),
    tool("retarget", "Bake a stored take on the current model with the current settings. Previous animation stays as a separate "
         "action.", take=STR, start_frame={"type": "integer"}),
    tool("play_take", "Play a stored take on the current model, over and over. live(play) goes back to the live face.", take=STR),
    tool("rig", "Give a model of the user bones, weights and controls, and use it for capture. objects: all its meshes (body, clothes, "
         "eyes, hair), otherwise the ones selected in Blender. use: makes the model the one that is captured, and rigs it first when it "
         "has no bones. turn: turns it to the front (-Y), when use says that it faces another way. controls, mocap: what moves the "
         "model. bake: puts the captured motion on the controls, to change it by hand.", ["action"], objects={"type": "array", "items": STR},
         action={"type": "string", "enum": ["use", "turn", "controls", "mocap", "bake"]}),
    tool("control_rig", "create: slider rig for hand animation, existing animation moves onto it. bake_and_remove: back to plain "
         "shape keys for export.", ["action"], action={"type": "string", "enum": ["create", "bake_and_remove"]}),
]


def call(name, args):
    """Forward one call to Blender. Returns MCP content."""
    try:
        control = json.loads(CONTROL.read_text("utf-8"))
        request = urllib.request.Request(
            f"http://127.0.0.1:{int(control['port'])}/{control['token']}/call",
            json.dumps({"tool": name, "args": args}).encode(), {"Content-Type": "application/json"})
        # Never through a proxy: this is a local address with a secret in it.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=190) as response:
            answer = json.loads(response.read())
    except (OSError, ValueError, KeyError) as error:
        answer = {"error": f"Blender did not answer ({error}). In Blender, open the AnimationNoPro panel and press "
                           "'Connect Claude'."}
    if "error" in answer:
        return {"content": [{"type": "text", "text": answer["error"]}], "isError": True}
    result = answer["result"]
    picture = result.pop("_image", None)
    content = [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]
    if picture:
        content.append({"type": "image", "data": picture, "mimeType": "image/png"})
    return {"content": content}


def handle(message):
    method, params = message.get("method"), message.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2025-06-18"), "capabilities": {"tools": {}},
                "serverInfo": {"name": "animationnopro", "version": VERSION},
                "instructions": "Face mocap in Blender. Usual order: status, setup, capture, place_landmarks, "
                                "generate_shape_keys (or generate_bone_poses), capture each main expression and adjust it, process_video, "
                                "take_summary, capture a few frames, retarget after changing settings."}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": TOOLS}
    if method == "tools/call":
        return call(params.get("name"), params.get("arguments") or {})
    return None


def main():
    for stream in (sys.stdin, sys.stdout):
        stream.reconfigure(encoding="utf-8", newline="\n")
    for line in sys.stdin:
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if not isinstance(message, dict) or "id" not in message or "method" not in message:
            continue  # notifications need no answer
        result = handle(message)
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        reply |= {"error": {"code": -32601, "message": "Method not found"}} if result is None else {"result": result}
        print(json.dumps(reply, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
