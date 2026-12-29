# SPDX-License-Identifier: GPL-3.0-or-later
"""Newer versions of the add-on, from the releases of the project on GitHub."""
import json
import re
import shutil
import urllib.request
from pathlib import Path

from .mcp_server import VERSION

SITE = "https://github.com"
REPO = json.loads(Path(__file__).with_name("face_live.json").read_text("utf-8"))["repo"]  # owner/name, set by android/build.py


def newer():
    """Number of the latest release when it is newer than this add-on, otherwise an empty text."""
    with urllib.request.urlopen(f"{SITE}/{REPO}/releases/latest", timeout=10) as page:
        found = re.search(r"/releases/tag/v(\d+)\.(\d+)\.(\d+)$", page.url)  # GitHub forwards to the latest one
    if found and tuple(map(int, found.groups())) > tuple(map(int, VERSION.split("."))):
        return ".".join(found.groups())
    return ""


def download(version, folder):
    file = Path(folder) / f"AnimationNoPro-{version}.zip"
    with urllib.request.urlopen(f"{SITE}/{REPO}/releases/download/v{version}/{file.name}", timeout=30) as source, file.open("wb") as target:
        shutil.copyfileobj(source, target)
    return file
