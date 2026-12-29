"""The add-on finds a newer version on GitHub, installs it over itself and keeps the scene. A local server plays GitHub.
Run: blender -b --factory-startup --python-exit-code 1 --python test_update.py"""
import re
import sys
import tempfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import bpy

HERE = Path(__file__).parent
folder = Path(tempfile.mkdtemp())


def pack(version):
    file = folder / f"AnimationNoPro-{version}.zip"
    with zipfile.ZipFile(file, "w") as target:
        for source in (HERE / "face_live").rglob("*"):
            if source.name == "blender_manifest.toml":
                target.writestr(source.name, re.sub(r'(?m)^version = ".*"', f'version = "{version}"', source.read_text("utf-8")))
            elif source.is_file() and source.suffix not in (".blend", ".pyc"):
                target.write(source, source.relative_to(HERE / "face_live"))
    return file


class GitHub(BaseHTTPRequestHandler):
    latest = "v1.9.0"

    def do_GET(self):
        path = self.path.removeprefix("/owner/name/releases/")
        file = folder / path.rpartition("/")[2]
        if path == "latest":
            self.send_response(302)
            self.send_header("Location", f"/owner/name/releases/tag/{self.latest}" if self.latest else "/owner/name/releases")
            self.end_headers()
            return
        found = file.is_file() and path == f"download/{self.latest}/{file.name}"
        self.send_response(200 if found or path.startswith("tag/") or path == "/owner/name/releases" else 404)
        self.end_headers()
        self.wfile.write(file.read_bytes() if found else b"page")

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(("127.0.0.1", 0), GitHub)
threading.Thread(target=server.serve_forever, daemon=True).start()
(folder / "extensions").mkdir()
bpy.context.preferences.extensions.repos.new(name="Test", module="face_test", custom_directory=str(folder / "extensions"))
assert bpy.ops.extensions.package_install_files(filepath=str(pack("1.9.0")), repo="face_test", enable_on_install=True) == {"FINISHED"}


def addon():
    module = sys.modules["bl_ext.face_test.face_live"]
    module.update.SITE, module.update.REPO = f"http://127.0.0.1:{server.server_port}", "owner/name"
    return module


def refused(text):
    try:
        bpy.ops.face_live.update()
    except RuntimeError as error:
        assert text in str(error), error
    else:
        raise SystemExit(f"no error: {text}")


old = addon()
props = bpy.context.scene.face_live
props.gain, props.port = 1.7, 19300 + bpy.app.version[0] * 10 + bpy.app.version[1]
bpy.context.preferences.system.use_online_access = False
refused("Allow Online Access")
bpy.context.preferences.system.use_online_access = True
# The same version, an older one, an unknown name and a project without releases are no update. 1.10 is newer than 1.9.
for GitHub.latest, newer in (("v1.9.0", ""), ("v1.8.9", ""), ("nightly", ""), ("", ""), ("v1.10.0", "1.10.0")):
    assert bpy.ops.face_live.update() == {"FINISHED"} and old.State.newer == newer, GitHub.latest
refused("Could not reach GitHub")  # its file is missing
(folder / "AnimationNoPro-1.10.0.zip").write_bytes(b"broken")
old.install_update(folder / "AnimationNoPro-1.10.0.zip", "1.10.0")
assert old.State.message.startswith("Update failed: ") and old is addon() and old.update.VERSION == "1.9.0", "a broken file changes nothing"
pack("1.10.0")
assert bpy.ops.face_live.live() == {"FINISHED"} and old.State.server
timers = []
old.partial = lambda run, *values: timers.append((run, values)) or (lambda: None)
assert bpy.ops.face_live.update() == {"FINISHED"} and old is addon(), "nothing is replaced while the button still runs"
run, values = timers[0]
run(*values)
new = addon()
assert new is not old and new.update.VERSION == "1.10.0" and not new.State.newer and old.State.server is None
assert abs(bpy.context.scene.face_live.gain - 1.7) < 1e-6, "settings stay"
assert "bl_ext.face_test.face_live" in bpy.context.preferences.addons and bpy.ops.face_live.live() == {"FINISHED"}
bpy.ops.face_live.live()
# Installed from disk while it is switched off: Blender still has the parts of the old version in memory.
part = new.live
bpy.ops.preferences.addon_disable(module="bl_ext.face_test.face_live")
bpy.ops.extensions.package_install_files(filepath=str(pack("1.11.0")), repo="face_test", enable_on_install=True)
bpy.ops.preferences.addon_enable(module="bl_ext.face_test.face_live")
assert addon().update.VERSION == "1.11.0" and addon().live is not part and bpy.ops.face_live.live() == {"FINISHED"}
bpy.ops.face_live.live()
server.shutdown()
print("FACE_LIVE_UPDATE_OK")
