"""Build face_live/face_live.apk with the Android SDK tools and a JDK, without Gradle.

python android/build.py <build-tools folder> <platform folder with android.jar>
The APK is signed with android/debug.keystore (made on first use). Keep that file and never publish it: Android
only accepts an update signed with the same key. A Play Store release needs a private key of its own.
Every build is a new version, written to face_live/face_live.json: this is how installed apps notice an update.
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADDON = HERE.parent / "face_live"
tools, platform = map(Path, sys.argv[1:3])
jar = platform / "android.jar"


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def jdk(name):
    return shutil.which(name) or sys.exit(f"{name} was not found: install a JDK")


def repo():
    """owner/name of this project on GitHub, where the app looks for updates. Empty while it is not there."""
    git = shutil.which("git")
    link = git and subprocess.run([git, "-C", HERE, "remote", "get-url", "origin"], capture_output=True, text=True).stdout
    found = re.search(r"github\.com[:/]([\w.-]+/[\w.-]+?)(\.git)?/?\s*$", link or "")
    return found[1] if found else ""


version = ADDON / "face_live.json"
code = json.loads(version.read_text("utf-8"))["code"] + 1
app = {"code": code, "name": f"1.{code - 1}", "repo": repo()}
key = HERE / "debug.keystore"
if not key.exists():
    print("Making a new key. Phones that have the app with another key must uninstall it first.")
    run(jdk("keytool"), "-genkeypair", "-keystore", key, "-storepass", "android", "-keypass", "android", "-alias",
        "androiddebugkey", "-keyalg", "RSA", "-keysize", "2048", "-validity", "10000", "-dname", "CN=Face Live")
with tempfile.TemporaryDirectory() as folder:
    out = Path(folder)
    for part in ("classes", "dex", "assets"):
        (out / part).mkdir()
    for file in (HERE / "assets" / "index.html", ADDON / "tracker.js", ADDON / "lessons.js", ADDON / "fit.js", ADDON / "reader.js", ADDON / "reader.bin", ADDON / "lessons.webp"):
        shutil.copy(file, out / "assets")
    (out / "assets" / version.name).write_text(json.dumps(app), "utf-8")
    run(tools / "aapt2", "compile", "--dir", HERE / "res", "-o", out / "res.zip")
    run(tools / "aapt2", "link", "-I", jar, "--manifest", HERE / "AndroidManifest.xml",
        "--version-code", code, "--version-name", app["name"], "-A", out / "assets",
        "-o", out / "base.apk", out / "res.zip", "--java", out / "gen")
    run(jdk("javac"), "--release", "11", "-Xlint:-options", "-classpath", jar, "-d", out / "classes",
        *(HERE / "src").rglob("*.java"))
    java = jdk("java")
    run(java, "-cp", tools / "lib" / "d8.jar", "com.android.tools.r8.D8", "--release", "--min-api", "26",
        "--lib", jar, "--output", out / "dex", *(out / "classes").rglob("*.class"))
    # aapt2 leaves room for the code: add classes.dex, align, sign.
    with zipfile.ZipFile(out / "base.apk", "a", zipfile.ZIP_DEFLATED) as apk:
        apk.write(out / "dex" / "classes.dex", "classes.dex")
    run(tools / "zipalign", "-f", "4", out / "base.apk", out / "aligned.apk")
    run(java, "-jar", tools / "lib" / "apksigner.jar", "sign", "--ks", key, "--ks-pass", "pass:android", "--v4-signing-enabled", "false",
        "--out", ADDON / "face_live.apk", out / "aligned.apk")
version.write_text(json.dumps(app) + "\n", "utf-8")
print("version", app["name"], "- looks for updates in Blender" + (f" and at github.com/{app['repo']}" if app["repo"] else ""))
print("built", ADDON / "face_live.apk", (ADDON / "face_live.apk").stat().st_size, "bytes")
