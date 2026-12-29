# Face Live

Motion capture of face, head, body, arms, hands, fingers, legs and feet for Blender 4.5 and later (tested on 5.0.1, 5.2 and 5.3), with its own Android app and two ready characters.

## Install, update, uninstall
- **Install:** download the `face_live` zip of the [latest release](https://github.com/Pquisjrusyer/AnimationNoPro/releases/latest), then Preferences > Get Extensions > Install from Disk. The **Face Live** panel is in the 3D View sidebar (N key).
- **Android app:** download [face_live.apk](https://github.com/Pquisjrusyer/AnimationNoPro/releases/latest/download/face_live.apk) on the phone, open it and allow the installation. Or get it from Blender by QR code, see below.
- **Update:** when a newer version is on GitHub, an **Update** button appears at the top of the panel. **Check for Updates** is at the bottom. Both need Preferences > System > Network > Allow Online Access. Live stops, the scene and its takes stay. The add-on looks once when Blender starts. The phone app has its own button, see below.
- **Uninstall:** Preferences > Get Extensions > Installed > Face Live > arrow on the right > Uninstall. The Add-ons tab only switches extensions on and off.

## Quick start with a sample character
1. In the **Face Live** panel press **Sample Man** or **Sample Woman**.
2. Press **Android App (Wi-Fi)** and connect the phone (see below). The character now moves with your face and head.
3. In the app turn on **Body** for the whole body, arms, hands and fingers and **Voice** to record your voice. Press **Teach** once, so that cheeks, nose, jaw and tongue are captured too (see below). Look relaxed into the camera and press **Neutral**. With Body on a countdown gives you time to step back: stand straight, with your feet in the picture.
4. Press the red button, act, press it again. The take plays at once, over and over, with your voice. **Back to live** in the app or in Blender returns to the live face.
5. Every recording is kept in the list under **Takes**: click to choose, double-click to rename, the trash button deletes. **Export Video** saves the chosen take as MP4 with its voice, seen the way the 3D View shows it.

## Workflow with your own model
1. **Model:** choose the face mesh (facing -Y), and the eyes, lower teeth and tongue if they are separate objects. For head rotation choose the head object, or the armature and its head bone. With an armature, **Move Body** also moves neck and spine with the head, and shoulders, arms, hands, fingers, hips, legs and feet with the camera. It knows the bone names of Unreal, Mixamo, Rigify, MakeHuman, Character Creator and VRoid rigs. Bones driven by a control rig do not follow; use the deform armature.
2. **Shape Keys or Bone Poses:** Place Landmarks, then Generate 52 Shape Keys, or Generate 52 Bone Poses when the face only has bones. Skip this when the model already has ARKit shape keys. Sections 2 and 3 are folded at first; click their titles.
3. **Expressions:** choose an expression, move the handles, Save. On a bone face: Show Pose, move the bones, Save Pose. The + button adds expressions beyond the 52, also correctives that follow two channels together.
4. **Capture:** from a video file, a webcam, the RGB MoCap window, a phone or a Live Link Face CSV.
5. **Takes:** choose a take, set gain, smoothing, key reduction and channel mapping, then Retarget to Model.
6. **Control Rig:** animate by hand or fix the capture. Bake Rig to Shape Keys before exporting FBX or glTF.

The capture page needs Chrome or Edge. The page and the Android app download the MediaPipe face detector (13 MB) once, and the body and hand detectors (14 MB) when Body is first turned on, and then work without internet. Pictures stay on the device; only expression values, joint positions of body and hands and, with Voice on, the sound of recordings are sent to Blender.

## Teach your face
The detector alone sees jaw, smile, pucker and blinks well, brows and lips only a little, and cheeks, nose, sideways jaw and tongue not at all. It can learn them from you: press **Teach** in the app (**Teach your face** on the capture page), then **Start**, and copy the 29 pictures as strongly as you can. It takes 90 seconds.

- A green mark means learned. An orange **!** means that it looked too much like your other faces: press that picture and do it stronger. Until then it moves less exactly.
- Left and right may be mixed up, the app notices.
- The device remembers your face. In other light press **Neutral** again; when that is not enough, teach again. Another person has to **Start over**.
- A video starts with nothing learned, because it may show anyone. Move to a picture with the relaxed face and press the first lesson, then do the same for the expressions you need. More pictures of an expression make it better.

In a test with the two sample characters acting freely, how well 43 values followed the truth rose from 0.34 to 0.70 (1 is perfect), and false movement fell from 0.07 to 0.02. After the light changed and Neutral was pressed it was 0.56. Mouth corners down, lips pressed, looking down and jaw forward stay the weakest. Real faces were not measured.

## Body, legs and walking
Put the phone upright on something steady, at hip to chest height, and stand back until your feet are in the picture. Face the camera, stand straight and press **Neutral**: this tells Face Live how the camera is tilted and where you stand. From then on trunk, hips, legs and feet follow you, and the character walks where you walk. When knees or feet leave the picture, the legs stand still and the trunk no longer bows; shoulders and arms go on. In a selfie only shoulders, arms and hands are captured.

Tested with films of both sample characters, for which the true pose is known, standing 3.3 m away. Mean error in degrees after Neutral:

| | man | woman, camera tilted by 10 degrees |
|---|---|---|
| hips, shoulders | 6, 5 | 6, 7 |
| trunk | 9 | 7 |
| thighs, shins, feet | 11, 10, 9 | 8, 9, 7 |
| upper arms, forearms | 15, 17 | 14, 15 |

The place on the floor was off by 11 cm on average. Standing, leaning and stepping aside are the most exact. Less exact: a leg kicked towards the camera (up to 64 degrees off), deep squats (thighs 13 to 22 degrees and the place up to 31 cm off on average), and everything while you stand sideways, because one arm and one leg are hidden. Deep bows come out too shallow. The person was not a real one, and jumping was only tried with made-up numbers.

## Arms, hands and fingers
Stand back until shoulders and hands are in the picture. One camera cannot measure depth well: in a test with known poses the arms were off by 10 to 17 degrees on average, and by up to 40 while they pointed at the camera. Hands were off by 25 degrees and fingers by 20 to 28 degrees on average. Palm, back and every single finger are told apart; a fist looks a little too open, the thumb is the least exact, and a hand seen from its edge can flip for a moment. Bending forward is only captured while the legs are in the picture. Keep both elbows and wrists in the picture: a hand without its arm is ignored, a hand that is hidden for half a second relaxes, and arms that leave the picture hang down. With Body on the phone has more to do and sends about half as many frames per second, so leave it off when you only need the face.

## Android app
Phone and computer must be in the same Wi-Fi network.
1. In Blender press **Android App (Wi-Fi)**. A QR code appears in the panel. When Windows asks, allow Blender on private networks.
2. First time: scan the code with the phone's camera. The page that opens has the app and a button to connect. With the app already installed from the release, go on with 3.
3. After that: open the app, press **Scan QR code**. The phone is remembered, so the next time the app connects by itself as soon as **Android App (Wi-Fi)** is pressed.

The camera does not work? Type the address and the code below the QR code. With a USB cable and USB debugging, **Android App (USB)** installs the app, opens it and connects it (needs `adb`).

**Updates:** when the connected Blender, or the project on GitHub, has a newer app, a bar with an **Update** button appears at the top. The button is also under **Settings**. The app downloads the new version and Android asks before it installs it; the first time it also asks to allow installs from Face Live. Pairing and the taught face are kept. Version 1.3 and older have no such button, and 1.4 only sees updates in Blender: install once from the QR code page.

To make Blender forget all paired phones, delete `.face_live/phones.json` in your user folder.

## iPhone
Press **iPhone App** in Blender, then use one of these apps in the same Wi-Fi network:
- **Live Link Face** (free, Epic Games): add the address shown in the panel as a target, port 11111, ARKit mode.
- **iFacialMocap** or **Facemotion3d:** first type the address that the app shows into iPhone Address.

## Connect Claude
1. Press **Connect Claude** in the panel. The setup command is copied to the clipboard.
2. Paste it into a terminal (once per installation), then start a new Claude Code session.
3. Press **Connect Claude** again each time Blender starts. Stop Live ends Claude's access.

Claude can only call the tools in `face_live/remote.py`. It cannot run arbitrary code in Blender, and it is not reachable from the network.

## Development
```
blender -b --factory-startup --python-exit-code 1 --python test_face_live.py
blender -b --factory-startup --python-exit-code 1 --python test_extras.py
blender -b --factory-startup --python-exit-code 1 --python test_phone.py
blender -b --factory-startup --python-exit-code 1 --python test_samples.py
blender -b --factory-startup --python-exit-code 1 --python test_update.py
python android/build.py android-sdk/android-15 android-sdk/android-35
blender --command extension build --source-dir face_live
```
`android/build.py` needs a JDK, and Google's Android build-tools 35 and platform 35 unpacked in `android-sdk/`. It writes `face_live/face_live.apk`; run it after changing `android/`, `face_live/tracker.js`, `face_live/lessons.js` or `face_live/lessons.webp`.

### Publish an update
1. Raise `version` in `face_live/blender_manifest.toml`. The add-on compares it with the latest release.
2. When something of the app changed, run `android/build.py` (see above). Each build gets the next number, written to `face_live/face_live.json`.
3. Run the tests and build the zip.
4. Commit, push to `main` and publish the zip and the app. The tag is `v` and the version. Add the app also when it did not change: the download link above always leads to the latest release.
```
git push
gh release create vX.Y.Z face_live-X.Y.Z.zip "face_live/face_live.apk#Face Live app for Android (face_live.apk)" --generate-notes
```
Phones are offered the app as soon as `face_live/face_live.apk` and `face_live/face_live.json` are on `main`, or when they connect to a Blender with the new add-on. Blender offers the add-on as soon as the release is there. The project must be public for both.

**Never publish `android/debug.keystore`** (`.gitignore` leaves it out) and keep a copy in a safe place. Phones only accept updates signed with this key: without it every phone has to uninstall the app first, and anyone who has it can sign an app that phones accept as an update.

`samples/build.py` makes `face_live/sample_man.blend` and `sample_woman.blend` with MPFB, the MakeHuman add-on for Blender. Run it only to change the characters.

## Licenses
Add-on and app: GPL-3.0-or-later. Sample characters: made from MakeHuman assets, CC0, free to use for anything. The detectors are MediaPipe models by Google, Apache 2.0, downloaded when first used.
