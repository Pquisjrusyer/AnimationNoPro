# AnimationNoPro

Rigging, motion capture and animation in one Blender add-on with one panel, for Blender 4.5 and later (tested on 5.0.1, 5.2 and 5.3). It finds the joints of your model, rigs it and paints its weights, then captures face, head, body, arms, hands, fingers, legs and feet with its own Android app, a webcam or a video. Two ready characters are included. Until version 0.10 it was called Face Live.

## Install, update, uninstall
- **Install:** download the `AnimationNoPro` zip of the [latest release](https://github.com/Pquisjrusyer/AnimationNoPro/releases/latest), then Preferences > Get Extensions > Install from Disk. The **AnimationNoPro** panel is in the 3D View sidebar (N key).
- **Android app:** download [AnimationNoPro.apk](https://github.com/Pquisjrusyer/AnimationNoPro/releases/latest/download/AnimationNoPro.apk) on the phone, open it and allow the installation. Or get it from Blender by QR code, see below.
- **Update:** when a newer version is on GitHub, an **Update** button appears at the top of the panel. **Check for Updates** is at the bottom. Both need Preferences > System > Network > Allow Online Access. Live stops, the scene and its takes stay. The add-on looks once when Blender starts. The phone app has its own button, see below.
- **Uninstall:** Preferences > Get Extensions > Installed > AnimationNoPro > arrow on the right > Uninstall. The Add-ons tab only switches extensions on and off.

## Quick start with a sample character
1. In the **AnimationNoPro** panel press **Sample Man** or **Sample Woman**.
2. Press **Android App (Wi-Fi)** and connect the phone (see below). The character now moves with your face and head.
3. In the app turn on **Body** for the whole body, arms, hands and fingers and **Voice** to record your voice. Press **Teach** once, so that cheeks, nose, jaw and tongue are captured too (see below). Look relaxed into the camera and press **Neutral**. With Body on a countdown gives you time to step back: stand straight, with your feet in the picture.
4. Press the red button, act, press it again. The take plays at once, over and over, with your voice. **Back to live** in the app or in Blender returns to the live face.
5. Every recording is kept in the list under **Takes**: click to choose, double-click to rename, the trash button deletes. **Export Video** saves the chosen take as MP4 with its voice, seen the way the 3D View shows it.

## Your own model
Select all meshes of the model (body, clothes, eyes, hair) and press **Use My Model**. A model without bones is rigged first, one that has a rig keeps it. Then it is ready for capture: connect the phone and turn on **Body**. For the face go on with section 3 of the panel, unless the model has ARKit shape keys: **Find Landmarks**, then **Generate 52 Shape Keys**.

### Face, eyes and jaw
**Find Landmarks** puts all 27 points on the face without clicks. The capture page opens, looks at pictures of the model and answers in about 5 seconds; nothing leaves the computer. Check the points and move wrong ones, then generate. **Place Landmarks** is still there for faces that are not recognized.

- The model must look along -Y and have a human face. It was tried on 58 human heads without color or eyes, and all were recognized. On 10 heads whose points are known, lips and eyes were off by 3 to 5 % of the width of the mouth on average, nose, cheeks, chin and jaw hinge by 6 to 9 %. Animals and strong cartoon faces were not tried.
- Eyes, teeth, gums and tongue are found too, as objects of their own or joined with the face. Lashes, brows and beards move with the skin when they are joined with the face (Ctrl+J); as separate objects they stay behind.
- On a model rigged by Auto Rig, Generate also adds the bones `eye_l`, `eye_r` and `jaw` with their weights, for posing by hand and for games. With controls they are in the bone collection **Eyes and Jaw**. The capture itself moves the shape keys, not these bones.

### Auto rig
**Auto Rig** looks at the shape of the model and says what it is: a human, an animal with four legs, a bust (head and shoulders) or a prop. It finds the joints, makes a clean skeleton with the bone names of Unreal, paints the weights on all selected meshes (at most 4 bones per point, as games want it) and builds the controls with Rigify: IK and FK arms and legs, spine, head and fingers. It takes about 10 seconds.

- **Controls** and **Mocap** choose what moves the model: your hand or the capture. Playing a take or recording switches to Mocap.
- **Mocap to Controls** copies the captured motion to the FK controls, one key per frame, so you can change it by hand. The take stays.
- **Turn to Front** appears when the model does not look along -Y.
- **Step by Step** does the same in parts: choose another type of rig, **Move Joints** where they are not right (the other side follows), then **Paint Weights** and **Build Controls** again. The motion on the controls stays.

It works best with a standing human in A or T pose, arms and fingers apart. Measured on 36 human bodies of different build and 20 cartoon bodies, for which the true joints are known: most joints were off by 0.5 to 1.6 % of the height, the worst by 4.6 %. The painted weights moved the skin by 0.15 % of the height away from the hand-made ones on average. Good to know:

- Animals are a starting point: it was only tested with simple animal shapes, check the joints. Birds, and models with more or fewer than four legs, are not known.
- Fingers that touch each other are not found, the hand is then one piece.
- Hair and hats follow the head as one piece. There are no bones for hair or skirts, and those for eyes and jaw come with the expressions of the face.
- After Mocap to Controls the joints are exactly where they were, but a limb may be twisted differently around its own axis, by up to 25 degrees in extreme poses.
- Rigify comes with Blender. Building the controls switches it on in your preferences.

## Every step
1. **Model:** choose the face mesh (facing -Y), and the eyes, lower teeth and tongue if they are separate objects. For head rotation choose the head object, or the armature and its head bone. With an armature, **Move Body** also moves neck and spine with the head, and shoulders, arms, hands, fingers, hips, legs and feet with the camera. It knows the bone names of Unreal, Mixamo, Rigify, MakeHuman, Character Creator and VRoid rigs. Bones driven by a control rig do not follow; use the deform armature.
2. **Rig:** see above.
3. **Shape Keys or Bone Poses:** Find Landmarks (or Place Landmarks by hand), then Generate 52 Shape Keys, or Generate 52 Bone Poses when the face only has bones. Skip this when the model already has ARKit shape keys. Sections 3 and 4 are folded at first; click their titles.
4. **Expressions:** choose an expression, move the handles, Save. On a bone face: Show Pose, move the bones, Save Pose. The + button adds expressions beyond the 52, also correctives that follow two channels together.
5. **Capture:** from a video file, a webcam, the RGB MoCap window, a phone or a Live Link Face CSV.
6. **Takes:** choose a take, set gain, smoothing, key reduction and channel mapping, then Retarget to Model.
7. **Face Controls:** sliders to animate the face by hand or fix the capture. Bake Rig to Shape Keys before exporting FBX or glTF.

The capture page needs Chrome or Edge. The page and the Android app download the MediaPipe face detector (13 MB) once, and the body and hand detectors (14 MB) when Body is first turned on, and then work without internet. Pictures stay on the device; only expression values, joint positions of body and hands and, with Voice on, the sound of recordings are sent to Blender.

## Detailed face
The detector finds 478 points on the face well, but the expressions it makes of them are weak: brows, wide eyes and lips move only a little, and some move by themselves. So AnimationNoPro reads the expressions from the points itself. It compares every picture with your relaxed face:

- Look relaxed and press **Neutral** once. Until then it takes the calmest pictures for the relaxed face, and a video is first searched for them.
- **Settings > Advanced > Detailed face** in the app and **Detailed face** on the capture page switch it off. Then you get the values of the detector as before version 0.15. Press Neutral after a change.
- It works together with **Fit the tracking** and with **Teach**: what you teach comes first.

It was taught with made-up people whose expressions are known, and measured on those it had not learned from, with turned heads, weak and mixed expressions:

| | 41 MakeHuman people | 19 people of Google's head model |
|---|---|---|
| a strong expression reads as (1 is right), before and now | 0.19, 0.37 | 0.25, 0.41 |
| false movement, all 44 expressions together, before and now | 0.90, 0.53 | 1.02, 0.60 |
| the strongest expression is the right one, before and now | 42 %, 62 % | 45 %, 63 % |

Blinks, open jaw, smile, closed lips, funnel and mouth to the side are read best (0.7 to 0.9), brows and upper lip about half. A kiss reads a little weaker than before, but no longer appears by itself. Real faces were not measured. Each frame takes 2 to 4 ms longer on a computer.

## Teach your face
Cheeks, nose, lower lip, tongue and a jaw pushed forward or sideways are hardly seen without teaching, and all other expressions get more exact with it. Press **Teach** in the app (**Teach your face** on the capture page), then **Start**, and copy the 29 pictures as strongly as you can. It takes 90 seconds.

- A green mark means learned. An orange **!** means that it looked too much like your other faces: press that picture and do it stronger. Until then it moves less exactly.
- Left and right may be mixed up, the app notices.
- The device remembers your face. In other light press **Neutral** again; when that is not enough, teach again. Another person has to **Start over**.
- A video starts with nothing learned, because it may show anyone. Move to a picture with the relaxed face and press the first lesson, then do the same for the expressions you need. More pictures of an expression make it better.

In a test with the two sample characters acting freely (made before version 0.15, without the detailed face), how well 43 values followed the truth rose from 0.34 to 0.70 (1 is perfect), and false movement fell from 0.07 to 0.02. After the light changed and Neutral was pressed it was 0.56. Mouth corners down, lips pressed, looking down and jaw forward stay the weakest. Real faces were not measured.

## Fit the tracking (advanced)
The detector expects a usual face. When yours is different and is tracked wrong, for example a mouth that sits low or eyes that are far apart, put the form on your own face: **Settings > Fit the tracking** in the app, **Fit the tracking** on the capture page.

1. Look straight into the camera with a relaxed face and open it. The picture stands still, **New picture** takes another one.
2. Press **Automatic**. The orange form goes to where the detector sees eyes, brows, nose, mouth, jaw, ears and forehead. This alone helps most of the time.
3. Drag every part that is still off onto your face. To skew a part, press **Move single dots** and pull its dots one by one. With **Both sides** on, as it is at first, the other eye, brow, ear or corner of the mouth follows as in a mirror. Switch it off when only one side is wrong. The blue points show at once what is tracked now.
4. To use the fit again for the same person, choose **Save for a new person...** in the list at the top, type a name and press **Save**.
5. Press **Done**, then **Neutral**. When you taught your face before, teach it again.

**People.** Choose a name in the list and that fit is used from then on. The camera and the videos each remember who was chosen last: after a film of Ann the next film also starts with the fit of Ann, and the page says so. Choose **Nobody** when the next film shows someone else. The fit of a person only changes when you press **Save**. Without a name, the device remembers one fit for its camera, and a video starts with none: move to a relaxed face, then fit. **Start over** removes the fit. Names and fits stay on the device: the phone and the computer each have their own list.

Tested with pictures of both sample characters whose eyes, nose or mouth were moved and resized in 7 ways, showing 7 known expressions: the right values rose from 0.45 to 0.65 of the full expression with Automatic, false ones fell a little, and different faces gave more similar values. Real faces were not measured. Each frame takes about 2 ms longer on a computer.

## Body, legs and walking
Put the phone upright on something steady, at hip to chest height, and stand back until your feet are in the picture. Face the camera, stand straight and press **Neutral**: this tells AnimationNoPro how the camera is tilted and where you stand. From then on trunk, hips, legs and feet follow you, and the character walks where you walk. When knees or feet leave the picture, the legs stand still and the trunk no longer bows; shoulders and arms go on. In a selfie only shoulders, arms and hands are captured.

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

**Model** page: see which model is captured, use the one selected in Blender (it is rigged first when it has no bones), load a sample character, switch between Mocap and Controls, copy the mocap to the controls, and play any take. It needs add-on 0.11 or later.

**Updates:** when the connected Blender, or the project on GitHub, has a newer app, a bar with an **Update** button appears at the top. The button is also under **Settings**. The app downloads the new version and Android asks before it installs it; the first time it also asks to allow installs from AnimationNoPro. Pairing and the taught face are kept. Version 1.3 and older have no such button, and 1.4 only sees updates in Blender: install once from the QR code page.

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
blender -b --factory-startup --python-exit-code 1 --python test_rig.py
blender -b --factory-startup --python-exit-code 1 --python test_find_face.py
node test_fit.mjs
node test_reader.mjs
python android/build.py android-sdk/android-15 android-sdk/android-35
blender --command extension build --source-dir face_live --output-filepath AnimationNoPro-X.Y.Z.zip
```
The folder, the extension and the Android package are still called `face_live` and `app.facelive.mocap`. Do not rename them: Blender and Android would take the next version for another program, and nobody would get updates.

`android/build.py` needs a JDK, and Google's Android build-tools 35 and platform 35 unpacked in `android-sdk/`. It writes `face_live/face_live.apk`; run it after changing `android/`, `face_live/tracker.js`, `face_live/fit.js`, `face_live/reader.js`, `face_live/reader.bin`, `face_live/lessons.js` or `face_live/lessons.webp`.

### Publish an update
1. Raise `version` in `face_live/blender_manifest.toml`. The add-on compares it with the latest release.
2. When something of the app changed, run `android/build.py` (see above). Each build gets the next number, written to `face_live/face_live.json`.
3. Run the tests and build the zip.
4. Commit, push to `main` and publish the zip and the app. The tag is `v` and the version. Add the app also when it did not change: the download link above always leads to the latest release.
```
git push
cp AnimationNoPro-X.Y.Z.zip face_live-X.Y.Z.zip
cp face_live/face_live.apk AnimationNoPro.apk
gh release create vX.Y.Z AnimationNoPro-X.Y.Z.zip AnimationNoPro.apk "face_live-X.Y.Z.zip#Only for the Update button of version 0.10 and older" --generate-notes
```
Phones are offered the app as soon as `face_live/face_live.apk` and `face_live/face_live.json` are on `main`, or when they connect to a Blender with the new add-on. Blender offers the add-on as soon as the release is there. The project must be public for both.

**Never publish `android/debug.keystore`** (`.gitignore` leaves it out) and keep a copy in a safe place. Phones only accept updates signed with this key: without it every phone has to uninstall the app first, and anyone who has it can sign an app that phones accept as an update.

### The reader
`face_live/reader.bin` holds what the detailed face has learned: a small network, about 650 KB. To teach it again, for example with more people, collect the files named at the top of `samples/reader/heads.py` in a folder and run:
```
blender -b --python-exit-code 1 --python samples/reader/heads.py -- FOLDER makehuman 0 45
blender -b --python-exit-code 1 --python samples/reader/heads.py -- FOLDER google 100 20
python samples/reader/serve.py FOLDER
python samples/reader/teach.py FOLDER
```
The first two make pictures of people with known expressions (the first needs MPFB with its MakeHuman assets). The third opens a page in which the detector looks at them. The last one teaches, prints how well people are read that it did not learn from, and writes the file.

`samples/build.py` makes `face_live/sample_man.blend` and `sample_woman.blend` with MPFB, the MakeHuman add-on for Blender. Run it only to change the characters.

## Licenses
Add-on and app: GPL-3.0-or-later. Sample characters: made from MakeHuman assets, CC0, free to use for anything. The detectors are MediaPipe models by Google, Apache 2.0, downloaded when first used. The form in `face_live/fit.js` uses points of MediaPipe's canonical face, Apache 2.0. `face_live/reader.bin` was taught with pictures of heads from MakeHuman assets, CC0, and from the GNM head model by Google, Apache 2.0; neither is part of the add-on.
