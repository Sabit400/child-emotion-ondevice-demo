# Child emotion recognition: on-device demo

A small Flutter app for iPhone. It finds a face in the camera image, runs a
small CNN on the phone, and shows a label (angry, calm, happy or sad), a
confidence value and the time taken per processed frame.

**Research prototype, not a clinical or diagnostic tool.**

## Status

| Part | Status |
|---|---|
| CNN, training script, TFLite export | Runs on random-noise images (`model/smoke_test.py`) |
| Trained model | **None yet.** No accuracy figure exists |
| App in the iOS Simulator | Runs; the face detector and CNN both execute on a generated test image that has no face |
| Camera and face box on a real iPhone | Runs on an iPhone Duo (iOS 27.3.1, release build); the box sits on the face, checked by eye with the untrained model |
| Folding, rotation and the no-face message on a real iPhone | **Not confirmed yet** |
| Latency | Measured on one iPhone Duo, see below |
| Android | Not supported |

## How it works

```mermaid
flowchart LR
  A[Front camera<br/>BGRA frame] --> B[Apple Vision<br/>largest face]
  B -->|no face| G[No face detected]
  B -->|face box| C[Square crop]
  C --> D[48x48 grayscale]
  D --> E[TFLite CNN]
  E --> F[Label + confidence]
```

If a new frame arrives while one is being processed, it is dropped.
The displayed time covers face detection, cropping and the CNN.

## Measured latency

| Phone | OS | Build | Frames | Median | 95th percentile | Max |
|---|---|---|---|---|---|---|
| iPhone Duo | iOS 27.3.1 | release | 300 | 15.6 ms | 17.0 ms | 18.9 ms |

One run on 2026-12-25 with Low Power Mode off, using the app's "Measure speed"
button. Each value covers face detection, cropping and the CNN for a frame with
a face, after 30 warm-up frames. It excludes camera capture and drawing. The CNN
had untrained weights, so this says nothing about accuracy.

## Run it

Tested with Flutter 3.41.8, Xcode 27.3, Python 3.14 and an Apple Silicon Mac.

```bash
python3 -m venv .venv
.venv/bin/pip install -r model/requirements.txt
.venv/bin/python model/smoke_test.py
.venv/bin/python model/make_demo_untrained.py
cd app
flutter pub get
flutter test
flutter run
```

`make_demo_untrained.py` writes a model with random weights so the app can
start. The app shows a warning banner while it is in use, and its labels mean
nothing. The simulator has no camera; use the self-test button there.

For a real iPhone, create `app/ios/Flutter/Local.xcconfig` containing
`DEVELOPMENT_TEAM=<your Apple team ID>`. It is git-ignored.

To train a real model, see the folder layout at the top of `model/train.py`,
then copy `emotion_model.tflite` into `app/assets/`. Use only images you are
licensed to use, especially images of children. Weights and data are
git-ignored.

## Privacy

Frames are processed in memory on the phone. The app's own code has no network
calls and does not write frames to storage. Third-party packages have not been
independently audited.

## Limitations

- Not validated on children, and no bias evaluation has been done.
- Facial expression is not a reliable measure of what a person feels.
- Crops from the app's face detector may differ from crops used in training,
  which can reduce accuracy.
- Folding phones and landscape use are untested.

## Background

Sabit Md Asad was a co-author/contributor on a 2025 IEEE paper about
lightweight emotion recognition in children. This repository is a new,
independent implementation. It is not the paper's model and contains none of
its code, data or results.

TODO: add a verified citation.
