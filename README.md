# Child emotion recognition: on-device demo

A small Flutter app for iPhone. It finds a face in the camera image, runs a
small CNN on the phone, and shows a label (angry, calm, happy or sad), a
confidence value and the time taken per processed frame.

**Research prototype, not a clinical or diagnostic tool.**

## Status

| Part | Status |
|---|---|
| CNN, training script, TFLite export | Runs on random-noise images (`model/smoke_test.py`) |
| Trained model | Trained on adult actors; 66% of test images correct, see below. The weights are not in this repository |
| App in the iOS Simulator | Runs; the face detector and CNN both execute on a generated test image that has no face |
| Camera and face box on a real iPhone | Runs on an iPhone Duo (iOS 27.3.1, release build); the box sits on the face, checked by eye |
| Folding, rotation and the no-face message on a real iPhone | **Not confirmed yet** |
| Accuracy on live faces | **Not measured** |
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

## Model results

Trained on face crops from [RAVDESS](https://zenodo.org/record/1188976): 24
adult professional actors filmed in a studio. Actors 1-18 were used for
training and actors 19-24 only for testing, so the test shows people the model
had not seen. The exported TFLite model got **65.8%** of 2,304 test images
right. Guessing would give 25%.

| True expression | Correct | Predicted angry | calm | happy | sad |
|---|---|---|---|---|---|
| angry | 75% | 432 | 54 | 34 | 56 |
| calm | 72% | 5 | 415 | 116 | 40 |
| happy | 74% | 29 | 96 | 428 | 23 |
| sad | 42% | 174 | 93 | 67 | 242 |

- The test actors were measured twice. A first, simpler model scored 39%. The
  current design was then chosen by cross-validation on actors 1-18 only
  (68%), and measured on the test actors once.
- The images are frames from 192 clips of 6 people, so they are not 2,304
  independent examples, and the figure could change a lot with other people.

## Measured latency

| Phone | OS | Build | Frames | Median | 95th percentile | Max |
|---|---|---|---|---|---|---|
| iPhone Duo | iOS 27.3.1 | release | 300 | 16.2 ms | 17.8 ms | 19.2 ms |

One run on 2026-12-25 with the trained model, using the app's "Measure speed"
button. Each value covers face detection, cropping and the CNN for a frame with
a face, after 30 warm-up frames. It excludes camera capture and drawing.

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

To train the model on a Mac (downloads about 13 GB, one file at a time, and
keeps only small face crops):

```bash
.venv/bin/python model/prepare_ravdess.py --work ~/emotion-data
.venv/bin/python model/split_actors.py --work ~/emotion-data
.venv/bin/python model/train.py --data ~/emotion-data/split --out ~/emotion-data/trained-model
cp ~/emotion-data/trained-model/emotion_model.tflite app/assets/
```

For your own images, see the folder layout at the top of `model/train.py`. Use
only images you are licensed to use, especially images of children. Weights and
data are git-ignored.

## Privacy

Frames are processed in memory on the phone. The app's own code has no network
calls and does not write frames to storage. Third-party packages have not been
independently audited.

## Limitations

- Not validated on children, and no bias evaluation has been done. All training
  and test images show adults.
- The expressions were acted in a studio. Expect worse results in real use.
- Sad faces are often labeled angry.
- Facial expression is not a reliable measure of what a person feels.
- Folding phones and landscape use are untested.

## Data credit

Livingstone SR, Russo FA (2018). The Ryerson Audio-Visual Database of Emotional
Speech and Song (RAVDESS). PLoS ONE 13(5): e0196391.
https://doi.org/10.1371/journal.pone.0196391. Licensed CC BY-NC-SA 4.0
(non-commercial). No RAVDESS images or videos are included here.

## Background

Sabit Md Asad was a co-author/contributor on a 2025 IEEE paper about
lightweight emotion recognition in children. This repository is a new,
independent implementation. It is not the paper's model and contains none of
its code, data or results.

TODO: add a verified citation.

## License

The code is under the [MIT License](LICENSE). It does not cover RAVDESS, which
has its own non-commercial license, or models trained on it.
