<p align="center"><img src="docs/images/icon.png" width="112" alt="App icon: a smiling face inside a detection frame"></p>

# Child Emotion Recognition: On-Device Demo

[![Checks](https://github.com/Sabit400/child-emotion-ondevice-demo/actions/workflows/checks.yml/badge.svg)](https://github.com/Sabit400/child-emotion-ondevice-demo/actions/workflows/checks.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An iPhone app that finds a face in the camera image, classifies its expression
as **angry, calm, happy or sad** with a small neural network, and shows the
label, confidence and processing time. Everything runs on the phone.

> **Research prototype, not a clinical or diagnostic tool.** It is not validated
> on children: the model was trained and tested only on adult actors.

## At a glance

| | |
|---|---|
| Accuracy | 65.8% on images of 6 adult actors not used for training (guessing: 25%) |
| Speed | 16.2 ms median per frame on an iPhone Duo, release build |
| Model size | 306 KB (TFLite, 8-bit weights) |
| Input | 48x48 grayscale face crop |
| Platform | iOS 15 or later |

Method, per-class results and caveats are in the [model card](docs/model-card.md).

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

A frame that arrives while another is being processed is dropped, not queued.

## Repository layout

| Path | Contents |
|---|---|
| [`app/`](app) | Flutter app; face detection in Swift with Apple Vision |
| [`model/`](model) | Data preparation, network, training and TFLite export in Python |
| [`docs/`](docs) | Model card |

## Quick start

Needs a Mac with Flutter 3.41.8, Xcode and Python 3.10 or later. Developed with
Xcode 27.3 on Apple Silicon.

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

Trained weights are not included. `make_demo_untrained.py` creates a stand-in
with random weights so the app can start; the app shows a warning while it is in
use. The iOS Simulator has no camera, so use the self-test button there.

To run on an iPhone, create `app/ios/Flutter/Local.xcconfig` (git-ignored)
containing `DEVELOPMENT_TEAM=<your Apple team ID>`.

## Train the model

This downloads about 13 GB from RAVDESS, one file at a time, and keeps only
small face crops (about 36 MB).

```bash
.venv/bin/python model/prepare_ravdess.py --work ~/emotion-data
.venv/bin/python model/split_actors.py --work ~/emotion-data
.venv/bin/python model/train.py --data ~/emotion-data/split --out ~/emotion-data/trained-model
cp ~/emotion-data/trained-model/emotion_model.tflite app/assets/
rm -f app/assets/demo_untrained.tflite
```

For other images, see the folder layout at the top of
[`model/train.py`](model/train.py). Use only images you are licensed to use,
especially images of children.

## Privacy

Frames are processed in memory on the phone. The app's own code makes no network
calls and does not write frames to storage. Third-party packages have not been
independently audited.

## Limitations

- Not validated on children, and no bias evaluation has been done.
- The expressions were acted in a studio. Expect worse results in real use.
- Sad faces are often labeled angry.
- A facial expression is not a reliable measure of what a person feels.
- Tested on one phone. Folding, rotation and Android are not covered.

## Contributing

Help is welcome, especially with evaluation and Android support. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Background

Sabit Md Asad was a co-author/contributor on a 2025 IEEE paper about
lightweight emotion recognition in children. This repository is a new,
independent implementation. It is not the paper's model and contains none of its
code, data or results.

> H. A. Ramzan, S. M. Asad, R. M. Monim, M. Rauf, Y. Zainab, M. Awais, "Emotion
> Recognition in Children Using Lightweight Deep Learning Model for Mobile
> Applications," *2025 IEEE International Conference on Future Machine Learning
> and Data Science (FMLDS)*, 2025.
> https://doi.org/10.1109/fmlds67896.2025.00045

## License and data credit

The code is under the [MIT License](LICENSE). The license does not cover RAVDESS
or models trained on it. RAVDESS is licensed CC BY-NC-SA 4.0 (non-commercial),
and none of its images or videos are included here.

> Livingstone SR, Russo FA (2018). The Ryerson Audio-Visual Database of Emotional
> Speech and Song (RAVDESS). *PLoS ONE* 13(5): e0196391.
> https://doi.org/10.1371/journal.pone.0196391
