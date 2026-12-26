# Model card

## Intended use

Research and teaching about small on-device vision models. Not for clinical,
diagnostic, educational, hiring, security or surveillance decisions, and not for
judging what a child or anyone else feels.

## Model

A convolutional network with 288,292 parameters: three blocks of two 3x3
convolutions (32, 64 and 128 filters), global average pooling and a four-way
softmax. The input is a 48x48 grayscale crop. The network trims 5 pixels from
each edge and standardizes brightness itself. Weights are stored in 8 bits.

Code: [`model/emotion_cnn.py`](../model/emotion_cnn.py).

## Data

Video-only speech clips from [RAVDESS](https://zenodo.org/record/1188976): 24
adult professional actors (12 female, 12 male) in a studio. Twelve frames were
taken from the middle 60% of each clip and cropped with the same detector and
crop as the app, giving 9,216 images, evenly split over the four labels.

| Split | Actors | Images |
|---|---|---|
| Training | 1-18 | 6,912 |
| Test | 19-24 | 2,304 |

No person appears in both splits.

## Results

Measured on the exported TFLite model. **65.8%** of test images were correct;
guessing would give 25%. Counts per predicted label:

| True expression | Correct | Predicted angry | calm | happy | sad |
|---|---|---|---|---|---|
| angry | 75% | 432 | 54 | 34 | 56 |
| calm | 72% | 5 | 415 | 116 | 40 |
| happy | 74% | 29 | 96 | 428 | 23 |
| sad | 42% | 174 | 93 | 67 | 242 |

How to read this:

- The test actors were measured twice. A first, simpler model scored 39%. The
  current design was then chosen by 3-fold cross-validation on actors 1-18 only
  (68%) and measured on the test actors once.
- The images are frames from 192 clips of 6 people, so they are not 2,304
  independent examples. The figure could change a lot with other people.
- Accuracy on live faces has not been measured.

## Latency

| Phone | OS | Build | Frames | Median | 95th percentile | Max |
|---|---|---|---|---|---|---|
| iPhone Duo | iOS 27.3.1 | release | 300 | 16.2 ms | 17.8 ms | 19.2 ms |

One run on 2026-12-25 with the app's "Measure speed" button. Each value covers
face detection, cropping and the network for a frame with a face, after 30
warm-up frames. It excludes camera capture and drawing.

## Known limitations

- Adults only. Children's faces and expressions differ, so expect lower accuracy.
- No evaluation by age, skin tone, sex, disability or culture.
- Acted studio expressions, while speaking, in even light.
- Sad is recognized least often (42%) and is mostly confused with angry.
