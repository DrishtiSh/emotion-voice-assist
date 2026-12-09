

https://github.com/user-attachments/assets/eb77d4f1-3174-4a8d-a74a-7db5bdccf6c4

# Emotion Voice Assist

Assistive facial emotion recognition for visually impaired people. A webcam finds the face of the person in front of the user, an ensemble of deep learning models recognises their facial expression, and the result is spoken aloud ("The person looks happy"), so the user can follow non-verbal cues in a conversation.

> **Status:** research prototype. Facial expressions are not the same as feelings, and the models make mistakes, especially on unusual lighting, angles and faces unlike those in the training data. It is not a certified assistive device.

## How it works

```
Webcam frame → face detection (OpenCV Haar cascade, largest face)
            → ensemble of 3 models → 7 emotions
            → stable over 15 frames and confidence ≥ 0.6 → spoken aloud
```

- **Emotions:** angry, disgust, fear, happy, neutral, sad, surprise
- **Models:**
  - a custom residual CNN trained from scratch on 48×48 grayscale faces (`train_resnet.py`)
  - two EfficientNet-B0 models fine-tuned from ImageNet on 224×224 inputs, trained with different seeds and learning rates (`train_efficientnet.py`)
- **Ensemble:** a weighted average of the three models' probabilities. The weights are chosen by a grid search on the validation set, never on the training images (`ensemble.py`).
- **Speech:** spoken in the background so the video never freezes; it speaks only when the emotion has been stable for 15 frames, the confidence is at least 0.6 and the emotion has changed, with a short cooldown so it doesn't talk constantly. Uses the built-in macOS voice, or `pyttsx3` on Windows and Linux.

## Results

Produced by `python ensemble.py` and saved in `results/metrics.json`.

| Model | Test accuracy |
|---|---|
| Custom ResNet | 64.4% |
| EfficientNet-B0 (seed 100) | 67.1% |
| EfficientNet-B0 (seed 42) | 68.2% |
| **Weighted ensemble** | **70.1%** (macro F1 0.628) |

Measured on the merged test set of 10,428 images. Ensemble weights, chosen on the validation set (70.5% validation accuracy): EfficientNet seed 100 = 0.30, EfficientNet seed 42 = 0.30, ResNet = 0.40.

| Emotion | Precision | Recall | F1 |
|---|---|---|---|
| angry | 0.62 | 0.59 | 0.60 |
| disgust | 0.58 | 0.36 | 0.44 |
| fear | 0.55 | 0.32 | 0.41 |
| happy | 0.87 | 0.89 | 0.88 |
| neutral | 0.62 | 0.77 | 0.68 |
| sad | 0.60 | 0.61 | 0.61 |
| surprise | 0.75 | 0.79 | 0.77 |

Happy, surprise and neutral are recognised reliably. Fear and disgust are often missed (recall about one third), so spoken output for those emotions is the least trustworthy.

Macro F1 and the full per-emotion report and confusion matrix are in `results/metrics.json`.

## Data

The models are trained on three public facial expression datasets merged into one 7-class set. **The datasets are not included in this repository**: their licences do not allow redistribution, so download each one yourself and accept its terms.

| Dataset | What to download | Where it goes |
|---|---|---|
| FER-2013 | the image-folder version (`train/` and `test/` with one folder per emotion) | `train/`, `test/` |
| RAF-DB | basic-expression set, requested from the authors for non-commercial research | `raf-db/DATASET/{train,test}/1..7` |
| CK+ | a CSV in FER-2013 format (`emotion`, `pixels`, `Usage`) | `ckextended.csv` |

Then merge RAF-DB and CK+ into the FER-2013 folders, and split off a validation set:

```bash
python prepare_data/merge_raf.py
python prepare_data/merge_ck.py
python prepare_data/make_split.py
```

`make_split.py` copies a random 20% of every emotion from every dataset into `val/` and the rest into `train_split/` (seed 42), so the validation set has the same mix of FER-2013, RAF-DB and CK+ as the training data. Keras's built-in `validation_split` is not used: it takes the first 20% of each folder alphabetically, which in this merged set would be FER-2013 images only. Validation images are not augmented.

Our merged set had 41,700 training and 10,428 test images:

| | angry | disgust | fear | happy | neutral | sad | surprise |
|---|---|---|---|---|---|---|---|
| train | 4,736 | 1,200 | 4,398 | 12,042 | 7,963 | 6,834 | 4,527 |
| test | 1,129 | 283 | 1,103 | 2,973 | 2,032 | 1,731 | 1,177 |

The classes are imbalanced (disgust is the smallest), so macro F1 is reported alongside accuracy.

## Run it

Requires Python 3.10 or later and a webcam.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Use the trained models:** download the `.keras` files from the [Releases](../../releases) page into `models/`, then:

```bash
python realtime.py                      # webcam; press q to quit
python realtime.py --source clip.mp4    # or a video file
```

`realtime.py` reads the ensemble weights from `models/ensemble_weights.json` (included in the repository; `ensemble.py` recreates it).

**Train from scratch:** prepare the data as above, then:

```bash
python train_resnet.py
python train_efficientnet.py 100 0.0005
python train_efficientnet.py 42 0.001
python ensemble.py                # tunes weights, evaluates, writes results/
python realtime.py
```

## Repository layout

```
prepare_data/        merge RAF-DB and CK+ into FER-2013, then split off val/
train_resnet.py      custom residual CNN (48×48 grayscale)
train_efficientnet.py  EfficientNet-B0 fine-tuning (224×224 RGB)
ensemble.py          weight search on val/ + test evaluation
realtime.py          live webcam demo with spoken output
models/              class_indices.json (model files come from Releases)
```

## Privacy

`realtime.py` runs entirely on your own computer. Webcam frames are not saved or sent anywhere.

## Authors

- Drishti Shrivastava
- Aarushi Sharma

## Acknowledgements

FER-2013 (Goodfellow et al., 2013), RAF-DB (Li, Deng and Du, 2017) and CK+ (Lucey et al., 2010). Please cite the original dataset papers if you use these models.

## Licence

The code is released under the MIT Licence. The trained models were learned from the datasets above, so they inherit those datasets' non-commercial research terms.
