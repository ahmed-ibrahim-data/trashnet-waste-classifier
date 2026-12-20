# TrashNet waste classifier

Waste image classification in PyTorch. One photo of a single item goes in, one of six classes comes out: cardboard, glass, metal, paper, plastic, trash.

The repo trains and compares two models on the same held-out test set:

| Model | Test accuracy | Test macro-F1 |
| --- | --- | --- |
| Baseline CNN, trained from scratch | 76.9% | 0.750 |
| MobileNetV2, ImageNet features with a trained classifier | 87.0% | 0.851 |

**Live demo:** https://trashnet-web.vercel.app/

![Confusion matrices on the 377-image test set](artifacts/evaluation/confusion-matrices.png)

![Validation macro-F1 per epoch](artifacts/evaluation/learning-curves.png)

## Dataset

[TrashNet](https://github.com/garythung/trashnet#dataset) by Gary Thung and Mindy Yang: 2,527 photos of single waste items on a white background, in six classes.

Two images in the set are byte-identical to another image but carry a different label. That is 6 files in 3 pairs, and they are listed in `data/excluded_images.csv` and dropped, leaving 2,521 images. Everything else is deduplicated by SHA-256 so the same photo cannot appear in two splits.

The split is stratified 70/15/15 with a fixed seed (42): 1,764 train, 380 validation, 377 test. `data/splits.csv` lists every image with its split, `data/summary.json` has the counts per class. The archive is downloaded from the original TrashNet repo and checked against a recorded SHA-256 before use.

## The two models

**Baseline CNN** (`trashnet/cnn.py`): four blocks of 3x3 convolution, batch norm and ReLU, with max-pooling between them, then adaptive average pooling, dropout and a linear layer over the six classes. Trained from random weights, class-weighted cross-entropy, augmentation on the training images (horizontal flip, small affine shifts, colour jitter), up to 22 epochs with early stopping on validation macro-F1.

**MobileNetV2** (`trashnet/mobilenet.py`): ImageNet weights, the feature extractor frozen, features pooled to a 1,280-dimension vector and cached (the original images plus two augmented passes), then a new linear classifier trained on top for up to 35 epochs.

Both models see 160x160 RGB images and are scored on the same 377 test images.

## Results

| Class | Test images | CNN F1 | MobileNetV2 F1 |
| --- | --- | --- | --- |
| cardboard | 60 | 0.845 | 0.922 |
| glass | 75 | 0.719 | 0.871 |
| metal | 61 | 0.719 | 0.820 |
| paper | 89 | 0.851 | 0.915 |
| plastic | 72 | 0.762 | 0.865 |
| trash | 20 | 0.605 | 0.711 |

Both models lose most of their points in the same place: metal, glass and plastic get confused with each other, which is where the confusion matrix above is worth reading. `trash` is the weakest class for both, and it has the fewest images (137 in total).

The full per-class breakdown, confusion matrices and the prediction for every test image are in `artifacts/evaluation/`: `metrics.json`, `predictions.csv`, `report.html` (Arabic, open it locally) and the two PNGs above.

## Run it

Python 3.12 was used here.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.9.1 torchvision==0.24.1
pip install -r requirements.txt
```

Then:

```bash
python -m trashnet.prepare       # downloads TrashNet, verifies the checksum, writes splits.csv
python -m trashnet.train cnn
python -m trashnet.train mobilenetv2
python -m trashnet.evaluate      # writes artifacts/evaluation/
python -m trashnet.demo          # local Gradio demo at 127.0.0.1
```

The checkpoints from the run reported above are committed (`artifacts/models/cnn.pt`, `artifacts/models/mobilenetv2.pt`), so `python -m trashnet.demo` starts without retraining. The demo UI is in Arabic.

`trashnet.train` accepts `--epochs`, `--batch-size`, `--seed`, `--threads` and `--no-augment`.

## Layout

```
trashnet/
  prepare.py    download, deduplicate and split the dataset
  images.py     dataset class, resizing and augmentation
  cnn.py        baseline CNN definition
  mobilenet.py  MobileNetV2 with ImageNet features
  models.py     build and load a checkpoint
  train.py      training loop with early stopping on validation macro-F1
  metrics.py    confusion matrix, precision, recall, F1
  evaluate.py   both models on the test set, plots and HTML report
  demo.py       local Gradio demo
data/           splits, counts, excluded images, TrashNet licence
artifacts/      checkpoints, training history, evaluation output, sample images
```

## Team

This was the capstone project of a five-person team on a machine-learning course at NTI Creativa. The role split is in `TEAM.md` (Arabic). My part was the baseline CNN: `trashnet/cnn.py` and the CNN stage of `train.py`.

## Limits

- TrashNet photos were taken on a white background. Accuracy drops on ordinary phone photos with clutter or shadows.
- One item per photo. There is no detection or segmentation here.
- The test set is a held-out slice of the same dataset, not a fresh collection, so 87.0% should not be read as field accuracy.
