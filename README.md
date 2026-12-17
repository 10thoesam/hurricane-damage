# Detecting Hurricane Damage from Satellite Images

CS 6140 Machine Learning, Fall 2026. Nipun Jayakumar, Tenzin Shrestha, Minh Ngo.

We classify 128×128 satellite images of buildings from Hurricane Harvey (2017) as **damage** or **no damage**. Three classical models on HOG and color features are compared with a CNN trained from scratch and a fine-tuned ResNet18. The main question is how much performance drops when the test set changes from balanced to 8:1 imbalanced. The full write-up is in [`report/report.pdf`](report/report.pdf).

## Results

Macro-F1 at threshold 0.5:

| Model | Balanced test | Imbalanced test | Imbalanced, tuned threshold |
|---|---|---|---|
| Logistic regression | 0.941 | 0.824 | 0.866 |
| SVM (RBF) | 0.974 | 0.868 | 0.916 |
| Random forest | 0.962 | 0.883 | 0.914 |
| CNN (from scratch) | 0.986 | 0.964 | 0.968 |
| ResNet18 (fine-tuned) | 0.995 | 0.977 | 0.986 |

**Balanced scores are inflated:** 1,079 of the 2,000 balanced test images are exact copies of training images. The report measures how much this matters.

## Setup

Needs Python 3.12 (the version we used). Run everything from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

The images are not in this repository. Download [Satellite Images of Hurricane Damage](https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage) (62 MB, CC BY 4.0) and unzip it into `data/`:

```bash
curl -L -o hurricane.zip https://www.kaggle.com/api/v1/datasets/download/kmader/satellite-images-of-hurricane-damage
unzip -q hurricane.zip -d data
```

The result should look like this, each with a `damage/` and a `no_damage/` folder:

```
data/train_another/        5,000 + 5,000 images
data/validation_another/   1,000 + 1,000
data/test/                 1,000 + 1,000   (balanced test)
data/test_another/         8,000 + 1,000   (imbalanced test)
```

## Reproduce the results

**Quick check (about 1 minute, no training).** The saved predictions are in `results/preds/`, so this rebuilds every test metric and figure:

```bash
python src/audit_data.py
python src/evaluate.py
python src/error_analysis.py
python src/make_tables.py
```

**Full run.** Train everything first, then run the four commands above:

```bash
python src/train_classical.py     # about 65 min
python src/train_deep.py all      # about 70 min on an Apple M4 Pro GPU
```

- `train_deep.py` uses CUDA, Apple MPS or the CPU, whichever is available, and downloads the ImageNet weights for ResNet18 once.
- Finished CNN cross-validation settings are skipped. To redo them, first delete `results/deep_cv.csv` and `results/deep_cv_folds.csv`.
- All seeds are fixed, but GPU arithmetic is not exactly repeatable, so retrained deep models can differ slightly in the third decimal.

## Code

| File | Purpose |
|---|---|
| `src/data.py` | Loading, labels, cross-validation folds grouped by building, masks for unseen images |
| `src/audit_data.py` | Duplicate, location and shortcut checks |
| `src/features.py` | HOG and color histograms |
| `src/train_classical.py` | Logistic regression, SVM, random forest: tuning, final fit, feature comparison |
| `src/models.py` | CNN and ResNet18 definitions |
| `src/train_deep.py` | CNN tuning and training, ResNet18 fine-tuning |
| `src/evaluate.py` | Test metrics, confidence intervals, parts of the drop, thresholds |
| `src/error_analysis.py` | Misclassified images and error patterns |
| `src/make_tables.py` | Report tables from the result files |

Results are in `results/`, figures in `figures/`, and the report source is `report/report.tex` (build with `tectonic report/report.tex`).

The report uses 11-point Arial for its main text. To build it from source, install Tectonic and the Arial regular, bold and italic fonts so they are available to the TeX engine (`report/preamble.tex` uses `fontspec` and `\setmainfont{Arial}`). Arial is embedded in the supplied PDF, so viewing it does not require installing the fonts.

## Dataset reference

Q. D. Cao and Y. Choe. Deep learning based damage detection on post-hurricane satellite imagery. arXiv:1807.01688, 2018.
