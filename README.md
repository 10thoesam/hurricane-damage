# Detecting Hurricane Damage from Satellite Images

This project looks at satellite photos of buildings taken after Hurricane Harvey in
2017 and decides whether each building is damaged or not. We compare three classic
machine learning models with two deep learning models to see which one does best.

**Report:** [report/report.pdf](report/report.pdf)

**Quick check:** You don't have to train anything to see our results. We saved every
model's predictions in `results/preds/`, so you can rebuild all of our numbers and
figures quickly (see step 4 under [Install & Run](#install--run)).

> One warning about the balanced test set: 1,079 of its 2,000 images are exact
> copies of training images, so the scores on that set look better than they really
> are. Our report does look at how much this matters.

---

## About

We built this project for CS 6140 Machine Learning at Northeastern University.
Damage detection models are usually tested on a balanced set with the same number of
damaged and undamaged buildings. After a real hurricane, though, most buildings are
fine. We wanted to know how much worse the models get when the test set has 8
undamaged buildings for every damaged one.

We trained logistic regression, an SVM, and a random forest on simple image features
that describe shapes and colors. We then compared them with a CNN that we trained
from scratch and a ResNet18 that was already trained on everyday photos and that we
fine-tuned on our images. We also checked the data for repeated images and other
problems that could make the scores look better than they should.

---

## Models

Logistic regression is our simplest model and serves as the baseline. The SVM and
the random forest are stronger classic models that use the same shape and color
features. The CNN is a neural network we trained only on this dataset. ResNet18 is
a well-known image model that starts out already trained on millions of everyday
photos, and we adjusted it to work on satellite images.

---

## Key Findings

ResNet18 did the best on every test set. It scored 0.995 on the balanced set, 0.977
on the imbalanced set, and 0.986 once we adjusted its decision threshold. Both deep
learning models beat all three classic models on the imbalanced set.

Every model got worse when the test set became imbalanced, but the classic models
dropped the most. Logistic regression went from 0.941 to 0.824, while the CNN only
went from 0.986 to 0.964. Adjusting the decision threshold won back some of the lost
performance for every model.

When we checked the data, we found that more than half of the balanced test images
were copies of training images. Because of this, we also scored the models only on
images they had never seen. The code for these checks is in `src/audit_data.py`.

---

## Tech Stack

We used Python 3.12 for everything. The classic models use scikit-learn, and the
deep learning models use PyTorch, which can run on an NVIDIA GPU, an Apple GPU, or a
regular CPU. The report is written in LaTeX and built with Tectonic.

---

## Install & Run

Run every command from the main project folder.

1. **Set up the project.** Clone the repository, make a virtual environment, and
   install the packages we used.

   ```bash
   git clone <repo-url>
   cd <repo-folder>

   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Download the data.** The images are not included in this repository. They come
   from the [Satellite Images of Hurricane Damage](https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage)
   dataset on Kaggle, which is 62 MB and free to use. These commands download it and
   unzip it into a `data/` folder.

   ```bash
   curl -L -o hurricane.zip https://www.kaggle.com/api/v1/datasets/download/kmader/satellite-images-of-hurricane-damage
   unzip -q hurricane.zip -d data
   ```

   When it finishes, you should have these four folders. Each one has a `damage/`
   folder and a `no_damage/` folder inside it.

   ```
   data/train_another/        5,000 + 5,000 images
   data/validation_another/   1,000 + 1,000
   data/test/                 1,000 + 1,000   (balanced test)
   data/test_another/         8,000 + 1,000   (imbalanced test)
   ```

3. **Train the models (optional).** You can skip this step and use our saved
   predictions instead. Training the classic models takes about 65 minutes, and
   training the deep learning models took us about 70 minutes on an Apple M4 Pro.

   ```bash
   python src/train_classical.py
   python src/train_deep.py all
   ```

   > The deep learning script uses whatever GPU you have and falls back to the CPU
   > if you don't have one. It downloads the starting weights for ResNet18 the first
   > time it runs. If training stops partway, it picks up where it left off. To
   > start the CNN tuning over, delete `results/deep_cv.csv` and
   > `results/deep_cv_folds.csv` first.

4. **Rebuild the results.** These four commands recreate every number, table, and
   figure in about a minute.

   ```bash
   python src/audit_data.py
   python src/evaluate.py
   python src/error_analysis.py
   python src/make_tables.py
   ```

   > We fixed all the random seeds, but GPUs don't do math in exactly the same way
   > every time. If you retrain the deep learning models, your scores might differ
   > from ours slightly. 

---

## Project Structure

```
<repo-folder>/
├── src/
│   ├── data.py               # Loads the images and splits them for cross-validation
│   ├── audit_data.py         # Checks the data for copies and other problems
│   ├── features.py           # Turns images into shape and color features
│   ├── train_classical.py    # Trains logistic regression, the SVM, and the random forest
│   ├── models.py             # Defines the CNN and ResNet18
│   ├── train_deep.py         # Trains the CNN and fine-tunes ResNet18
│   ├── evaluate.py           # Scores every model on the test sets
│   ├── error_analysis.py     # Looks at the images the models got wrong
│   └── make_tables.py        # Builds the tables for the report
├── data/                     # The Kaggle images (you download these in step 2)
├── results/
│   ├── preds/                # Our saved predictions
│   ├── deep_cv.csv           # CNN tuning results
│   └── deep_cv_folds.csv     # CNN tuning results for each fold
├── figures/                  # Figures made by the scripts
├── report/
│   ├── report.tex            # Report source
│   ├── preamble.tex          # Font and layout settings for the report
│   └── report.pdf            # Finished report
├── requirements.txt
└── README.md
```

---

## Results

The table shows each model's macro-F1 score, where 1.0 is perfect. The first two
columns use the default decision threshold of 0.5, and the last column uses a
threshold we tuned for the imbalanced set.

| Model                 | Balanced test | Imbalanced test | Imbalanced, tuned threshold |
| --------------------- | ------------- | --------------- | --------------------------- |
| Logistic regression   | 0.941         | 0.824           | 0.866                       |
| SVM (RBF)             | 0.974         | 0.868           | 0.916                       |
| Random forest         | 0.962         | 0.883           | 0.914                       |
| CNN (from scratch)    | 0.986         | 0.964           | 0.968                       |
| ResNet18 (fine-tuned) | 0.995         | 0.977           | 0.986                       |

---

## Authors

This project was made by **Nipun Jayakumar**, **Tenzin Shrestha**, and **Minh Ngo**.

---

## Academic Reference

We created this project for **CS 6140 Machine Learning** at Northeastern University
in Fall 2026.

---

## Dataset Reference

The dataset comes from Q. D. Cao and Y. Choe, "Deep learning based damage detection
on post-hurricane satellite imagery," arXiv:1807.01688, 2018. It is available on
[Kaggle](https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage)
under the CC BY 4.0 license.

---