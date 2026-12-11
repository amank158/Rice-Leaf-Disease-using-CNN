# Rice-Leaf-Disease-using-CNN
Rice leaf disease classifier (bacterial leaf blight, brown spot, leaf smut) using classical ML, CNNs and transfer learning, with a FastAPI web app for uploading and testing leaf photos.


# Rice Leaf Disease Detection

Classify rice leaf photos into three common diseases (**bacterial leaf blight**, **brown spot** and **leaf smut**) using classical machine learning and deep learning, then try the model in a small web app.

Capstone project PRCP-1001. The notebook covers data analysis, augmentation experiments, model comparison and a challenges report. The `app/` folder serves the trained model behind a simple upload page.

## Contents

- [Project overview](#project-overview)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Web app](#web-app)
- [Getting started](#getting-started)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [Tech stack](#tech-stack)

## Project overview

| Task | Where to find it |
|---|---|
| Data analysis report | Notebook, Section 2 |
| Classification model | Notebook, Sections 4, 6 and 7 |
| Data augmentation analysis | Notebook, Section 5 |
| Model comparison report | Notebook, Section 8 |
| Challenges report | Notebook, Section 10 |

## Dataset

About 120 JPG photos of diseased rice leaves in three classes (about 40 each):

- Bacterial leaf blight
- Brown spot
- Leaf smut

Download: [PRCP-1001-RiceLeaf.zip](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1001-RiceLeaf.zip)

The images are not included in this repository. Unzip them so you have one folder per class, for example:

```
data/
├── Bacterial leaf blight/
├── Brown spot/
└── Leaf smut/
```

Things worth knowing about the data (see the notebook for the evidence):

- The Leaf smut folder has 39 images, not 40.
- Image sizes vary a lot. Most photos are very wide (3081 x 897 pixels) and a few are small thumbnails.
- All Bacterial leaf blight photos are high resolution, while the other two classes mix sizes. A model could partly learn image quality instead of disease, so all images are resized to one size before training.

## Approach

1. **Split first.** Stratified 70 / 15 / 15 train, validation and test split, done before any augmentation so no augmented copy of a training image leaks into validation or test.
2. **Classical baseline.** Colour histograms, colour moments, LBP texture and HOG features, fed to Random Forest, SVM, Logistic Regression and KNN.
3. **Augmentation study.** Flips, rotation, zoom, translation, brightness and contrast, compared on a small CNN with no, light and strong augmentation.
4. **Custom CNN** trained from scratch with the best augmentation level.
5. **Transfer learning.** MobileNetV2, ResNet50 and EfficientNetB0 pretrained on ImageNet, trained in two stages (new head first, then fine-tuning the last layers at a low learning rate).
6. **Evaluation.** All models are scored on the same held-out test set using accuracy and macro F1. Classical models are also cross-validated with 5-fold stratified K-fold, because the test set is only about 18 images.

## Results

> Fill this table in after running the notebook. With such a small test set, a difference of one or two images between models is not meaningful, so read these numbers together with the cross-validation scores.

| Model | Test accuracy | Test macro F1 |
|---|---|---|
| Random Forest | | |
| SVM (RBF) | | |
| Logistic Regression | | |
| KNN | | |
| Custom CNN | | |
| MobileNetV2 (fine-tuned) | | |
| ResNet50 (fine-tuned) | | |
| EfficientNetB0 (fine-tuned) | | |

**Recommended model for production:** _name of the model, and why (accuracy, size, speed)._

## Web app

The `app/` folder contains a FastAPI server and a single-page upload interface. Drop in a leaf photo to see the predicted disease, a confidence bar for each class, and short guidance. If the model's confidence is below 60%, the page asks for a clearer photo instead of trusting the answer.

Add a screenshot here once you have one:

```
![Web app screenshot](docs/screenshot.png)
```

## Getting started

### 1. Train the model

1. Open `notebook/PRCP-1001-RiceLeaf.ipynb` in Google Colab (GPU recommended) or Jupyter.
2. Set `DATA_DIR` in the setup cell to your data folder.
3. Run all cells. The notebook saves `rice_leaf_model.keras` and `class_names.json`.

### 2. Run the web app

```bash
cd app
pip install -r requirements.txt
# copy rice_leaf_model.keras and class_names.json into this folder
uvicorn app:app --reload
```

Open http://127.0.0.1:8000.

To try the interface without a trained model, start it in demo mode. The results are random placeholders, and the page says so:

```bash
RICE_DEMO=1 uvicorn app:app --reload
```

On Windows PowerShell, use `$env:RICE_DEMO="1"; uvicorn app:app --reload`.

### API

`POST /predict` with a multipart form field named `file`:

```json
{
  "label": "Brown spot",
  "confidence": 0.91,
  "probs": {"Bacterial leaf blight": 0.05, "Brown spot": 0.91, "Leaf smut": 0.04},
  "demo": false
}
```

`GET /health` returns the loaded class names and whether demo mode is on.

## Repository structure

```
.
├── notebook/
│   └── PRCP-1001-RiceLeaf.ipynb   # analysis, models, comparison, challenges report
├── app/
│   ├── app.py                     # FastAPI backend
│   ├── index.html                 # upload interface
│   └── requirements.txt
├── .gitignore
└── README.md
```

## Limitations

- The model learned from about 120 photos, so it is a first look, not a diagnosis. Confirm with an agricultural extension officer before treating a crop.
- Photos in the dataset are mostly clear shots of single leaves. Field photos with cluttered backgrounds, shadows or several leaves may perform worse.
- Only three diseases are covered. A healthy leaf or a different disease will still be assigned to one of the three classes.
- The transfer-learning models contain a custom preprocessing layer. Load saved models with the same Python and TensorFlow versions used to train them, and only load model files you created yourself (`app.py` uses `safe_mode=False`).

## Tech stack

Python, TensorFlow / Keras, scikit-learn, scikit-image, OpenCV, pandas, Matplotlib, Seaborn, FastAPI, HTML / CSS / JavaScript.

## Author

Built by Swatantra
