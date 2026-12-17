# 🌸 Iris Flower Classifier

A simple, beginner-friendly machine learning project that predicts the species of
an Iris flower (*Iris setosa*, *Iris versicolor* or *Iris virginica*) from four
measurements, using a trained **Support Vector Machine (SVM)**.

```
FOUR NUMERICAL INPUTS  →  EXISTING SVM MODEL  →  IRIS SPECIES PREDICTION
```

Built for the **CodeAlpha Machine Learning Internship**.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.63.0-red)
![Tests](https://img.shields.io/badge/tests-88%20passed-brightgreen)

---

## Table of contents
1. [Project overview](#project-overview)
2. [Screenshots](#screenshots)
3. [Dataset](#dataset)
4. [How it works](#how-it-works)
5. [Folder structure](#folder-structure)
6. [Installation (Windows)](#installation-windows)
7. [Running the app](#running-the-app)
8. [Running the tests](#running-the-tests)
9. [Model evaluation results](#model-evaluation-results)
10. [Preserved files](#preserved-files)
11. [Troubleshooting](#troubleshooting)
12. [Version history](#version-history)
13. [Photo credits](#photo-credits)

---

## Project overview
The web app is a single, minimal page:

- **When it opens:** only the title *Iris Flower Classifier*, the subtitle *Predict the
  species of an Iris flower using machine learning.*, the four inputs
  (**Sepal Length (cm)**, **Sepal Width (cm)**, **Petal Length (cm)**,
  **Petal Width (cm)**, in two columns) and the **Predict Species** button (pressing
  Enter also works). No photographs are shown yet.
- **After Predict Species:** a result card next to the inputs (below them on a phone)
  with the predicted species (**Iris Setosa**, **Iris Versicolor** or **Iris
  Virginica**), the **model confidence**, a probability bar for each species and a
  photograph of **only the predicted species**.
- **Friendly validation:** clear messages for empty, invalid or out-of-range values;
  a warning for unusual (but valid) values.
- **Settings button** (gear, top right): opens a settings panel with **Light / Dark**
  mode, **Small / Medium / Large** font size and **Reset settings**. Changes apply
  immediately and keep the current result; the panel is hidden again with its close
  (✕) button or by clicking **Settings** again.
- **Design:** rounded cards, soft shadows, subtle hover effects and animations
  (switched off when the system asks for reduced motion), responsive on desktop and
  mobile. Everything works offline: the photographs, stylesheet and icon font are
  stored locally.

The app only **loads** the trained model `models/iris_model.joblib`; it never
retrains, replaces or changes it. The look lives in the `ui/` package and
`static/css/style.css`; the prediction logic in `utils/prediction.py` is unchanged.

## Screenshots

**When the app opens**: only the title, subtitle, four inputs and the Predict Species button.

![The app when it opens, with only the title, the four inputs and the Predict Species button](screenshots/app-start.png)

**Light mode**: Iris virginica measurements (6.7, 3.3, 5.7, 2.5) predicted with 97.4% confidence.

![The app in light mode, predicting Iris Virginica](screenshots/app-light.png)

**Dark mode**: Iris versicolor measurements (5.7, 2.8, 4.1, 1.3) predicted with 92.3% confidence.

![The app in dark mode, predicting Iris Versicolor](screenshots/app-dark.png)

**Settings panel**: opened with the gear **Settings** button; closed with ✕.

![The settings panel with Light/Dark mode, font size and Reset settings](screenshots/app-settings.png)

<details>
<summary><b>Mobile</b>: Iris setosa (5.1, 3.5, 1.4, 0.2) predicted with 98.3% confidence on a phone-sized screen.</summary>

<img src="screenshots/app-mobile.png" alt="The result card on a phone-sized screen, predicting Iris Setosa" width="360">

</details>

## Dataset
**File:** `data/Iris.csv`: 150 flowers (50 per species), R. A. Fisher (1936), UCI
Machine Learning Repository.

| Column | Role | Description |
|---|---|---|
| `Id` | not used | Row number 1-150 |
| `SepalLengthCm` | feature 1 | Sepal length in cm (4.3 - 7.9) |
| `SepalWidthCm` | feature 2 | Sepal width in cm (2.0 - 4.4) |
| `PetalLengthCm` | feature 3 | Petal length in cm (1.0 - 6.9) |
| `PetalWidthCm` | feature 4 | Petal width in cm (0.1 - 2.5) |
| `Species` | target | `Iris-setosa`, `Iris-versicolor` or `Iris-virginica` |

No missing values; balanced classes. `Id` is never used as a feature.

## How it works
1. `train_model.py` (already run) split the data 80/20 (stratified,
   `random_state=42`), compared five classifiers and saved the best one, an SVM
   pipeline (`StandardScaler` + calibrated `SVC`), with its metadata.
2. `app.py` loads that saved pipeline once.
3. When you click **Predict Species**, `utils/prediction.py`
   - checks that all four values are present, numeric and between 0.1 and 10 cm
     (and warns if a value is outside the range seen during training);
   - builds one row with the columns in the training order
     `SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm`;
   - calls `model.predict` for the species and `model.predict_proba` for the confidence.

Example: 5.1, 3.5, 1.4, 0.2 → **Iris Setosa**; 5.7, 2.8, 4.1, 1.3 → **Iris
Versicolor**; 6.7, 3.3, 5.7, 2.5 → **Iris Virginica**.

## Folder structure
```
Iris-Flower-Classification-V5/
├── app.py                  # Streamlit app: four inputs → existing SVM → species
├── train_model.py          # Training script that created the saved model (not needed to run the app)
├── requirements.txt        # Library versions
├── pytest.ini, README.md, .gitignore
├── .streamlit/config.toml  # Streamlit settings (base theme, toolbar)
├── ui/                     # Presentation only (no machine learning)
│   ├── theme.py            # Light/dark colours and font sizes → CSS variables
│   ├── flowers.py          # Species descriptions, photo credits, embedded photos
│   └── components.py       # HTML for the title, the result card and the settings panel title
├── static/
│   ├── css/style.css       # The stylesheet (cards, shadows, animations, responsive layout)
│   └── flowers/            # iris-setosa.jpg, iris-versicolor.jpg, iris-virginica.jpg + ATTRIBUTION.md
├── data/Iris.csv           # Original dataset (unchanged)
├── models/
│   ├── iris_model.joblib   # Trained SVM pipeline (unchanged)
│   └── model_metadata.json # Training summary (unchanged)
├── utils/
│   ├── config.py           # Paths, column names, settings
│   ├── data_loader.py      # Load and check Iris.csv
│   ├── preprocessing.py    # Cleaning and train/test split (training)
│   ├── model_utils.py      # Build, evaluate, save and load models
│   ├── visualization.py    # Training charts
│   └── prediction.py       # Input validation and SVM prediction
├── visualizations/         # Charts from training (used below)
├── screenshots/            # App screenshots shown in this README (start, light, dark, settings, mobile)
└── tests/                  # 88 automated tests
```

## Installation (Windows)
Requires Python 3.13 (64-bit) with the `py` launcher (installed with Python from
python.org). Open PowerShell in the project folder:
```powershell
py -m pip install -r requirements.txt
```
Optional, to keep the packages separate from other projects: create a virtual
environment first with `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1`.

## Running the app
```powershell
py -m streamlit run app.py
```
The app opens at <http://localhost:8501>. Enter the four measurements in
centimetres and click **Predict Species**. Click **Settings** (the gear at the top
right) to switch between light and dark mode, change the font size or reset the
settings; close the panel with ✕ or by clicking **Settings** again.

## Running the tests
```powershell
py -m pytest
```
**88 tests, all passing:**

| File | Tests | What it checks |
|---|---|---|
| `test_app.py` | 23 | **The first page shows only the title, subtitle, four inputs (in order) and the Predict Species button**: no photographs, gallery, introduction or settings; no photo upload; the Settings button opens the settings panel and its close button (or the Settings button) hides it; theme, font size and reset work, are kept when the panel is closed, and the result stays visible when they change; **each species predicted with only its own photograph on the page**; app result and confidence equal the model's output; inputs reach the model in the correct order; empty, partly empty and out-of-range inputs give friendly errors; unusual values give a warning; a missing model gives a friendly error |
| `test_ui.py` | 16 | Both themes define every colour the stylesheet uses; CSS for every theme and font size; the three photographs are local JPEGs, embedded byte-for-byte and credited; the result card holds one photograph; the title block holds only the title and subtitle; no confidence is shown if a model has no probabilities |
| `test_prediction.py` | 20 | One prediction per species with the saved model; probabilities sum to 1; **the model expects the features in dataset order and receives them in that order** (also when the input is written in another order); swapping two measurements changes the answer; text, comma decimals, empty, non-numeric, infinite and out-of-range values |
| `test_model.py` | 9 | The existing model loads; training, saving and loading work (in a temporary folder only); clear errors for missing or damaged files |
| `test_data_loader.py` | 7 | Loading and validating `Iris.csv` |
| `test_preprocessing.py` | 8 | Cleaning, Id removal, stratified split |
| `test_preservation.py` | 5 | **SHA-256 checksums of `Iris.csv`, `iris_model.joblib` and `model_metadata.json`**; the saved model is the SVM pipeline; the old photo-measurement and 3D features have not come back |

The tests never write to `data/` or `models/`.

## Model evaluation results
From `train_model.py` (stratified 80/20 split, `random_state=42`, 5-fold
cross-validation on the 120 training flowers):

| Model | CV accuracy | **Test accuracy** | Precision | Recall | F1-score |
|---|---|---|---|---|---|
| **Support Vector Machine** ✅ | **96.67% ± 1.67%** | **96.67%** | 96.97% | 96.67% | 96.66% |
| Decision Tree | 95.83% ± 2.64% | 96.67% | 96.97% | 96.67% | 96.66% |
| Random Forest | 95.00% ± 3.12% | 96.67% | 96.97% | 96.67% | 96.66% |
| Logistic Regression | 95.83% ± 2.64% | 93.33% | 93.33% | 93.33% | 93.33% |
| K-Nearest Neighbors | 95.83% ± 2.64% | 93.33% | 94.44% | 93.33% | 93.27% |

The SVM was selected for the best cross-validation accuracy with the smallest variation.

| Confusion matrix | Model comparison |
|---|---|
| ![Confusion matrix](visualizations/confusion_matrix.png) | ![Model comparison](visualizations/model_comparison.png) |

## Preserved files
These files are used exactly as they were created and are checked by
`tests/test_preservation.py`:

| File | SHA-256 |
|---|---|
| `data/Iris.csv` | `600AC44F23C2E6E0AE37DAAC8CEB2BABA4DF963EFA580EB31B3B576B28E34C55` |
| `models/iris_model.joblib` | `BD0C93D39B51E5D242B5E830DD2E216A1D56A43FF20C8A867A2E70335FBB8FCA` |
| `models/model_metadata.json` | `20438BF965201F3263D1B4733BAA1B693AD96CC7A8CBC4CE37FB06C69737E97F` |

Check them yourself in PowerShell:
```powershell
Get-FileHash data\Iris.csv, models\iris_model.joblib, models\model_metadata.json -Algorithm SHA256
```

## Troubleshooting
| Problem | Solution |
|---|---|
| `py` is not recognised | Install Python 3.13 from python.org (the `py` launcher is included). |
| `No module named streamlit` (or `sklearn`) | `py -m pip install -r requirements.txt` |
| Warning about the scikit-learn version | Install the version in `requirements.txt` (1.9.0), the one the model was trained with. |
| *The trained model could not be loaded* | `models/iris_model.joblib` is missing or damaged: restore the original file. |
| Port 8501 is already in use | `py -m streamlit run app.py --server.port 8502` |

## Version history
| Version | Changes |
|---|---|
| V1 | Training script, model comparison, SVM selected, Streamlit app |
| V2-V4 | Experiments with photo-based measurement (manual marking, calibration card) |
| V5 | **Simplified back to the core project:** four numerical inputs → existing SVM → species. All photo, YOLO, depth-estimation and 3D code removed. |
| V5 (UI) | Professional interface: light/dark theme, font sizes, result card with the predicted species' photograph, reference gallery, responsive design. Prediction logic unchanged. |
| V5 (minimal UI) | Minimal first page (title, subtitle, four inputs, button); the result card appears only after a prediction; settings moved into a panel behind a gear **Settings** button; introduction, statistics, gallery, model details and footer removed. Prediction logic unchanged. |

The dataset, the trained SVM model and its metadata are identical in all versions.

## Photo credits
The three flower photographs (the predicted species' photograph is shown in the result
card) come from Wikimedia Commons, cropped to a square and resized; they keep their
original licences (details in `static/flowers/ATTRIBUTION.md`):

| Species | Photographer | Licence |
|---|---|---|
| *Iris setosa* | Radomil | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| *Iris versicolor* | Danielle Langlois | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| *Iris virginica* | Frank Mayfield | [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/) |

---

**Dataset:** R. A. Fisher (1936), via the UCI Machine Learning Repository.
**Internship:** CodeAlpha, Machine Learning track.
