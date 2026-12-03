# Water Quality Prediction and Analysis

A VOIS AICTE Batch 2 (2026-2027) machine learning project that predicts whether a water sample is potable or non-potable from nine chemical and physical measurements.

## Problem statement

Water quality depends on multiple interacting measurements. Missing values, unequal class counts, and the need for fair model evaluation make direct interpretation difficult. This project cleans the dataset, performs exploratory analysis, trains three classifiers, compares performance, and provides a sample prediction interface.

## Dataset

The project uses `data/water_potability.csv` (3,276 rows, 10 columns). The target is `Potability`: `0` means non-potable and `1` means potable.

Missing values:

| Feature | Missing values |
|---|---:|
| ph | 491 |
| Sulfate | 781 |
| Trihalomethanes | 162 |

## Technologies

- Python
- pandas and NumPy
- matplotlib and seaborn
- scikit-learn
- joblib
- Jupyter Notebook
- Streamlit

## Algorithms

- Logistic Regression
- Decision Tree
- Random Forest

All classifiers are combined with median-imputation and scaling pipelines fitted only on training data.

## Installation

```bash
cd water-quality-prediction
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the notebook

```bash
jupyter notebook notebooks/Water_Quality_Prediction_Analysis.ipynb
```

## Train the models

```bash
python3 src/train.py
```

Saved complete pipelines are written to `models/`. The best model is based primarily on test F1-score.

## Run the prediction app

```bash
streamlit run app.py
```

## Make a command-line prediction

```bash
python3 src/predict.py 7.04 196.97 20927.83 7.13 333.07 421.88 14.22 66.62 3.96
```

## Evaluation

The executed notebook and `visualizations/model_comparison.csv` contain the actual test-set metrics. Accuracy is not used alone because the target classes are unequal.

## Project structure

```text
water-quality-prediction/
├── data/
├── notebooks/
├── models/
├── visualizations/
├── src/
├── app.py
├── requirements.txt
└── README.md
```

## Limitations

- The dataset has unequal class counts.
- Laboratory conditions, sampling frequency, and geographic context are limited.
- Feature importance indicates model association, not scientific causation.
- Results should not replace certified laboratory testing or regulatory standards.

## Future scope

Add time-series monitoring, additional tuned classifiers, cross-validation, explainable-AI tools, external validation, and integration with certified water-monitoring systems.

## Disclaimer

Predictions are for educational analysis only and are not proof of drinking-water safety.

## GitHub setup

```bash
git init
git add .
git commit -m "Complete water quality prediction project"
git branch -M main
git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
git push -u origin main
```
