# Student Mark Prediction

A machine learning regression project that predicts a student's final grade (G3, 0–20) from demographic, school-related and prior-grade (G1, G2) features, using Python and scikit-learn.

## Highlights
- Exploratory analysis and preprocessing in `studentmarkpredication.ipynb`
- Complete training pipeline in `train_model.py`: one-hot encoding + scaling inside a scikit-learn `Pipeline`
- Model comparison: Ridge Regression vs Random Forest vs Gradient Boosting
- Evaluation with MAE, RMSE and R² on a held-out test set (80/20 split); predictions clipped to the valid 0–20 grade range
- Best model automatically selected and saved with `joblib`

## Tech Stack
Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · joblib

## Project Structure
```
student_mark_predication/
├── studentmarkpredication.ipynb   # EDA + preprocessing notebook
├── train_model.py                 # training + evaluation pipeline
├── mat2.csv                       # student performance dataset (; separated)
└── requirements.txt
```

## How to Run
```bash
pip install -r requirements.txt
python train_model.py
```

## Dataset
`mat2.csv` — student performance data with features such as school, sex, age, study time, failures, absences and period grades G1/G2. Target: final grade `G3`.

## Author
Atharv Vijay Vairal — Final-year BE IT (2027) · Python · SQL · Machine Learning
