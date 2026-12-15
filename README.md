# Week 4 – Titanic Survival Prediction (Model Improvement)

## Project contents
- `week4_titanic_improvement.py` – complete training, tuning, evaluation and chart-generation script.
- `requirements.txt` – Python dependencies.
- `outputs/` – generated metrics and charts after running the script.

## Run in Google Colab
1. Open https://colab.research.google.com/
2. Create a new notebook.
3. Upload `week4_titanic_improvement.py` and run:
   `!pip install -r requirements.txt`
   `!python week4_titanic_improvement.py`
4. The script downloads the Titanic dataset through Seaborn on first run. Internet access is required.
5. Download the generated `outputs` folder and add your Colab notebook URL to the report.

## Run locally (Windows)
```powershell
py -m pip install -r requirements.txt
py week4_titanic_improvement.py
```

## Methods
1. Baseline Random Forest model.
2. Improvement 1: GridSearchCV hyperparameter tuning.
3. Improvement 2: feature engineering (`fare_per_person`).
4. Evaluation on a held-out test set using accuracy, precision, recall and F1-score.
5. Feature importance chart and confusion matrix.

## Important
The project uses a stratified 80/20 train-test split with a fixed random seed. The report contains your previously supplied baseline scores. Run the script to obtain the actual Week 4 tuned and engineered-model scores. Do not enter estimated scores as measured results.
