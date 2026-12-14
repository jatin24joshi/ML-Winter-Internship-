# Week 3 - Titanic Model Comparison

## Project objective
Train two classification models on the Titanic dataset and compare them:
1. Logistic Regression
2. Random Forest Classifier

## Dataset and features
- Target: `survived` (0 = did not survive, 1 = survived)
- Input features: `pclass`, `age`, `fare`, `sibsp`, `sex`
- Split: 80% training and 20% testing (`random_state=42`, stratified)

## Run on your computer
1. Install Python 3.10 or newer.
2. Open this folder in VS Code / Terminal.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Run:
   `python train_models.py`

The script downloads `titanic.csv` automatically if it is not already in the project folder.
It saves the comparison table, classification reports, and confusion-matrix images in `outputs/`.

## Run in Google Colab
1. Upload `train_models.py` to Colab, or copy its code into a cell.
2. Install dependencies with `!pip install -r requirements.txt` if using the requirements file.
3. Run `!python train_models.py` after uploading the script.
4. Save the notebook to your Google Drive and copy its share link into the report/submission.

## Metrics
- Accuracy: overall fraction of correct predictions.
- Precision: among predicted survivors, fraction that actually survived.
- Recall: among actual survivors, fraction correctly identified.
- F1 score: harmonic mean of precision and recall.
- Confusion matrix: counts of true negatives, false positives, false negatives, and true positives.

## Important
Actual scores are generated when the script runs. Do not copy estimated scores into the report. Use `outputs/model_comparison.csv` to fill in the report's results table and explain which model is better on your run. A higher F1 score is used as the default comparison criterion, while accuracy, precision, recall, and the confusion matrices should also be considered.


## Actual Week 3 results (provided after running the experiment)

Dataset shape: 891 rows x 6 columns. Test set: 179 rows.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8045 | 0.7656 | 0.7101 | 0.7368 |
| Random Forest | 0.8212 | 0.7937 | 0.7246 | 0.7576 |

Random Forest performed better on this test split because it achieved higher accuracy, precision, recall, and F1 score. Its confusion matrix was [[97, 13], [19, 50]], compared with Logistic Regression's [[95, 15], [20, 49]].
