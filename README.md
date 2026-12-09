# ML Winter Internship – Week 2: Prepare the Data

## Files
- `notebooks/ML_Winter_Internship_Week2_Titanic.ipynb`: complete Google Colab/Jupyter notebook.
- `ML_Winter_Internship_Week2_Report.docx`: practical report.

## Run
1. Open https://colab.research.google.com/
2. Choose **File → Upload notebook** and select the `.ipynb` file.
3. Run all cells.
4. Save a copy to your Google Drive and add your Colab share link to the report.
5. Capture screenshots of the code and output and add them to your submission.

## Dataset
Titanic dataset from the seaborn-data GitHub repository.

## Selected features
`pclass`, `sex`, `age`, `fare`, and `sibsp`. Target: `survived`.

The preprocessing pipeline is fitted only on training data, then applied to test data, reducing data leakage.
