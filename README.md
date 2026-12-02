# Fake News Detection Using Explainable AI

TF-IDF + four classifiers (Logistic Regression, Naive Bayes, Random Forest, Linear SVM),
LIME explanations and a Streamlit web app. Implements the pipeline described in the seminar report.

## Project structure

```
app.py                  Streamlit web application
generate_sample_data.py Tiny synthetic demo data (smoke test only)
requirements.txt
src/preprocessing.py    load, label, clean_text()
src/train_models.py     TF-IDF, 80:20 split, train 4 models, save calibrated pipeline
src/evaluate.py         metrics, confusion matrices, ROC and PR curves -> reports/
src/explain.py          LIME helpers
data/raw/               put True.csv and Fake.csv here
models/  reports/       created automatically
```

## Run it

1. Python 3.9+ recommended. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
2. Get the dataset: download **Fake and Real News Dataset** from Kaggle
   (https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
   and place `True.csv` and `Fake.csv` in `data/raw/`.
   (No dataset yet? `python generate_sample_data.py` makes a tiny synthetic one just to test that everything runs.)
3. Train: `python -m src.train_models`
   - Random Forest on the full vocabulary needs ~8-16 GB RAM. On a small machine use
     `python -m src.train_models --max-features 50000`.
4. Evaluate (writes metrics.csv and PNG plots to `reports/`): `python -m src.evaluate`
5. Launch the app: `streamlit run app.py` (opens at http://localhost:8501)

## Notes

- Training the 44,898-article dataset takes several minutes (Random Forest is slowest).
- The app uses a **calibrated Linear SVM** pipeline, because plain LinearSVC has no
  probabilities and LIME needs them. The SVM comparison metrics in `evaluate.py` still use plain LinearSVC, as in the report.
- NLTK stop words download automatically on first run; if that fails, scikit-learn's stop-word list is used.
- Scores are high partly because all real articles come from Reuters (see report section 6.4); treat them as dataset-specific.
