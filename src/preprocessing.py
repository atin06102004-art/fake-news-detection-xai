"""Data loading, labelling and text cleaning (Report sections 4.5, 5.3.1, 5.3.2)."""
import os
import re

import pandas as pd

LABEL_REAL = 1
LABEL_FAKE = 0


def _load_stopwords():
    """NLTK stop words if available (downloads once); otherwise scikit-learn's list."""
    try:
        from nltk.corpus import stopwords
        try:
            return set(stopwords.words("english"))
        except LookupError:
            import nltk
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        return set(ENGLISH_STOP_WORDS)


STOP = _load_stopwords()


def clean_text(text):
    """Lower-case, remove links, punctuation, numbers and stop words."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)   # links
    text = re.sub(r"[^a-z\s]", " ", text)         # punctuation, numbers
    words = [w for w in text.split() if w not in STOP]
    return " ".join(words)


def load_dataset(data_dir="data/raw", seed=42):
    """Read True.csv / Fake.csv, label (1 = real, 0 = fake), merge, shuffle, clean."""
    true_path = os.path.join(data_dir, "True.csv")
    fake_path = os.path.join(data_dir, "Fake.csv")
    for p in (true_path, fake_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"{p} not found. Download the Kaggle 'Fake and Real News Dataset' into "
                f"{data_dir}/ or run `python generate_sample_data.py` for a small demo set."
            )
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)
    true_df["label"] = LABEL_REAL
    fake_df["label"] = LABEL_FAKE
    df = pd.concat([true_df, fake_df], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df["content"] = df["title"] + " " + df["text"]
    df["clean"] = df["content"].apply(clean_text)
    return df
