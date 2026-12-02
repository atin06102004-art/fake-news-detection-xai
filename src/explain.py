"""LIME explanation helpers (Report 4.10, 5.3.7)."""
from lime.lime_text import LimeTextExplainer

from src.preprocessing import clean_text

explainer = LimeTextExplainer(class_names=["Fake", "Real"])


def explain(pipe, article, n_words=10, num_samples=1000):
    """Return the LIME Explanation object for one raw article."""
    cleaned = clean_text(article)
    return explainer.explain_instance(
        cleaned, pipe.predict_proba, num_features=n_words, num_samples=num_samples)


def explain_as_list(pipe, article, n_words=10):
    """[(word, weight), ...]; positive weight pushes towards Real."""
    return explain(pipe, article, n_words).as_list()
