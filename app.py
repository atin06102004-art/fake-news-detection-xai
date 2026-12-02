"""Streamlit app: Fake News Detection Using Explainable AI.  Run: streamlit run app.py"""
import os

import joblib
import streamlit as st
import streamlit.components.v1 as components

from src.explain import explain
from src.preprocessing import clean_text

MODEL_PATH = "models/model_pipeline.pkl"

st.set_page_config(page_title="Fake News Detection (XAI)", page_icon="📰", layout="wide")


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


st.title("Fake News Detection Using Explainable AI")
st.write("Paste a news article (headline + body) below and press the button. "
         "The model predicts REAL or FAKE and LIME highlights the words that drove the decision.")

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Train it first with:  `python -m src.train_models`")
    st.stop()

article = st.text_area("Paste the news article here", height=250)

if st.button("Check News", type="primary"):
    if not article.strip():
        st.warning("Please paste an article first.")
    elif len(article.split()) < 20:
        st.warning("Please enter a longer article (at least 20 words).")
    else:
        pipe = load_pipeline()
        proba = pipe.predict_proba([clean_text(article)])[0]   # [P(Fake), P(Real)]
        label = "REAL" if proba[1] >= 0.5 else "FAKE"

        col1, col2 = st.columns(2)
        with col1:
            if label == "REAL":
                st.success(f"Prediction: {label}")
            else:
                st.error(f"Prediction: {label}")
            st.write("Confidence:", round(float(max(proba)) * 100, 2), "%")
            st.progress(float(max(proba)))
        with col2:
            st.caption("Probabilities")
            st.write({"Fake": round(float(proba[0]), 4), "Real": round(float(proba[1]), 4)})

        with st.spinner("Generating LIME explanation (a few seconds) ..."):
            exp = explain(pipe, article, n_words=10)
        st.subheader("Why this prediction?")
        st.caption("Green/orange words push towards the class shown in the LIME legend.")
        components.html(exp.as_html(), height=500, scrolling=True)
        st.table([{"Word": w, "Weight (+ = Real, - = Fake)": round(v, 4)}
                  for w, v in exp.as_list()])

st.divider()
st.caption("Assistive tool only - not a replacement for professional fact-checking. "
           "Trained on the ISOT Fake and Real News dataset; accuracy may not generalise to other sources.")
