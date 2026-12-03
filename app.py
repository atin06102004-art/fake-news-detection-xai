"""Streamlit app: Fake News Detection Using Explainable AI.  Run: streamlit run app.py"""
import os

import joblib
import pandas as pd
import streamlit as st

from src.explain import explain
from src.preprocessing import clean_text

MODEL_PATH = "models/model_pipeline.pkl"
METRICS_PATH = "reports/metrics.csv"

st.set_page_config(page_title="Fake News Detection (XAI)", page_icon="📰", layout="wide")

# ----------------------------------------------------------------------------
# Styling
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root { color-scheme: light; }
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
.stApp {
    background: radial-gradient(1000px 500px at 0% -10%, rgba(129,140,248,.18), transparent 60%),
                radial-gradient(800px 450px at 100% 0%, rgba(244,114,182,.14), transparent 55%),
                #f8fafc;
    color: #0f172a;
}
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] { color: #1e293b; }
.stApp [data-testid="stCaptionContainer"], .stApp small { color: #64748b !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding-top: 2rem; max-width: 1150px; }

/* Hero */
.hero {
    padding: 2.3rem 2.2rem; border-radius: 24px; margin-bottom: 1.5rem;
    background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 55%, #ec4899 120%);
    box-shadow: 0 20px 50px rgba(99,102,241,.28);
}
.hero h1 { font-size: 2.5rem; font-weight: 800; margin: 0 0 .5rem 0; letter-spacing: -.02em; color: #ffffff !important; }
.hero p { color: rgba(255,255,255,.92) !important; font-size: 1.05rem; margin: 0; max-width: 780px; line-height: 1.65; }
.hero b { color: #ffffff !important; }
.badges { margin-top: 1.2rem; display: flex; gap: .5rem; flex-wrap: wrap; }
.badge {
    font-size: .78rem; font-weight: 600; padding: .32rem .8rem; border-radius: 999px;
    background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.35); color: #ffffff !important;
}

/* Cards */
.card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 20px; padding: 1.4rem 1.5rem;
    box-shadow: 0 8px 24px rgba(15,23,42,.06); height: 100%;
}
.card h3 { margin: 0 0 .9rem 0; font-size: .8rem; color: #64748b !important; font-weight: 700;
           text-transform: uppercase; letter-spacing: .1em; }

/* Verdict */
.verdict { display: flex; align-items: center; gap: 1.5rem; }
.gauge {
    --p: 50; --c: #16a34a;
    width: 130px; height: 130px; border-radius: 50%; flex: none;
    background: conic-gradient(var(--c) calc(var(--p) * 1%), #e2e8f0 0);
    display: grid; place-items: center; position: relative;
}
.gauge::before { content: ""; position: absolute; inset: 12px; border-radius: 50%; background: #ffffff; }
.gauge span { position: relative; font-size: 1.6rem; font-weight: 800; color: #0f172a; }
.pill { display: inline-block; font-weight: 800; font-size: 1.6rem; letter-spacing: .04em; padding: .25rem 1rem; border-radius: 12px; }
.pill.real { color: #15803d; background: #dcfce7; border: 1px solid #86efac; }
.pill.fake { color: #be123c; background: #ffe4e6; border: 1px solid #fda4af; }
.sub { color: #64748b; font-size: .9rem; margin-top: .55rem; }

/* Probability bars */
.pbar { margin-bottom: .95rem; }
.pbar .lbl { display: flex; justify-content: space-between; font-size: .9rem; font-weight: 600; color: #334155; margin-bottom: .35rem; }
.track { height: 12px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }
.fill { height: 100%; border-radius: 999px; }
.fill.real { background: linear-gradient(90deg, #22c55e, #4ade80); }
.fill.fake { background: linear-gradient(90deg, #f43f5e, #fb7185); }

/* Word chips + influence bars */
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 1.1rem; }
.chip { padding: .35rem .85rem; border-radius: 999px; font-size: .88rem; font-weight: 600; }
.chip.real { background: #dcfce7; color: #15803d; border: 1px solid #86efac; }
.chip.fake { background: #ffe4e6; color: #be123c; border: 1px solid #fda4af; }
.irow { display: grid; grid-template-columns: 120px 1fr 70px; gap: .8rem; align-items: center; margin: .5rem 0; font-size: .9rem; }
.irow .w { color: #0f172a; font-weight: 600; }
.irow .v { color: #64748b; text-align: right; font-variant-numeric: tabular-nums; }
.itrack { height: 10px; background: #eef2f7; border-radius: 999px; overflow: hidden; }
.ifill { height: 100%; border-radius: 999px; }
.ifill.real { background: #22c55e; }
.ifill.fake { background: #f43f5e; }
.legend { font-size: .82rem; color: #64748b; margin-bottom: .7rem; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin: 0 .3rem 0 .7rem; }
.dot:first-child { margin-left: 0; }

/* Streamlit widgets */
.stTextArea textarea {
    background: #ffffff !important; color: #0f172a !important;
    border: 1px solid #cbd5e1 !important; border-radius: 14px !important;
    font-size: 1rem; line-height: 1.6; box-shadow: 0 2px 8px rgba(15,23,42,.04);
}
.stTextArea textarea::placeholder { color: #94a3b8 !important; }
.stTextArea textarea:focus { border-color: #6366f1 !important; box-shadow: 0 0 0 3px rgba(99,102,241,.2) !important; }
.stButton > button {
    border-radius: 12px; font-weight: 700; padding: .6rem 1.4rem; transition: all .2s ease;
    background: #ffffff; color: #334155; border: 1px solid #cbd5e1;
}
.stButton > button:hover { transform: translateY(-2px); border-color: #6366f1; color: #4338ca; }
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #6366f1, #8b5cf6); color: #ffffff; border: none;
    box-shadow: 0 8px 22px rgba(99,102,241,.35);
}
.stButton > button[kind="primary"]:hover { color: #ffffff; }
.stButton > button[kind="primary"] p { color: #ffffff !important; }
.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid #e2e8f0; }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: .6rem 1.1rem; font-weight: 600; color: #64748b; }
.stTabs [aria-selected="true"] { color: #4338ca !important; }
[data-testid="stMetric"] {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px; padding: .9rem 1.1rem;
    box-shadow: 0 6px 18px rgba(15,23,42,.05);
}
[data-testid="stMetricLabel"] p { color: #64748b !important; }
[data-testid="stMetricValue"] { color: #0f172a !important; }
.foot { text-align: center; color: #94a3b8; font-size: .82rem; margin-top: 2.5rem; line-height: 1.6; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
SAMPLES = {
    "Reuters-style (likely real)": (
        "WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a bipartisan bill to fund the "
        "federal government through the end of the fiscal year, averting a possible shutdown, "
        "officials said. The measure passed 68-31 and now goes to the House of Representatives, "
        "where lawmakers are expected to vote later this week, a spokesman for the majority "
        "leader told reporters."
    ),
    "Sensational (likely fake)": (
        "BREAKING!!! You will NOT believe what the mainstream media is hiding from you! Insiders "
        "reveal a shocking secret plot by elites to control everything, and patriots everywhere "
        "are furious. Share this before it gets deleted! Sources say the whole thing is a total "
        "disaster and nobody in the establishment wants you to know the truth."
    ),
}


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


def probability_bars(p_fake, p_real):
    return f"""
    <div class="pbar"><div class="lbl"><span>Real</span><span>{p_real*100:.1f}%</span></div>
      <div class="track"><div class="fill real" style="width:{p_real*100:.1f}%"></div></div></div>
    <div class="pbar"><div class="lbl"><span>Fake</span><span>{p_fake*100:.1f}%</span></div>
      <div class="track"><div class="fill fake" style="width:{p_fake*100:.1f}%"></div></div></div>
    """


def influence_html(pairs):
    """pairs: [(word, weight)] where + pushes towards Real and - towards Fake."""
    top = max(abs(v) for _, v in pairs) or 1.0
    chips = "".join(
        f'<span class="chip {"real" if v > 0 else "fake"}">{w}</span>' for w, v in pairs
    )
    rows = "".join(
        f'<div class="irow"><span class="w">{w}</span>'
        f'<div class="itrack"><div class="ifill {"real" if v > 0 else "fake"}" '
        f'style="width:{abs(v)/top*100:.0f}%"></div></div>'
        f'<span class="v">{v:+.3f}</span></div>'
        for w, v in sorted(pairs, key=lambda x: -abs(x[1]))
    )
    legend = ('<div class="legend"><span class="dot" style="background:#22c55e"></span>pushes towards REAL'
              '<span class="dot" style="background:#f43f5e"></span>pushes towards FAKE</div>')
    return f'{legend}<div class="chips">{chips}</div>{rows}'


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <h1>📰 Fake News Detection</h1>
      <p>Paste a news article and the model predicts <b>REAL</b> or <b>FAKE</b>. LIME then shows
         exactly which words drove the decision, so the result is explainable, not a black box.</p>
      <div class="badges">
        <span class="badge">TF-IDF</span><span class="badge">Calibrated Linear SVM</span>
        <span class="badge">LIME Explainability</span><span class="badge">ISOT Dataset</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Train it first with:  `python -m src.train_models`")
    st.stop()

tab_check, tab_perf, tab_about = st.tabs(["🔍 Check News", "📊 Model Performance", "ℹ️ About"])

# ----------------------------------------------------------------------------
# Tab 1: Check news
# ----------------------------------------------------------------------------
with tab_check:
    if "article" not in st.session_state:
        st.session_state["article"] = ""

    st.markdown("##### Try a sample or paste your own")
    c1, c2, c3 = st.columns([1, 1, 1])
    for col, (name, text) in zip((c1, c2), SAMPLES.items()):
        if col.button(name):
            st.session_state["article"] = text
    if c3.button("🧹 Clear"):
        st.session_state["article"] = ""

    article = st.text_area(
        "Paste the news article here (headline + body)",
        key="article", height=240,
        placeholder="Paste a full article here. At least 20 words for a reliable result...",
    )
    words = len(article.split())
    st.caption(f"{words} words")

    go = st.button("🚀 Check News", type="primary")

    if go:
        if not article.strip():
            st.warning("Please paste an article first.")
        elif words < 20:
            st.warning("Please enter a longer article (at least 20 words).")
        else:
            pipe = load_pipeline()
            proba = pipe.predict_proba([clean_text(article)])[0]   # [P(Fake), P(Real)]
            p_fake, p_real = float(proba[0]), float(proba[1])
            label = "REAL" if p_real >= 0.5 else "FAKE"
            conf = max(p_fake, p_real) * 100
            cls = label.lower()
            colour = "#16a34a" if label == "REAL" else "#e11d48"
            icon = "✅" if label == "REAL" else "🚨"

            left, right = st.columns([3, 2])
            with left:
                st.markdown(
                    f"""<div class="card"><h3>Verdict</h3>
                    <div class="verdict">
                      <div class="gauge" style="--p:{conf:.1f}; --c:{colour}"><span>{conf:.0f}%</span></div>
                      <div><span class="pill {cls}">{icon} {label}</span>
                      <div class="sub">Model confidence: {conf:.2f}%</div></div>
                    </div></div>""",
                    unsafe_allow_html=True,
                )
            with right:
                st.markdown(
                    f'<div class="card"><h3>Probabilities</h3>{probability_bars(p_fake, p_real)}</div>',
                    unsafe_allow_html=True,
                )

            st.write("")
            with st.spinner("Generating LIME explanation (a few seconds) ..."):
                exp = explain(pipe, article, n_words=10)
            pairs = exp.as_list()

            st.markdown(
                f'<div class="card"><h3>Why this prediction?</h3>{influence_html(pairs)}</div>',
                unsafe_allow_html=True,
            )

# ----------------------------------------------------------------------------
# Tab 2: Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    if os.path.exists(METRICS_PATH):
        df = pd.read_csv(METRICS_PATH)
        best = df.loc[df["Accuracy"].idxmax()]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best model", best["Model"])
        m2.metric("Accuracy", f"{best['Accuracy']*100:.2f}%")
        m3.metric("F1-score", f"{best['F1-score']*100:.2f}%")
        m4.metric("Models compared", len(df))
        st.write("")
        st.dataframe(
            df.style.format({c: "{:.4f}" for c in df.columns if c != "Model"}),
            hide_index=True,
        )
        st.bar_chart(df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]])
    else:
        st.info("Run `python -m src.evaluate` to generate model metrics.")

    imgs = [("reports/confusion_matrices.png", "Confusion matrices"),
            ("reports/roc_curves.png", "ROC curves"),
            ("reports/pr_curves.png", "Precision-Recall curves")]
    shown = [(p, c) for p, c in imgs if os.path.exists(p)]
    if shown:
        cols = st.columns(len(shown))
        for col, (p, c) in zip(cols, shown):
            col.image(p, caption=c)

# ----------------------------------------------------------------------------
# Tab 3: About
# ----------------------------------------------------------------------------
with tab_about:
    a, b = st.columns(2)
    a.markdown(
        """<div class="card"><h3>How it works</h3>
        <ol style="color:#475569;line-height:1.9;padding-left:1.1rem;margin:0">
        <li>Text is cleaned (links, punctuation, numbers, stop words removed)</li>
        <li>TF-IDF turns it into numeric features</li>
        <li>A calibrated Linear SVM outputs Real/Fake probabilities</li>
        <li>LIME perturbs the text to find the words that mattered most</li>
        </ol></div>""",
        unsafe_allow_html=True,
    )
    b.markdown(
        """<div class="card"><h3>Good to know</h3>
        <ul style="color:#475569;line-height:1.9;padding-left:1.1rem;margin:0">
        <li>Trained on the ISOT Fake and Real News dataset</li>
        <li>Real articles are mostly from Reuters, so scores are dataset-specific</li>
        <li>An assistive tool only, not a replacement for professional fact-checking</li>
        </ul></div>""",
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="foot">Assistive tool only. Not a replacement for professional fact-checking.<br>'
    "Trained on the ISOT Fake and Real News dataset; accuracy may not generalise to other sources.</div>",
    unsafe_allow_html=True,
)
