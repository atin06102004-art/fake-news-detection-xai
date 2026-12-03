"""Streamlit app: Fake News Detection Using Explainable AI.  Run: streamlit run app.py"""
import html
import os
import re

import joblib
import pandas as pd
import streamlit as st

from src.explain import explain
from src.preprocessing import clean_text

MODEL_PATH = "models/model_pipeline.pkl"
METRICS_PATH = "reports/metrics.csv"

st.set_page_config(page_title="Fake News Detection (XAI)", page_icon="📰", layout="centered")

# ----------------------------------------------------------------------------
# Styling: simple, clean, light
# ----------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
:root { color-scheme: light; --accent:#4f46e5; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0;
        --good:#16a34a; --goodbg:#e8f8ee; --bad:#dc2626; --badbg:#fdecec; }
html, body, [class*="css"], .stApp, button, textarea { font-family:'Inter', sans-serif !important; }
.stApp { background:#f8fafc; color:var(--ink); }
.stApp p, .stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"] { color:var(--ink); }
.stApp [data-testid="stCaptionContainer"] { color:var(--muted) !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top:2.2rem; max-width:860px; }

.title { text-align:center; margin-bottom:1.6rem; }
.title h1 { font-size:2.3rem; font-weight:800; letter-spacing:-.02em; margin:0; color:var(--ink) !important; }
.title h1 span { color:var(--accent); }
.title p { color:var(--muted) !important; margin:.5rem 0 0; font-size:1.02rem; }

.card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:1.4rem 1.5rem;
        box-shadow:0 4px 18px rgba(15,23,42,.05); margin-top:1rem; }
.card h4 { margin:0 0 .9rem; font-size:.95rem; font-weight:700; color:var(--ink) !important; }

.result { display:flex; align-items:center; gap:1.2rem; border-radius:16px; padding:1.3rem 1.5rem; margin-top:1.2rem; border:1px solid; }
.result.real { background:var(--goodbg); border-color:#bbf0cf; }
.result.fake { background:var(--badbg);  border-color:#f8c9c9; }
.result .icon { font-size:2.6rem; line-height:1; }
.result .label { font-size:1.9rem; font-weight:800; letter-spacing:.02em; line-height:1.1; }
.result.real .label { color:var(--good) !important; } .result.fake .label { color:var(--bad) !important; }
.result .meta { color:var(--muted) !important; font-size:.92rem; margin-top:.2rem; }
.result .pct { margin-left:auto; text-align:right; font-size:2rem; font-weight:800; }
.result.real .pct { color:var(--good) !important; } .result.fake .pct { color:var(--bad) !important; }
.result .pct small { display:block; font-size:.72rem; font-weight:600; color:var(--muted) !important; letter-spacing:.06em; text-transform:uppercase; }

.pbar { margin-bottom:.8rem; }
.pbar .lbl { display:flex; justify-content:space-between; font-size:.88rem; font-weight:600; margin-bottom:.3rem; }
.track { height:9px; background:#eef2f7; border-radius:999px; overflow:hidden; }
.fill { height:100%; border-radius:999px; }
.fill.real { background:var(--good); } .fill.fake { background:var(--bad); } .fill.brand { background:var(--accent); }

.chips { display:flex; flex-wrap:wrap; gap:.45rem; margin-bottom:.4rem; }
.chip { padding:.3rem .8rem; border-radius:999px; font-size:.85rem; font-weight:600; }
.chip.real { background:var(--goodbg); color:var(--good); } .chip.fake { background:var(--badbg); color:var(--bad); }
.legend { font-size:.8rem; color:var(--muted); margin-bottom:.8rem; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin:0 .35rem 0 .9rem; } .dot:first-child { margin-left:0; }
.excerpt { line-height:1.85; font-size:.98rem; color:#334155; max-height:260px; overflow:auto; }
.excerpt mark { padding:.05rem .3rem; border-radius:5px; font-weight:600; }
.excerpt mark.real { background:var(--goodbg); color:var(--good); } .excerpt mark.fake { background:var(--badbg); color:var(--bad); }

table.perf { width:100%; border-collapse:collapse; font-size:.92rem; }
table.perf th { text-align:left; color:var(--muted); font-size:.75rem; text-transform:uppercase; letter-spacing:.06em; padding:.6rem .7rem; border-bottom:1px solid var(--line); }
table.perf td { padding:.75rem .7rem; border-bottom:1px solid #f1f5f9; color:var(--ink); font-variant-numeric:tabular-nums; }
table.perf tr:last-child td { border-bottom:none; }
table.perf tr.best td { background:#eef2ff; font-weight:700; }

.stTextArea textarea { background:#fff !important; color:var(--ink) !important; border:1px solid #cbd5e1 !important; border-radius:12px !important;
                       font-size:1rem; line-height:1.6; padding:.9rem 1rem !important; }
.stTextArea textarea::placeholder { color:#94a3b8 !important; }
.stTextArea textarea:focus { border-color:var(--accent) !important; box-shadow:0 0 0 3px rgba(79,70,229,.15) !important; }
.stButton > button { border-radius:10px; font-weight:600; background:#fff; color:#334155; border:1px solid #cbd5e1; }
.stButton > button:hover { border-color:var(--accent); color:var(--accent); }
.stButton > button[kind="primary"] { background:var(--accent); color:#fff; border:none; padding:.65rem 1.4rem; }
.stButton > button[kind="primary"]:hover { background:#4338ca; color:#fff; }
.stButton > button[kind="primary"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-list"] { gap:.5rem; justify-content:center; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { font-weight:600; color:var(--muted); padding:.6rem 1rem; }
.stTabs [aria-selected="true"] { color:var(--accent) !important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--accent) !important; }
[data-testid="stImage"] img { border-radius:10px; border:1px solid var(--line); }
.foot { text-align:center; color:#94a3b8; font-size:.8rem; margin-top:2rem; line-height:1.6; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
SAMPLES = {
    "Try a real-style sample": (
        "WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a bipartisan bill to fund the "
        "federal government through the end of the fiscal year, averting a possible shutdown, "
        "officials said. The measure passed 68-31 and now goes to the House of Representatives, "
        "where lawmakers are expected to vote later this week, a spokesman for the majority "
        "leader told reporters."
    ),
    "Try a fake-style sample": (
        "BREAKING!!! You will NOT believe what the mainstream media is hiding from you! Insiders "
        "reveal a shocking secret plot by elites to control everything, and patriots everywhere "
        "are furious. Share this before it gets deleted! Sources say the whole thing is a total "
        "disaster and nobody in the establishment wants you to know the truth."
    ),
}

LEGEND = ('<div class="legend"><span class="dot" style="background:#16a34a"></span>pushes towards REAL'
          '<span class="dot" style="background:#dc2626"></span>pushes towards FAKE</div>')


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


def bar(label, value, kind):
    return (f'<div class="pbar"><div class="lbl"><span>{html.escape(label)}</span><span>{value*100:.1f}%</span></div>'
            f'<div class="track"><div class="fill {kind}" style="width:{value*100:.1f}%"></div></div></div>')


def chips_html(pairs):
    chips = "".join(f'<span class="chip {"real" if v > 0 else "fake"}">{html.escape(w)}</span>' for w, v in pairs)
    return f'{LEGEND}<div class="chips">{chips}</div>'


def highlighted_article(article, pairs):
    weights = {w.lower(): v for w, v in pairs}
    out, last = [], 0
    for m in re.finditer(r"[A-Za-z]+", article):
        v = weights.get(m.group(0).lower())
        out.append(html.escape(article[last:m.start()]))
        word = html.escape(m.group(0))
        out.append(f'<mark class="{"real" if v > 0 else "fake"}">{word}</mark>' if v is not None else word)
        last = m.end()
    out.append(html.escape(article[last:]))
    return '<div class="excerpt">' + "".join(out).replace("\n", "<br>") + "</div>"


def perf_table(df):
    best = df["Accuracy"].idxmax()
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = "".join(
        f'<tr class="{"best" if i == best else ""}"><td>{html.escape(r["Model"])}{" ⭐" if i == best else ""}</td>'
        + "".join(f"<td>{r[c]*100:.2f}%</td>" for c in df.columns[1:]) + "</tr>"
        for i, r in df.iterrows())
    return f'<table class="perf"><tr>{head}</tr>{rows}</table>'


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.markdown(
    '<div class="title"><h1>📰 Fake News <span>Detector</span></h1>'
    '<p>Paste a news article to see if it looks real or fake, and which words decided it.</p></div>',
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Train it first with:  `python -m src.train_models`")
    st.stop()

tab_check, tab_perf = st.tabs(["Check News", "Model Performance"])

with tab_check:
    if "article" not in st.session_state:
        st.session_state["article"] = ""

    c1, c2, c3 = st.columns([1.3, 1.3, 0.7])
    for col, (name, text) in zip((c1, c2), SAMPLES.items()):
        if col.button(name):
            st.session_state["article"] = text
    if c3.button("Clear"):
        st.session_state["article"] = ""

    article = st.text_area(
        "Article", key="article", height=220, label_visibility="collapsed",
        placeholder="Paste the news article here (headline + body, at least 20 words)...",
    )
    words = len(article.split())
    st.caption(f"{words} words")

    if st.button("Check News", type="primary"):
        if not article.strip():
            st.warning("Please paste an article first.")
        elif words < 20:
            st.warning("Please enter a longer article (at least 20 words).")
        else:
            pipe = load_pipeline()
            proba = pipe.predict_proba([clean_text(article)])[0]   # [P(Fake), P(Real)]
            p_fake, p_real = float(proba[0]), float(proba[1])
            real = p_real >= 0.5
            cls, label, icon = ("real", "REAL", "✅") if real else ("fake", "FAKE", "🚨")
            conf = max(p_fake, p_real) * 100

            st.markdown(
                f'<div class="result {cls}"><div class="icon">{icon}</div>'
                f'<div><div class="label">{label}</div><div class="meta">Prediction for this article</div></div>'
                f'<div class="pct">{conf:.1f}%<small>confidence</small></div></div>',
                unsafe_allow_html=True,
            )
            st.markdown(f'<div class="card"><h4>Probabilities</h4>{bar("Real", p_real, "real")}{bar("Fake", p_fake, "fake")}</div>',
                        unsafe_allow_html=True)

            with st.spinner("Generating LIME explanation (a few seconds) ..."):
                exp = explain(pipe, article, n_words=10)
            pairs = exp.as_list()

            st.markdown(
                f'<div class="card"><h4>Why this prediction?</h4>{chips_html(pairs)}'
                f'<div style="height:.6rem"></div>{highlighted_article(article, pairs)}</div>',
                unsafe_allow_html=True,
            )

with tab_perf:
    if os.path.exists(METRICS_PATH):
        df = pd.read_csv(METRICS_PATH)
        st.markdown(f'<div class="card"><h4>Test-set results</h4>{perf_table(df)}</div>', unsafe_allow_html=True)
    else:
        st.info("Run `python -m src.evaluate` to generate model metrics.")
    for p, c in [("reports/confusion_matrices.png", "Confusion matrices"),
                 ("reports/roc_curves.png", "ROC curves"),
                 ("reports/pr_curves.png", "Precision-Recall curves")]:
        if os.path.exists(p):
            st.image(p, caption=c)

st.markdown(
    '<div class="foot">Assistive tool only, not a replacement for professional fact-checking.<br>'
    "Trained on the ISOT Fake and Real News dataset; accuracy may not generalise to other sources.</div>",
    unsafe_allow_html=True,
)
