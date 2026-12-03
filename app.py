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

st.set_page_config(page_title="Fake News Detection (XAI)", page_icon="📰", layout="wide")

# ----------------------------------------------------------------------------
# Styling: purple, light
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }

:root { color-scheme: light; --ink:#0f172a; --muted:#64748b; --line:#e5e9f2; --brand:#6366f1; --brand2:#8b5cf6;
        --good:#16a34a; --goodbg:#dcfce7; --goodln:#86efac; --bad:#e11d48; --badbg:#ffe4e6; --badln:#fda4af; }
html, body, [class*="css"], .stApp, button, textarea { font-family:'Plus Jakarta Sans', sans-serif !important; }
.stApp {
    background:
      radial-gradient(900px 480px at -5% -8%, rgba(99,102,241,.16), transparent 60%),
      radial-gradient(800px 420px at 105% 0%, rgba(236,72,153,.12), transparent 55%),
      #f6f8fc;
    color: var(--ink);
}
.stApp p, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] { color:#1e293b; }
.stApp [data-testid="stCaptionContainer"] { color:var(--muted) !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top:1.6rem; max-width:1120px; }

@keyframes fadeUp { from { opacity:0; transform:translateY(14px); } to { opacity:1; transform:none; } }
@keyframes grow  { from { width:0; } }
@keyframes sweep { from { --p:0; } }


/* About strip */
.about { display:flex; gap:1.2rem; align-items:flex-start; background:#fff; border:1px solid var(--line); border-left:5px solid #7c3aed;
         border-radius:18px; padding:1.1rem 1.4rem; margin-bottom:1.2rem; box-shadow:0 8px 24px rgba(15,23,42,.05); animation:fadeUp .5s ease both; }
.about .ico { font-size:1.8rem; line-height:1; }
.about h2 { margin:0 0 .35rem; font-size:1rem; font-weight:800; color:var(--ink) !important; }
.about p { margin:0; color:#475569 !important; font-size:.94rem; line-height:1.7; }
.about b { color:#4338ca !important; }

/* Hero */
.hero { position:relative; overflow:hidden; padding:2.3rem 2.4rem 2rem; border-radius:28px; margin-bottom:1.6rem;
        background:linear-gradient(125deg,#4f46e5 0%,#7c3aed 50%,#db2777 115%); box-shadow:0 24px 60px rgba(79,70,229,.30); animation:fadeUp .6s ease both; }
.hero::before, .hero::after { content:""; position:absolute; border-radius:50%; background:rgba(255,255,255,.10); }
.hero::before { width:320px; height:320px; right:-80px; top:-120px; }
.hero::after  { width:200px; height:200px; right:160px; bottom:-110px; background:rgba(255,255,255,.07); }
.eyebrow { display:inline-block; font-size:.74rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; color:#fff !important;
           background:rgba(255,255,255,.18); padding:.3rem .8rem; border-radius:999px; margin-bottom:.9rem; }
.hero h1 { position:relative; font-size:2.7rem; line-height:1.1; font-weight:800; margin:0 0 .7rem; letter-spacing:-.03em; color:#fff !important; }
.hero p  { position:relative; color:rgba(255,255,255,.92) !important; font-size:1.05rem; margin:0; max-width:700px; line-height:1.7; }
.hero b  { color:#fff !important; }
.stats { position:relative; display:flex; gap:.9rem; margin-top:1.6rem; flex-wrap:wrap; }
.stat { background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.28); border-radius:16px; padding:.7rem 1.1rem; min-width:130px; backdrop-filter:blur(6px); }
.stat .n { font-size:1.45rem; font-weight:800; color:#fff !important; line-height:1.1; }
.stat .t { font-size:.76rem; color:rgba(255,255,255,.85) !important; margin-top:.15rem; }

/* Cards */
.card { background:#fff; border:1px solid var(--line); border-radius:22px; padding:1.5rem 1.6rem; height:100%;
        box-shadow:0 1px 2px rgba(15,23,42,.04), 0 14px 34px rgba(15,23,42,.06); animation:fadeUp .55s ease both; }
.card.real { border-top:5px solid var(--good); } .card.fake { border-top:5px solid var(--bad); }
.card h3 { margin:0 0 1rem; font-size:.76rem; color:var(--muted) !important; font-weight:700; text-transform:uppercase; letter-spacing:.12em; }
.card p, .card li { color:#475569 !important; line-height:1.7; font-size:.95rem; }
.card p { margin:.3rem 0 .6rem; }
.card ul { margin:.3rem 0; padding-left:1.1rem; }
.section-title { font-size:1.2rem; font-weight:800; color:var(--ink) !important; margin:.2rem 0 .1rem; }
.section-sub { color:var(--muted) !important; font-size:.92rem; margin-bottom:.9rem; }
.gap { height:1rem; }

/* Verdict */
.verdict { display:flex; align-items:center; gap:1.6rem; }
.gauge { --p:50; --c:#16a34a; width:140px; height:140px; border-radius:50%; flex:none; position:relative; display:grid; place-items:center;
         background:conic-gradient(var(--c) calc(var(--p) * 1%), #eaeef6 0); animation:sweep 1.1s ease-out both; }
.gauge::before { content:""; position:absolute; inset:13px; border-radius:50%; background:#fff; box-shadow:inset 0 2px 8px rgba(15,23,42,.06); }
.gauge span { position:relative; text-align:center; font-size:1.7rem; font-weight:800; color:var(--ink); line-height:1; }
.gauge small { display:block; font-size:.62rem; font-weight:700; letter-spacing:.1em; color:var(--muted); margin-top:.3rem; text-transform:uppercase; }
.pill { display:inline-flex; align-items:center; gap:.45rem; font-weight:800; font-size:1.7rem; letter-spacing:.03em; padding:.3rem 1.05rem; border-radius:14px; }
.pill.real { color:#15803d; background:var(--goodbg); border:1px solid var(--goodln); }
.pill.fake { color:#be123c; background:var(--badbg); border:1px solid var(--badln); }
.sub { color:var(--muted); font-size:.92rem; margin-top:.7rem; line-height:1.55; }

/* Bars */
.pbar { margin-bottom:1rem; }
.pbar .lbl { display:flex; justify-content:space-between; font-size:.9rem; font-weight:700; color:#334155; margin-bottom:.35rem; }
.track { height:12px; background:#eaeef6; border-radius:999px; overflow:hidden; }
.fill { height:100%; border-radius:999px; animation:grow 1s ease-out both; }
.fill.real { background:linear-gradient(90deg,#22c55e,#4ade80); } .fill.fake { background:linear-gradient(90deg,#f43f5e,#fb7185); }
.fill.brand { background:linear-gradient(90deg,#6366f1,#a78bfa); }

/* Explanation */
.chips { display:flex; flex-wrap:wrap; gap:.5rem; margin-bottom:1.1rem; }
.chip { padding:.36rem .85rem; border-radius:999px; font-size:.88rem; font-weight:700; }
.chip.real { background:var(--goodbg); color:#15803d; border:1px solid var(--goodln); }
.chip.fake { background:var(--badbg); color:#be123c; border:1px solid var(--badln); }
.irow { display:grid; grid-template-columns:120px 1fr 64px; gap:.8rem; align-items:center; margin:.5rem 0; font-size:.9rem; }
.irow .w { color:var(--ink); font-weight:700; } .irow .v { color:var(--muted); text-align:right; font-variant-numeric:tabular-nums; }
.itrack { height:10px; background:#eef1f7; border-radius:999px; overflow:hidden; }
.ifill { height:100%; border-radius:999px; animation:grow .9s ease-out both; }
.ifill.real { background:#22c55e; } .ifill.fake { background:#f43f5e; }
.legend { font-size:.82rem; color:var(--muted); margin-bottom:.8rem; }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin:0 .35rem 0 .8rem; } .dot:first-child { margin-left:0; }
.excerpt { line-height:1.9; font-size:1rem; color:#334155; max-height:300px; overflow:auto; padding-right:.4rem; }
.excerpt mark { padding:.08rem .3rem; border-radius:6px; font-weight:700; }
.excerpt mark.real { background:var(--goodbg); color:#15803d; } .excerpt mark.fake { background:var(--badbg); color:#be123c; }

/* Table */
table.perf { width:100%; border-collapse:separate; border-spacing:0; font-size:.92rem; }
table.perf th { text-align:left; color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:.1em; padding:.7rem .9rem; border-bottom:1px solid var(--line); }
table.perf td { padding:.8rem .9rem; border-bottom:1px solid #f0f3f9; color:#1e293b; font-variant-numeric:tabular-nums; }
table.perf tr:last-child td { border-bottom:none; }
table.perf tr.best td { background:#f5f3ff; font-weight:700; }
table.perf tr.best td:first-child { border-radius:12px 0 0 12px; } table.perf tr.best td:last-child { border-radius:0 12px 12px 0; }
.star { color:#7c3aed; margin-left:.35rem; }

/* Theory */
.flow { display:flex; align-items:stretch; gap:.4rem; flex-wrap:wrap; }
.flow .node { flex:1; min-width:120px; background:#f5f3ff; border:1px solid #ddd6fe; border-radius:14px; padding:.8rem .9rem; text-align:center; }
.flow .node b { display:block; color:#4338ca !important; font-size:.9rem; }
.flow .node span { color:#64748b !important; font-size:.78rem; }
.flow .arr { align-self:center; color:#a78bfa; font-size:1.3rem; font-weight:800; }
.num { display:inline-grid; place-items:center; width:28px; height:28px; border-radius:50%; color:#fff !important; font-weight:800; font-size:.82rem;
       background:linear-gradient(135deg,#6366f1,#8b5cf6); margin-right:.6rem; vertical-align:middle; }
.th-title { font-size:1.05rem; font-weight:800; color:var(--ink) !important; margin:0 0 .5rem; display:flex; align-items:center; }
.formula { background:#f5f3ff; border:1px dashed #c4b5fd; border-radius:12px; padding:.7rem 1rem; margin:.6rem 0; color:#4338ca !important;
           font-family:'Courier New', monospace !important; font-size:.9rem; font-weight:700; }
.ba { display:grid; grid-template-columns:1fr; gap:.5rem; margin:.6rem 0; }
.ba div { border-radius:12px; padding:.7rem .9rem; font-size:.88rem; line-height:1.6; }
.ba .before { background:#fff1f2; color:#9f1239 !important; border:1px solid #fecdd3; }
.ba .after  { background:#f0fdf4; color:#166534 !important; border:1px solid #bbf7d0; }
.ba small { display:block; font-weight:800; letter-spacing:.1em; text-transform:uppercase; font-size:.66rem; margin-bottom:.2rem; opacity:.85; }
.tag { display:inline-block; background:#eef2ff; color:#4338ca !important; font-weight:700; font-size:.78rem; padding:.2rem .65rem; border-radius:999px; margin:.15rem .25rem .15rem 0; }
.glossary { display:grid; grid-template-columns:repeat(2,1fr); gap:.8rem; }
.glossary div { background:#faf9ff; border:1px solid #ece9fe; border-radius:14px; padding:.8rem 1rem; font-size:.88rem; color:#475569; line-height:1.6; }
.glossary b { color:#4338ca; display:block; margin-bottom:.15rem; }

/* Widgets */
.stTextArea textarea { background:#fff !important; color:var(--ink) !important; border:1.5px solid #d6dcea !important; border-radius:16px !important;
                       font-size:1rem; line-height:1.65; padding:1rem 1.1rem !important; box-shadow:0 2px 10px rgba(15,23,42,.04); }
.stTextArea textarea::placeholder { color:#94a3b8 !important; }
.stTextArea textarea:focus { border-color:var(--brand) !important; box-shadow:0 0 0 4px rgba(99,102,241,.16) !important; }
.stButton > button { border-radius:14px; font-weight:700; padding:.65rem 1.4rem; transition:all .2s ease; background:#fff; color:#334155; border:1.5px solid #d6dcea; }
.stButton > button:hover { transform:translateY(-2px); border-color:var(--brand); color:#4338ca; box-shadow:0 8px 20px rgba(99,102,241,.14); }
.stButton > button[kind="primary"] { background:linear-gradient(90deg,#4f46e5,#7c3aed); color:#fff; border:none; box-shadow:0 10px 26px rgba(99,102,241,.38); }
.stButton > button[kind="primary"]:hover { color:#fff; box-shadow:0 14px 30px rgba(99,102,241,.5); }
.stButton > button[kind="primary"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-list"] { gap:.3rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding:.7rem 1.2rem; font-weight:700; color:var(--muted); border-radius:12px 12px 0 0; }
.stTabs [aria-selected="true"] { color:#4338ca !important; }
.stTabs [data-baseweb="tab-highlight"] { background:#6366f1 !important; height:3px; }
.steps { display:flex; gap:.8rem; flex-wrap:wrap; margin:.2rem 0 1rem; }
.step { display:flex; align-items:center; gap:.55rem; font-size:.88rem; font-weight:600; color:#475569; }
.step i { font-style:normal; width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-size:.78rem; font-weight:800; color:#fff; background:linear-gradient(135deg,#6366f1,#8b5cf6); }
.foot { text-align:center; color:#94a3b8; font-size:.82rem; margin-top:2.6rem; line-height:1.7; }
@media (max-width:700px) { .glossary { grid-template-columns:1fr; } .hero h1 { font-size:2rem; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
SAMPLES = {
    "📄 Reuters-style sample": (
        "WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a bipartisan bill to fund the "
        "federal government through the end of the fiscal year, averting a possible shutdown, "
        "officials said. The measure passed 68-31 and now goes to the House of Representatives, "
        "where lawmakers are expected to vote later this week, a spokesman for the majority "
        "leader told reporters."
    ),
    "🔥 Sensational sample": (
        "BREAKING!!! You will NOT believe what the mainstream media is hiding from you! Insiders "
        "reveal a shocking secret plot by elites to control everything, and patriots everywhere "
        "are furious. Share this before it gets deleted! Sources say the whole thing is a total "
        "disaster and nobody in the establishment wants you to know the truth."
    ),
}

LEGEND = ('<div class="legend"><span class="dot" style="background:#22c55e"></span>pushes towards REAL'
          '<span class="dot" style="background:#f43f5e"></span>pushes towards FAKE</div>')


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return pd.read_csv(METRICS_PATH) if os.path.exists(METRICS_PATH) else None


def probability_bars(p_fake, p_real):
    return f"""
    <div class="pbar"><div class="lbl"><span>🟢 Real</span><span>{p_real*100:.1f}%</span></div>
      <div class="track"><div class="fill real" style="width:{p_real*100:.1f}%"></div></div></div>
    <div class="pbar"><div class="lbl"><span>🔴 Fake</span><span>{p_fake*100:.1f}%</span></div>
      <div class="track"><div class="fill fake" style="width:{p_fake*100:.1f}%"></div></div></div>"""


def influence_html(pairs):
    top = max(abs(v) for _, v in pairs) or 1.0
    chips = "".join(f'<span class="chip {"real" if v > 0 else "fake"}">{html.escape(w)}</span>' for w, v in pairs)
    rows = "".join(
        f'<div class="irow"><span class="w">{html.escape(w)}</span>'
        f'<div class="itrack"><div class="ifill {"real" if v > 0 else "fake"}" style="width:{abs(v)/top*100:.0f}%"></div></div>'
        f'<span class="v">{v:+.3f}</span></div>'
        for w, v in sorted(pairs, key=lambda x: -abs(x[1])))
    return f'{LEGEND}<div class="chips">{chips}</div>{rows}'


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
    return LEGEND + '<div class="excerpt">' + "".join(out).replace("\n", "<br>") + "</div>"


def perf_table(df):
    best = df["Accuracy"].idxmax()
    head = "".join(f"<th>{c}</th>" for c in df.columns)
    rows = ""
    for i, r in df.iterrows():
        cells = f'<td>{html.escape(r["Model"])}{"<span class=star>★</span>" if i == best else ""}</td>' + "".join(
            f"<td>{r[c]*100:.2f}%</td>" for c in df.columns[1:])
        rows += f'<tr class="{"best" if i == best else ""}">{cells}</tr>'
    return f'<table class="perf"><tr>{head}</tr>{rows}</table>'


def accuracy_bars(df):
    lo = max(0.0, df["Accuracy"].min() - 0.05)
    rows = "".join(
        f'<div class="pbar"><div class="lbl"><span>{html.escape(r["Model"])}</span><span>{r["Accuracy"]*100:.2f}%</span></div>'
        f'<div class="track"><div class="fill brand" style="width:{(r["Accuracy"]-lo)/(1-lo)*100:.1f}%"></div></div></div>'
        for _, r in df.sort_values("Accuracy", ascending=False).iterrows())
    return f'<div class="card"><h3>Accuracy by model</h3>{rows}</div>'


# ----------------------------------------------------------------------------
# Hero
# ----------------------------------------------------------------------------
metrics = load_metrics()
best_acc = f"{metrics['Accuracy'].max()*100:.1f}%" if metrics is not None else "99%+"
n_models = len(metrics) if metrics is not None else 4

st.markdown(
    f"""
    <div class="about"><div class="ico">💡</div><div>
      <h2>About this project</h2>
      <p>This app uses machine learning to judge whether a news article is <b>real or fake</b>. It cleans the text,
      converts it into numbers with <b>TF-IDF</b>, and classifies it with a calibrated <b>Linear SVM</b>
      ({best_acc} test accuracy). Unlike most detectors, it also explains itself: <b>LIME</b> highlights the exact
      words behind every verdict. It judges writing style, not facts, so always verify important news with trusted sources.</p>
    </div></div>""",
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
      <span class="eyebrow">Explainable AI · NLP</span>
      <h1>Is this news real or fake?</h1>
      <p>Paste any news article and get an instant verdict. Then see <b>exactly which words</b>
         convinced the model, powered by LIME, so the result is never a black box.</p>
      <div class="stats">
        <div class="stat"><div class="n">{best_acc}</div><div class="t">Best test accuracy</div></div>
        <div class="stat"><div class="n">{n_models}</div><div class="t">Models compared</div></div>
        <div class="stat"><div class="n">44,898</div><div class="t">Training articles</div></div>
        <div class="stat"><div class="n">LIME</div><div class="t">Word-level explanations</div></div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Train it first with:  `python -m src.train_models`")
    st.stop()

tab_check, tab_how, tab_perf = st.tabs(["🔍  Check News", "🧠  How It Works", "📊  Model Performance"])

# ----------------------------------------------------------------------------
# Tab 1: Check news
# ----------------------------------------------------------------------------
with tab_check:
    if "article" not in st.session_state:
        st.session_state["article"] = ""

    st.markdown('<div class="section-title">Analyse an article</div>'
                '<div class="section-sub">Paste a headline and body, or try one of the samples.</div>'
                '<div class="steps"><div class="step"><i>1</i>Paste article</div>'
                '<div class="step"><i>2</i>Get verdict</div><div class="step"><i>3</i>See why</div></div>',
                unsafe_allow_html=True)

    c1, c2, c3, _ = st.columns([1.2, 1.2, 0.8, 2])
    for col, (name, text) in zip((c1, c2), SAMPLES.items()):
        if col.button(name):
            st.session_state["article"] = text
    if c3.button("🧹 Clear"):
        st.session_state["article"] = ""

    article = st.text_area(
        "Article", key="article", height=230, label_visibility="collapsed",
        placeholder="Paste a full news article here (at least 20 words for a reliable result)...",
    )
    words = len(article.split())
    st.caption(f"{words} words" + ("" if words >= 20 else "  ·  need at least 20"))

    if st.button("🚀  Check News", type="primary"):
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
            blurb = ("The language of this article looks like genuine news reporting."
                     if label == "REAL" else
                     "The language of this article resembles patterns common in fake news.")

            st.write("")
            left, right = st.columns([3, 2])
            with left:
                st.markdown(
                    f"""<div class="card {cls}"><h3>Verdict</h3>
                    <div class="verdict">
                      <div class="gauge" style="--p:{conf:.1f}; --c:{colour}"><span>{conf:.0f}%<small>confidence</small></span></div>
                      <div><span class="pill {cls}">{icon} {label}</span><div class="sub">{blurb}</div></div>
                    </div></div>""",
                    unsafe_allow_html=True,
                )
            with right:
                st.markdown(f'<div class="card"><h3>Probabilities</h3>{probability_bars(p_fake, p_real)}</div>',
                            unsafe_allow_html=True)

            st.write("")
            with st.spinner("Generating LIME explanation (a few seconds) ..."):
                exp = explain(pipe, article, n_words=10)
            pairs = exp.as_list()

            e1, e2 = st.columns(2)
            with e1:
                st.markdown(f'<div class="card"><h3>Why this prediction? · Top words</h3>{influence_html(pairs)}</div>',
                            unsafe_allow_html=True)
            with e2:
                st.markdown(f'<div class="card"><h3>Your article, highlighted</h3>{highlighted_article(article, pairs)}</div>',
                            unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Tab 2: How it works (theory)
# ----------------------------------------------------------------------------
with tab_how:
    st.markdown('<div class="section-title">How does the detector work?</div>'
                '<div class="section-sub">A plain-language walkthrough of the machine-learning pipeline behind every verdict.</div>',
                unsafe_allow_html=True)

    st.markdown(
        """<div class="card"><h3>The pipeline at a glance</h3>
        <div class="flow">
          <div class="node"><b>📰 Article</b><span>raw text</span></div><div class="arr">→</div>
          <div class="node"><b>🧹 Cleaning</b><span>remove noise</span></div><div class="arr">→</div>
          <div class="node"><b>🔢 TF-IDF</b><span>words to numbers</span></div><div class="arr">→</div>
          <div class="node"><b>🤖 Classifier</b><span>Real / Fake</span></div><div class="arr">→</div>
          <div class="node"><b>💡 LIME</b><span>explain why</span></div>
        </div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)

    sample_raw = SAMPLES["📄 Reuters-style sample"][:190] + "..."
    sample_clean = clean_text(SAMPLES["📄 Reuters-style sample"])[:150] + "..."

    t1, t2 = st.columns(2)
    t1.markdown(
        f"""<div class="card"><div class="th-title"><span class="num">1</span>Text cleaning</div>
        <p>Computers cannot read raw sentences, so the text is first simplified. The same cleaning is applied to every
        training article and every article you paste, so the model always sees consistent input.</p>
        <ul><li>Convert everything to <b>lowercase</b></li><li>Remove <b>links</b> (http, www)</li>
        <li>Remove <b>punctuation and numbers</b></li><li>Remove <b>stop words</b> such as "the", "is", "and"</li></ul>
        <div class="ba"><div class="before"><small>Before</small>{html.escape(sample_raw)}</div>
        <div class="after"><small>After</small>{html.escape(sample_clean)}</div></div></div>""",
        unsafe_allow_html=True,
    )
    t2.markdown(
        """<div class="card"><div class="th-title"><span class="num">2</span>TF-IDF: turning words into numbers</div>
        <p>A model needs numbers, not words. <b>TF-IDF</b> gives every word a score for each article that reflects how
        important it is.</p>
        <ul><li><b>TF (term frequency):</b> how often the word appears in this article</li>
        <li><b>IDF (inverse document frequency):</b> how rare the word is across all articles</li></ul>
        <div class="formula">TF-IDF(t, d) = TF(t, d) × log( N / df(t) )</div>
        <p>Common words that appear everywhere get a low score, while distinctive words get a high one. Each article
        becomes a long list of scores (a vector), one per vocabulary word.</p></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)

    t3, t4 = st.columns(2)
    t3.markdown(
        """<div class="card"><div class="th-title"><span class="num">3</span>The classifiers</div>
        <p>Four different algorithms were trained on 80% of the articles and tested on the remaining 20%:</p>
        <ul>
        <li><b>Logistic Regression:</b> weighs each word and squashes the total into a probability</li>
        <li><b>Naive Bayes:</b> uses word probabilities per class and Bayes' theorem</li>
        <li><b>Random Forest:</b> many decision trees voting together</li>
        <li><b>Linear SVM:</b> finds the best straight boundary separating real from fake</li></ul>
        <p>The app uses a <b>Calibrated Linear SVM</b>. A plain SVM only gives a hard decision, so a calibration step
        (Platt scaling) converts its scores into probabilities. LIME needs those probabilities to work.</p></div>""",
        unsafe_allow_html=True,
    )
    t4.markdown(
        """<div class="card"><div class="th-title"><span class="num">4</span>LIME: explaining the decision</div>
        <p><b>LIME</b> (Local Interpretable Model-agnostic Explanations) opens the black box for one article at a time.</p>
        <ul><li>It creates many slightly changed copies of your article by <b>randomly removing words</b></li>
        <li>It asks the model to predict each copy</li>
        <li>It fits a simple, weighted linear model to see which words changed the prediction most</li></ul>
        <p>The resulting <b>word weights</b> are what you see on the Check News tab:
        <span class="tag">green = pushes towards Real</span><span class="tag">red = pushes towards Fake</span></p></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)

    st.markdown(
        """<div class="card"><h3>Reading the results</h3>
        <div class="glossary">
        <div><b>Accuracy</b>Share of all articles classified correctly.</div>
        <div><b>Precision</b>Of the articles predicted Real, how many truly were Real.</div>
        <div><b>Recall</b>Of the truly Real articles, how many the model found.</div>
        <div><b>F1-score</b>The balance of precision and recall in one number.</div>
        <div><b>Confidence</b>The probability the model assigns to its chosen label.</div>
        <div><b>Calibration</b>Making sure a "90%" confidence really means about 90% of the time.</div>
        </div></div>""",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="gap"></div>', unsafe_allow_html=True)

    st.markdown(
        """<div class="card"><h3>Important limitations</h3>
        <ul>
        <li><b>Dataset bias:</b> the model is trained on the ISOT dataset, where most real articles come from Reuters. It partly
        learns the <i>writing style</i> of that source, so very high scores are specific to this dataset.</li>
        <li><b>Style, not facts:</b> the model does not check whether claims are true. It judges how an article is written.</li>
        <li><b>Use as an assistant:</b> treat the verdict as a hint and always verify important news with trusted fact-checkers.</li>
        </ul></div>""",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# Tab 3: Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    st.markdown('<div class="section-title">How well do the models perform?</div>'
                '<div class="section-sub">Four classifiers trained on TF-IDF features and evaluated on a held-out 20% test set.</div>',
                unsafe_allow_html=True)
    if metrics is not None:
        l, r = st.columns([3, 2])
        l.markdown(f'<div class="card"><h3>Test-set metrics (★ best)</h3>{perf_table(metrics)}</div>', unsafe_allow_html=True)
        r.markdown(accuracy_bars(metrics), unsafe_allow_html=True)
    else:
        st.info("Run `python -m src.evaluate` to generate model metrics.")

st.markdown(
    '<div class="foot">Assistive tool only. Not a replacement for professional fact-checking.<br>'
    "Trained on the ISOT Fake and Real News dataset; accuracy may not generalise to other sources.</div>",
    unsafe_allow_html=True,
)
