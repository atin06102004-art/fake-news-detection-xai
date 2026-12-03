"""Streamlit app: Fake News Detection Using Explainable AI.  Run: streamlit run app.py"""
import datetime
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
# Styling: an editorial, newspaper-inspired light theme
# ----------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,500;0,600;0,700;0,800;1,500&family=Inter:wght@400;500;600;700&display=swap');
@property --p { syntax: '<number>'; inherits: false; initial-value: 0; }

:root { color-scheme: light;
  --paper:#f6f3ec; --card:#fffdf8; --ink:#16181d; --muted:#6a6558; --rule:#d8d1c2; --soft:#ece7da;
  --navy:#17243d; --gold:#a8791f;
  --good:#2e6b4f; --goodbg:#dcebe0; --bad:#9b2c2c; --badbg:#f3dad6; }

html, body, [class*="css"], .stApp, button, textarea { font-family:'Inter', sans-serif !important; }
.stApp { background: var(--paper); color: var(--ink); }
.stApp p, .stApp label, .stApp li, .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stWidgetLabel"] { color: var(--ink); }
.stApp [data-testid="stCaptionContainer"] { color: var(--muted) !important; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility:hidden; height:0; }
.block-container { padding-top: 1.4rem; max-width: 1080px; }

@keyframes fadeUp { from { opacity:0; transform:translateY(10px); } to { opacity:1; transform:none; } }
@keyframes grow   { from { width:0; } }
@keyframes sweep  { from { --p:0; } }

.serif { font-family:'Playfair Display', Georgia, serif !important; }

/* ---------- Masthead ---------- */
.dateline { display:flex; justify-content:space-between; font-size:.72rem; font-weight:600; letter-spacing:.16em; text-transform:uppercase;
            color:var(--muted); padding-bottom:.55rem; border-bottom:1px solid var(--ink); }
.masthead { text-align:center; padding:1.5rem 0 1.1rem; animation: fadeUp .6s ease both; }
.masthead h1 { font-family:'Playfair Display', Georgia, serif !important; font-size:3.4rem; font-weight:800; letter-spacing:-.02em; line-height:1.05;
               margin:0; color:var(--ink) !important; }
.masthead h1 em { font-style:italic; font-weight:500; color:var(--gold) !important; }
.masthead p { max-width:640px; margin:.9rem auto 0; color:var(--muted) !important; font-size:1.02rem; line-height:1.7; }
.double-rule { border-top:3px double var(--ink); margin: 0 0 0; }
.statbar { display:grid; grid-template-columns:repeat(4,1fr); border-bottom:1px solid var(--rule); margin-bottom:1.6rem; }
.stat { text-align:center; padding:1rem .5rem; border-right:1px solid var(--rule); }
.stat:last-child { border-right:none; }
.stat .n { font-family:'Playfair Display', serif; font-size:1.7rem; font-weight:700; color:var(--navy) !important; line-height:1.1; }
.stat .t { font-size:.7rem; letter-spacing:.14em; text-transform:uppercase; color:var(--muted) !important; margin-top:.3rem; font-weight:600; }

/* ---------- Cards ---------- */
.card { background:var(--card); border:1px solid var(--rule); border-radius:6px; padding:1.5rem 1.7rem; height:100%;
        box-shadow: 0 1px 0 rgba(0,0,0,.02), 0 10px 28px rgba(60,48,20,.06); animation: fadeUp .5s ease both; }
.card.real { border-top:4px solid var(--good); }
.card.fake { border-top:4px solid var(--bad); }
.card h3 { margin:0 0 1.1rem; font-family:'Inter',sans-serif !important; font-size:.7rem; font-weight:700; letter-spacing:.18em;
           text-transform:uppercase; color:var(--muted) !important; padding-bottom:.7rem; border-bottom:1px solid var(--soft); }
.section-title { font-family:'Playfair Display', serif; font-size:1.7rem; font-weight:700; color:var(--ink) !important; margin:.1rem 0 .15rem; }
.section-sub { color:var(--muted) !important; font-size:.95rem; margin-bottom:1rem; }

/* ---------- Verdict ---------- */
.verdict { display:flex; align-items:center; gap:1.8rem; }
.gauge { --p:50; --c:#2e6b4f; width:132px; height:132px; border-radius:50%; flex:none; position:relative; display:grid; place-items:center;
         background: conic-gradient(var(--c) calc(var(--p) * 1%), var(--soft) 0); animation: sweep 1.1s ease-out both; }
.gauge::before { content:""; position:absolute; inset:9px; border-radius:50%; background:var(--card); }
.gauge span { position:relative; text-align:center; font-family:'Playfair Display', serif; font-size:1.9rem; font-weight:700; color:var(--ink); line-height:1; }
.gauge small { display:block; font-family:'Inter',sans-serif; font-size:.58rem; font-weight:700; letter-spacing:.16em; color:var(--muted); margin-top:.35rem; text-transform:uppercase; }
.stamp { display:inline-block; font-family:'Playfair Display', serif; font-weight:800; font-size:2rem; letter-spacing:.14em; padding:.2rem 1.1rem;
         border:3px double; border-radius:4px; transform:rotate(-2deg); }
.stamp.real { color:var(--good); border-color:var(--good); background:var(--goodbg); }
.stamp.fake { color:var(--bad);  border-color:var(--bad);  background:var(--badbg); }
.sub { color:var(--muted); font-size:.95rem; margin-top:.9rem; line-height:1.6; font-family:'Playfair Display', serif; font-style:italic; }

/* ---------- Bars ---------- */
.pbar { margin-bottom:1.05rem; }
.pbar .lbl { display:flex; justify-content:space-between; font-size:.88rem; font-weight:600; color:var(--ink); margin-bottom:.4rem; }
.track { height:7px; background:var(--soft); border-radius:999px; overflow:hidden; }
.fill { height:100%; border-radius:999px; animation: grow 1s ease-out both; }
.fill.real { background:var(--good); } .fill.fake { background:var(--bad); } .fill.brand { background:var(--navy); }

/* ---------- Explanation ---------- */
.chips { display:flex; flex-wrap:wrap; gap:.45rem; margin-bottom:1.1rem; }
.chip { padding:.28rem .75rem; border-radius:3px; font-size:.84rem; font-weight:600; }
.chip.real { background:var(--goodbg); color:var(--good); } .chip.fake { background:var(--badbg); color:var(--bad); }
.irow { display:grid; grid-template-columns:110px 1fr 60px; gap:.8rem; align-items:center; margin:.55rem 0; font-size:.88rem; }
.irow .w { font-weight:600; color:var(--ink); } .irow .v { color:var(--muted); text-align:right; font-variant-numeric:tabular-nums; }
.itrack { height:6px; background:var(--soft); border-radius:999px; overflow:hidden; }
.ifill { height:100%; border-radius:999px; animation: grow .9s ease-out both; }
.ifill.real { background:var(--good); } .ifill.fake { background:var(--bad); }
.legend { font-size:.78rem; color:var(--muted); margin-bottom:.9rem; letter-spacing:.02em; }
.dot { display:inline-block; width:9px; height:9px; border-radius:2px; margin:0 .35rem 0 .9rem; } .dot:first-child { margin-left:0; }
.excerpt { line-height:1.95; font-family:'Playfair Display', Georgia, serif; font-size:1.03rem; color:#2a2d33; max-height:300px; overflow:auto; padding-right:.5rem; }
.excerpt mark { padding:.05rem .25rem; border-radius:2px; font-weight:600; }
.excerpt mark.real { background:var(--goodbg); color:var(--good); } .excerpt mark.fake { background:var(--badbg); color:var(--bad); }

/* ---------- Table ---------- */
table.perf { width:100%; border-collapse:collapse; font-size:.9rem; }
table.perf th { text-align:left; color:var(--muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.14em; padding:.6rem .8rem; border-bottom:2px solid var(--ink); }
table.perf td { padding:.8rem; border-bottom:1px solid var(--soft); color:var(--ink); font-variant-numeric:tabular-nums; }
table.perf tr.best td { background:#f3ecd9; font-weight:700; }
.star { color:var(--gold); margin-left:.4rem; }

/* ---------- Widgets ---------- */
.stTextArea textarea { background:var(--card) !important; color:var(--ink) !important; border:1px solid #bdb5a2 !important; border-radius:6px !important;
                       font-size:1.02rem; line-height:1.7; padding:1.1rem 1.2rem !important; font-family:'Playfair Display', Georgia, serif !important; }
.stTextArea textarea::placeholder { color:#a39d8d !important; font-style:italic; }
.stTextArea textarea:focus { border-color:var(--navy) !important; box-shadow:0 0 0 3px rgba(23,36,61,.12) !important; }
.stButton > button { border-radius:4px; font-weight:600; font-size:.88rem; padding:.62rem 1.3rem; transition:all .18s ease; background:var(--card); color:var(--ink); border:1px solid #bdb5a2; }
.stButton > button:hover { border-color:var(--navy); color:var(--navy); transform:translateY(-1px); }
.stButton > button[kind="primary"] { background:var(--navy); color:#fff; border:1px solid var(--navy); letter-spacing:.06em; text-transform:uppercase; font-size:.82rem; padding:.7rem 1.8rem; }
.stButton > button[kind="primary"]:hover { background:#0f1a2e; color:#fff; box-shadow:0 10px 22px rgba(23,36,61,.28); }
.stButton > button[kind="primary"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-list"] { gap:1.6rem; border-bottom:1px solid var(--ink); }
.stTabs [data-baseweb="tab"] { padding:.7rem .2rem; font-weight:600; font-size:.78rem; letter-spacing:.16em; text-transform:uppercase; color:var(--muted); background:transparent; }
.stTabs [aria-selected="true"] { color:var(--navy) !important; }
.stTabs [data-baseweb="tab-highlight"] { background:var(--gold) !important; height:3px; }
[data-testid="stImage"] img { border-radius:4px; border:1px solid var(--rule); }
.steps { display:flex; gap:1.6rem; flex-wrap:wrap; margin:.2rem 0 1.1rem; }
.step { display:flex; align-items:center; gap:.6rem; font-size:.85rem; font-weight:500; color:var(--muted); }
.step i { font-style:normal; font-family:'Playfair Display', serif; width:26px; height:26px; border-radius:50%; display:grid; place-items:center; font-size:.85rem; font-weight:700; color:var(--navy); border:1px solid var(--navy); }
.foot { text-align:center; color:var(--muted); font-size:.78rem; margin-top:2.6rem; padding-top:1rem; border-top:3px double var(--ink); line-height:1.7; letter-spacing:.02em; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
SAMPLES = {
    "Reuters-style sample": (
        "WASHINGTON (Reuters) - The U.S. Senate on Tuesday passed a bipartisan bill to fund the "
        "federal government through the end of the fiscal year, averting a possible shutdown, "
        "officials said. The measure passed 68-31 and now goes to the House of Representatives, "
        "where lawmakers are expected to vote later this week, a spokesman for the majority "
        "leader told reporters."
    ),
    "Sensational sample": (
        "BREAKING!!! You will NOT believe what the mainstream media is hiding from you! Insiders "
        "reveal a shocking secret plot by elites to control everything, and patriots everywhere "
        "are furious. Share this before it gets deleted! Sources say the whole thing is a total "
        "disaster and nobody in the establishment wants you to know the truth."
    ),
}


@st.cache_resource
def load_pipeline():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return pd.read_csv(METRICS_PATH) if os.path.exists(METRICS_PATH) else None


def probability_bars(p_fake, p_real):
    return f"""
    <div class="pbar"><div class="lbl"><span>Real</span><span>{p_real*100:.1f}%</span></div>
      <div class="track"><div class="fill real" style="width:{p_real*100:.1f}%"></div></div></div>
    <div class="pbar"><div class="lbl"><span>Fake</span><span>{p_fake*100:.1f}%</span></div>
      <div class="track"><div class="fill fake" style="width:{p_fake*100:.1f}%"></div></div></div>
    """


LEGEND = ('<div class="legend"><span class="dot" style="background:#2e6b4f"></span>pushes towards REAL'
          '<span class="dot" style="background:#9b2c2c"></span>pushes towards FAKE</div>')


def influence_html(pairs):
    """pairs: [(word, weight)]; positive pushes towards Real, negative towards Fake."""
    top = max(abs(v) for _, v in pairs) or 1.0
    chips = "".join(f'<span class="chip {"real" if v > 0 else "fake"}">{html.escape(w)}</span>' for w, v in pairs)
    rows = "".join(
        f'<div class="irow"><span class="w">{html.escape(w)}</span>'
        f'<div class="itrack"><div class="ifill {"real" if v > 0 else "fake"}" style="width:{abs(v)/top*100:.0f}%"></div></div>'
        f'<span class="v">{v:+.3f}</span></div>'
        for w, v in sorted(pairs, key=lambda x: -abs(x[1]))
    )
    return f'{LEGEND}<div class="chips">{chips}</div>{rows}'


def highlighted_article(article, pairs):
    """Original article with the LIME words highlighted in place."""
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
        for _, r in df.sort_values("Accuracy", ascending=False).iterrows()
    )
    return f'<div class="card"><h3>Accuracy by model</h3>{rows}</div>'


# ----------------------------------------------------------------------------
# Masthead
# ----------------------------------------------------------------------------
metrics = load_metrics()
best_acc = f"{metrics['Accuracy'].max()*100:.1f}%" if metrics is not None else "99%+"
n_models = len(metrics) if metrics is not None else 4
today = datetime.date.today().strftime("%A, %d %B %Y")

st.markdown(
    f"""
    <div class="dateline"><span>Explainable AI Edition</span><span>{today}</span><span>Powered by LIME</span></div>
    <div class="masthead">
      <h1>Fake News <em>Detection</em></h1>
      <p>Paste an article and receive an instant verdict, along with the exact words that
         shaped it. Every decision comes with its reasoning, never a black box.</p>
    </div>
    <div class="double-rule"></div>
    <div class="statbar">
      <div class="stat"><div class="n">{best_acc}</div><div class="t">Best accuracy</div></div>
      <div class="stat"><div class="n">{n_models}</div><div class="t">Models compared</div></div>
      <div class="stat"><div class="n">44,898</div><div class="t">Articles trained on</div></div>
      <div class="stat"><div class="n">LIME</div><div class="t">Explanations</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not os.path.exists(MODEL_PATH):
    st.error("Trained model not found. Train it first with:  `python -m src.train_models`")
    st.stop()

tab_check, tab_perf, tab_about = st.tabs(["Check News", "Model Performance", "About"])

# ----------------------------------------------------------------------------
# Tab 1: Check news
# ----------------------------------------------------------------------------
with tab_check:
    if "article" not in st.session_state:
        st.session_state["article"] = ""

    st.markdown('<div class="section-title">Submit an article for review</div>'
                '<div class="section-sub">Paste a headline and body, or load one of the samples.</div>'
                '<div class="steps"><div class="step"><i>1</i>Paste article</div>'
                '<div class="step"><i>2</i>Receive verdict</div><div class="step"><i>3</i>Read the reasoning</div></div>',
                unsafe_allow_html=True)

    c1, c2, c3, _ = st.columns([1.3, 1.3, 0.8, 2])
    for col, (name, text) in zip((c1, c2), SAMPLES.items()):
        if col.button(name):
            st.session_state["article"] = text
    if c3.button("Clear"):
        st.session_state["article"] = ""

    article = st.text_area(
        "Article", key="article", height=230, label_visibility="collapsed",
        placeholder="Paste a full news article here (at least 20 words for a reliable result)...",
    )
    words = len(article.split())
    st.caption(f"{words} words" + ("" if words >= 20 else "  ·  need at least 20"))

    if st.button("Check News", type="primary"):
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
            colour = "#2e6b4f" if label == "REAL" else "#9b2c2c"
            blurb = ("The language of this article reads like genuine news reporting."
                     if label == "REAL" else
                     "The language of this article resembles patterns common in fake news.")

            st.write("")
            left, right = st.columns([3, 2])
            with left:
                st.markdown(
                    f"""<div class="card {cls}"><h3>Verdict</h3>
                    <div class="verdict">
                      <div class="gauge" style="--p:{conf:.1f}; --c:{colour}"><span>{conf:.0f}%<small>confidence</small></span></div>
                      <div><span class="stamp {cls}">{label}</span>
                      <div class="sub">{blurb}</div></div>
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
                st.markdown(f'<div class="card"><h3>Why this verdict · Top words</h3>{influence_html(pairs)}</div>',
                            unsafe_allow_html=True)
            with e2:
                st.markdown(f'<div class="card"><h3>Your article, annotated</h3>{highlighted_article(article, pairs)}</div>',
                            unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Tab 2: Model performance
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

    imgs = [("reports/confusion_matrices.png", "Confusion matrices"),
            ("reports/roc_curves.png", "ROC curves"),
            ("reports/pr_curves.png", "Precision-Recall curves")]
    shown = [(p, c) for p, c in imgs if os.path.exists(p)]
    if shown:
        st.write("")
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
        <div class="steps" style="flex-direction:column;gap:1rem">
        <div class="step"><i>1</i>Text is cleaned: links, punctuation, numbers and stop words removed</div>
        <div class="step"><i>2</i>TF-IDF turns the words into numeric features</div>
        <div class="step"><i>3</i>A calibrated Linear SVM outputs Real / Fake probabilities</div>
        <div class="step"><i>4</i>LIME perturbs the text to find the words that mattered most</div>
        </div></div>""",
        unsafe_allow_html=True,
    )
    b.markdown(
        """<div class="card"><h3>Good to know</h3>
        <ul style="color:#4a4639;line-height:2;padding-left:1.1rem;margin:0">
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
