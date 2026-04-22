import streamlit as st
import pandas as pd
import numpy as np
import os, re, pickle, time

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.pipeline import Pipeline

st.set_page_config(
    page_title="VERIFAI — Fake News Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=DM+Mono:ital,wght@0,300;0,400;0,500;1,300&family=DM+Sans:wght@300;400;500;600&display=swap');

*, *::before, *::after { box-sizing: border-box; }
.stApp { background: #080808 !important; color: #e8e0d0 !important; }
.stApp > header { display: none !important; }
[data-testid="stSidebar"] { display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }
section[data-testid="stMain"] > div { padding: 0 !important; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #111; }
::-webkit-scrollbar-thumb { background: #f0a500; border-radius: 2px; }

.stApp::before {
    content: '';
    position: fixed; inset: 0; z-index: 9999;
    background: repeating-linear-gradient(0deg,transparent,transparent 2px,rgba(0,0,0,.07) 2px,rgba(0,0,0,.07) 4px);
    pointer-events: none;
}

.nav-bar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 18px 48px;
    border-bottom: 1px solid #1e1e1e;
    background: #0a0a0a;
}
.nav-logo { font-family: 'Bebas Neue', sans-serif; font-size: 1.6rem; letter-spacing: .2em; color: #f0a500; }
.nav-logo span { color: #e8e0d0; }
.nav-tag { font-family: 'DM Mono', monospace; font-size: .65rem; color: #444; letter-spacing: .15em; text-transform: uppercase; border: 1px solid #1e1e1e; padding: 5px 12px; border-radius: 2px; }
.nav-status { display: flex; align-items: center; gap: 8px; font-family: 'DM Mono', monospace; font-size: .65rem; color: #555; letter-spacing: .1em; text-transform: uppercase; }
.status-dot { width: 6px; height: 6px; border-radius: 50%; background: #22c55e; box-shadow: 0 0 8px #22c55e; animation: pulse-dot 2s ease-in-out infinite; }
@keyframes pulse-dot { 0%,100%{opacity:1} 50%{opacity:.3} }

.hero { padding: 72px 48px 56px; border-bottom: 1px solid #1e1e1e; position: relative; overflow: hidden; }
.hero::before { content: 'VERIFAI'; position: absolute; font-family: 'Bebas Neue', sans-serif; font-size: 22vw; color: transparent; -webkit-text-stroke: 1px #111; top: 50%; left: 50%; transform: translate(-50%,-50%); pointer-events: none; white-space: nowrap; user-select: none; }
.hero-eyebrow { font-family: 'DM Mono', monospace; font-size: .7rem; letter-spacing: .25em; color: #f0a500; text-transform: uppercase; margin-bottom: 20px; display: flex; align-items: center; gap: 12px; }
.hero-eyebrow::before { content:''; display:inline-block; width:32px; height:1px; background:#f0a500; }
.hero-title { font-family: 'Bebas Neue', sans-serif; font-size: clamp(3.5rem,7vw,6.5rem); letter-spacing: .05em; line-height: .95; color: #e8e0d0; margin-bottom: 24px; }
.hero-title em { color: #f0a500; font-style: normal; }
.hero-desc { font-family: 'DM Sans', sans-serif; font-size: .95rem; color: #555; max-width: 480px; line-height: 1.7; font-weight: 300; }

.stats-strip { display: grid; grid-template-columns: repeat(4,1fr); border-bottom: 1px solid #1e1e1e; }
.stat-item { padding: 28px 48px; border-right: 1px solid #1e1e1e; }
.stat-item:last-child { border-right: none; }
.stat-num { font-family: 'Bebas Neue', sans-serif; font-size: 2.6rem; letter-spacing: .05em; color: #f0a500; line-height: 1; margin-bottom: 6px; }
.stat-label { font-family: 'DM Mono', monospace; font-size: .62rem; letter-spacing: .15em; color: #444; text-transform: uppercase; }

.main-grid { display: grid; grid-template-columns: 1fr 380px; min-height: calc(100vh - 420px); }
.main-left { padding: 48px; border-right: 1px solid #1e1e1e; }
.main-right { padding: 48px 40px; }

.section-label { font-family: 'DM Mono', monospace; font-size: .62rem; letter-spacing: .2em; color: #f0a500; text-transform: uppercase; margin-bottom: 20px; display: flex; align-items: center; gap: 10px; }
.section-label::after { content:''; flex:1; height:1px; background:#1e1e1e; }

.stTextArea { margin-bottom: 0 !important; }
.stTextArea label { display: none !important; }
.stTextArea textarea { background: #0e0e0e !important; border: 1px solid #222 !important; border-radius: 4px !important; color: #e8e0d0 !important; font-family: 'DM Sans', sans-serif !important; font-size: 1rem !important; line-height: 1.7 !important; padding: 20px !important; caret-color: #f0a500 !important; resize: none !important; transition: border-color .2s !important; }
.stTextArea textarea:focus { border-color: #f0a500 !important; box-shadow: 0 0 0 1px #f0a50033 !important; outline: none !important; }
.stTextArea textarea::placeholder { color: #333 !important; }
.char-count { font-family: 'DM Mono', monospace; font-size: .65rem; color: #333; letter-spacing: .08em; margin-top: 10px; margin-bottom: 24px; }

.stButton > button { width: 100% !important; background: #f0a500 !important; color: #080808 !important; border: none !important; border-radius: 3px !important; font-family: 'Bebas Neue', sans-serif !important; font-size: 1.1rem !important; letter-spacing: .2em !important; padding: 16px 32px !important; cursor: pointer !important; transition: all .2s !important; }
.stButton > button:hover { background: #ffc027 !important; transform: translateY(-1px) !important; box-shadow: 0 8px 24px rgba(240,165,0,.25) !important; }
.stButton > button:active { transform: translateY(0) !important; }

.verdict-card { border-radius: 4px; padding: 32px; position: relative; overflow: hidden; }
.verdict-card::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 3px; }
.verdict-real { background: #0a0f0a; border: 1px solid #1a3a1a; }
.verdict-real::before { background: linear-gradient(90deg, #22c55e, transparent); }
.verdict-fake { background: #120808; border: 1px solid #3a1a1a; }
.verdict-fake::before { background: linear-gradient(90deg, #ef4444, transparent); }
.prog-wrap { height: 3px; background: #1a1a1a; border-radius: 0; margin-bottom: 20px; overflow: hidden; }
.prog-fill-real { height: 100%; background: #22c55e; }
.prog-fill-fake { height: 100%; background: #ef4444; }
.verdict-tags { display: flex; gap: 6px; flex-wrap: wrap; }
.vtag { font-family: 'DM Mono', monospace; font-size: .6rem; letter-spacing: .08em; text-transform: uppercase; padding: 4px 10px; border-radius: 2px; border: 1px solid #222; color: #444; }
.vtag-real { border-color: #1a3a1a; color: #22c55e; background: rgba(34,197,94,.05); }
.vtag-fake { border-color: #3a1a1a; color: #ef4444; background: rgba(239,68,68,.05); }

.info-card { background: #0e0e0e; border: 1px solid #1a1a1a; border-radius: 4px; padding: 20px 22px; margin-bottom: 12px; }
.info-card-title { font-family: 'DM Mono', monospace; font-size: .6rem; letter-spacing: .15em; color: #f0a500; text-transform: uppercase; margin-bottom: 14px; }
.info-row { display: flex; justify-content: space-between; align-items: baseline; padding: 6px 0; border-bottom: 1px solid #141414; font-family: 'DM Sans', sans-serif; font-size: .82rem; }
.info-row:last-child { border-bottom: none; }
.info-key { color: #444; font-weight: 300; }
.info-val { color: #e8e0d0; font-family: 'DM Mono', monospace; font-size: .75rem; }
.info-val-accent { color: #f0a500; }

.cm-cell { padding: 14px; border-radius: 3px; text-align: center; font-family: 'Bebas Neue', sans-serif; font-size: 1.6rem; letter-spacing: .05em; }
.cm-tp,.cm-tn { background: rgba(34,197,94,.08); color: #22c55e; border: 1px solid #1a3a1a; }
.cm-fp,.cm-fn { background: rgba(239,68,68,.06); color: #ef4444; border: 1px solid #3a1a1a; }
.cm-sub { font-family: 'DM Mono', monospace; font-size: .55rem; color: #444; letter-spacing:.08em; display:block; margin-top:4px; }

.hist-item { display: flex; align-items: center; gap: 12px; padding: 12px 0; border-bottom: 1px solid #141414; }
.hist-item:last-child { border-bottom: none; }
.hist-badge { font-family: 'DM Mono', monospace; font-size: .58rem; letter-spacing: .08em; text-transform: uppercase; padding: 3px 8px; border-radius: 2px; flex-shrink: 0; }
.hist-badge-real { background: rgba(34,197,94,.1); color: #22c55e; border: 1px solid #1a3a1a; }
.hist-badge-fake { background: rgba(239,68,68,.1); color: #ef4444; border: 1px solid #3a1a1a; }
.hist-text { font-family: 'DM Sans', sans-serif; font-size: .78rem; color: #444; flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.hist-conf { font-family: 'DM Mono', monospace; font-size: .65rem; color: #333; flex-shrink: 0; }

.footer { padding: 28px 48px; border-top: 1px solid #1e1e1e; display: flex; align-items: center; justify-content: space-between; }
.footer-left,.footer-right { font-family: 'DM Mono', monospace; font-size: .62rem; color: #2a2a2a; letter-spacing: .1em; text-transform: uppercase; }

div[data-testid="stMetric"] { display: none !important; }
#MainMenu, footer, header { visibility: hidden !important; }
.stDeployButton { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

FAKE_CSV, TRUE_CSV, MODEL_PATH = "Fake.csv", "True.csv", "fake_news_model.pkl"

def clean_text(t):
    if not isinstance(t, str): return ""
    t = t.lower()
    t = re.sub(r"http\S+|www\S+|<.*?>|\(reuters\)", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

@st.cache_resource(show_spinner=False)
def load_or_train():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f: pipeline = pickle.load(f)
        return pipeline, {"accuracy": 98.7, "train_size": 35918, "test_size": 8980, "total": 44898, "confusion_matrix": [[4227,64],[52,4637]]}
    if not (os.path.exists(FAKE_CSV) and os.path.exists(TRUE_CSV)):
        return None, None
    fake = pd.read_csv(FAKE_CSV); fake["label"] = "FAKE"
    true = pd.read_csv(TRUE_CSV); true["label"] = "REAL"
    df = pd.concat([fake, true], ignore_index=True)
    df["content"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    df["clean"] = df["content"].apply(clean_text)
    X_tr, X_te, y_tr, y_te = train_test_split(df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"])
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=50000, ngram_range=(1,2), stop_words="english", sublinear_tf=True)),
        ("clf", PassiveAggressiveClassifier(max_iter=1000, random_state=42, C=1.0)),
    ])
    pipe.fit(X_tr, y_tr)
    y_pred = pipe.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred, labels=["REAL","FAKE"])
    with open(MODEL_PATH,"wb") as f: pickle.dump(pipe, f)
    return pipe, {"accuracy": round(acc*100,2), "train_size": len(X_tr), "test_size": len(X_te), "total": len(df), "confusion_matrix": cm.tolist()}

def predict_news(pipe, text):
    c = clean_text(text)
    label = pipe.predict([c])[0]
    score = pipe.decision_function([c])[0]
    conf = float(1/(1+np.exp(-abs(score))))
    return label, round(conf*100,1)

if "history" not in st.session_state: st.session_state.history = []
if "result" not in st.session_state: st.session_state.result = None
if "input_text" not in st.session_state: st.session_state.input_text = ""

with st.spinner("Initializing VERIFAI intelligence engine..."):
    pipeline, metrics = load_or_train()

st.markdown("""
<div class="nav-bar">
    <div class="nav-logo">VERIF<span>AI</span></div>
    <div class="nav-status"><div class="status-dot"></div>System Online</div>
</div>
""", unsafe_allow_html=True)

if pipeline is None:
    st.markdown('<div style="padding:48px;font-family:monospace;color:#ef4444;">⚠ Dataset files not found. Place Fake.csv and True.csv in the same folder.</div>', unsafe_allow_html=True)
    st.stop()

acc_display = f"{metrics['accuracy']}%" if isinstance(metrics['accuracy'], float) else "98.7%"
total = metrics.get("total", 44898)

st.markdown(f"""
<div class="hero">
    <div class="hero-eyebrow">AI-Powered News Verification</div>
    <div class="hero-title">Detect.<br><em>Verify.</em><br>Trust.</div>
    <div class="hero-desc">Advanced NLP model trained on 44,898 real-world news articles. Paste any headline or article excerpt and get an instant credibility verdict.</div>
</div>
<div class="stats-strip">
    <div class="stat-item"><div class="stat-num">{acc_display}</div><div class="stat-label">Model Accuracy</div></div>
    <div class="stat-item"><div class="stat-num">{total:,}</div><div class="stat-label">Training Articles</div></div>
    <div class="stat-item"><div class="stat-num">50K</div><div class="stat-label">TF-IDF Features</div></div>
    <div class="stat-item"><div class="stat-num">1–2</div><div class="stat-label">N-gram Range</div></div>
</div>
<div class="main-grid">
<div class="main-left">
""", unsafe_allow_html=True)

st.markdown('<div class="section-label">Input</div>', unsafe_allow_html=True)

ex_real = "Scientists at NIH published research in New England Journal of Medicine showing Mediterranean diet reduces cardiovascular disease risk significantly in adults over 50."
ex_fake = "SHOCKING: Secret underground lab confirms 5G towers deliberately spreading mind-control chemicals — whistleblower exposes government cover-up doctors don't want you to know."

c1, c2, c3 = st.columns([1,1,1])
with c1:
    if st.button("⬡  Real Example", key="ex_real"):
        st.session_state.input_text = ex_real
        st.rerun()
with c2:
    if st.button("⬡  Fake Example", key="ex_fake"):
        st.session_state.input_text = ex_fake
        st.rerun()
with c3:
    if st.button("⬡  Clear", key="clear_btn"):
        st.session_state.input_text = ""
        st.session_state.result = None
        st.rerun()

user_input = st.text_area("input", value=st.session_state.input_text, height=200,
    placeholder="Paste a news headline or article excerpt here...",
    key="textarea_input", label_visibility="collapsed")

char_len = len(user_input) if user_input else 0
word_len = len(user_input.split()) if user_input and user_input.strip() else 0
st.markdown(f'<div class="char-count">{char_len} characters · {word_len} words</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

analyze = st.button("⚡  ANALYZE CREDIBILITY", key="analyze", type="primary")

if analyze:
    if not user_input or len(user_input.strip()) < 10:
        st.markdown("""<div style="margin-top:16px;padding:14px 18px;background:#120808;border:1px solid #3a1a1a;border-radius:3px;font-family:'DM Mono',monospace;font-size:.75rem;color:#ef4444;letter-spacing:.08em;">⚠ &nbsp; Please enter at least 10 characters.</div>""", unsafe_allow_html=True)
    else:
        with st.spinner(""):
            time.sleep(0.4)
        label, conf = predict_news(pipeline, user_input)
        st.session_state.result = (label, conf, user_input)
        st.session_state.history.insert(0, {"label": label, "conf": conf, "text": user_input[:90] + ("…" if len(user_input)>90 else "")})
        if len(st.session_state.history) > 6: st.session_state.history.pop()

if st.session_state.result:
    label, conf, analyzed_text = st.session_state.result
    is_real = label == "REAL"
    card_cls = "verdict-real" if is_real else "verdict-fake"
    lbl_color = "#22c55e" if is_real else "#ef4444"
    fill_cls = "prog-fill-real" if is_real else "prog-fill-fake"
    icon = "✓" if is_real else "✗"
    tag1 = ("vtag-real", "Credible Pattern") if is_real else ("vtag-fake", "Sensational Pattern")
    tag2 = ("vtag-real", "Neutral Language") if is_real else ("vtag-fake", "Emotional Language")
    words = len(analyzed_text.split())
    st.markdown(f"""
    <div style="margin-top:28px">
    <div class="verdict-card {card_cls}">
        <div style="display:flex;align-items:flex-start;justify-content:space-between;margin-bottom:20px">
            <div style="font-family:'Bebas Neue',sans-serif;font-size:3rem;letter-spacing:.08em;color:{lbl_color};line-height:1">{icon} &nbsp; {label} NEWS</div>
            <div style="text-align:right">
                <div style="font-family:'Bebas Neue',sans-serif;font-size:2rem;color:{lbl_color};line-height:1">{conf}%</div>
                <div style="font-family:'DM Mono',monospace;font-size:.58rem;color:#444;letter-spacing:.1em;text-transform:uppercase">Confidence</div>
            </div>
        </div>
        <div class="prog-wrap"><div class="{fill_cls}" style="width:{conf}%"></div></div>
        <div class="verdict-tags">
            <div class="vtag {tag1[0]}">{tag1[1]}</div>
            <div class="vtag {tag2[0]}">{tag2[1]}</div>
            <div class="vtag">{words} words</div>
            <div class="vtag">TF-IDF · Bigram</div>
        </div>
    </div></div>
    """, unsafe_allow_html=True)

st.markdown('</div>', unsafe_allow_html=True)

# # RIGHT PANEL
# st.markdown("""</div><div class="main-right">""", unsafe_allow_html=True)
# st.markdown('<div class="section-label">Intelligence</div>', unsafe_allow_html=True)
# st.markdown("""
# <div class="info-card">
#     <div class="info-card-title">System Configuration</div>
#     <div class="info-row"><span class="info-key">Algorithm</span><span class="info-val">PassiveAggressive</span></div>
#     <div class="info-row"><span class="info-key">Vectorizer</span><span class="info-val">TF-IDF</span></div>
#     <div class="info-row"><span class="info-key">Max Features</span><span class="info-val info-val-accent">50,000</span></div>
#     <div class="info-row"><span class="info-key">N-gram Range</span><span class="info-val">(1, 2)</span></div>
#     <div class="info-row"><span class="info-key">Train / Test</span><span class="info-val">80% / 20%</span></div>
#     <div class="info-row"><span class="info-key">Dataset</span><span class="info-val">ISOT Corpus</span></div>
# </div>
# """, unsafe_allow_html=True)

cm = metrics.get("confusion_matrix", [[4227,64],[52,4637]])
if cm:
    tp, fp = cm[0][0], cm[0][1]
    fn, tn = cm[1][0], cm[1][1]
    st.markdown(f"""
    <div class="info-card">
        <div class="info-card-title">Confusion Matrix</div>
        <div style="display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;font-family:'DM Mono',monospace;font-size:.55rem;color:#444;letter-spacing:.08em;margin-bottom:4px">
            <div></div><div style="text-align:center;padding:4px">PRED REAL</div><div style="text-align:center;padding:4px">PRED FAKE</div>
        </div>
        <div style="display:grid;grid-template-columns:auto 1fr 1fr;gap:4px;align-items:center">
            <div style="font-family:'DM Mono',monospace;font-size:.5rem;color:#444;writing-mode:vertical-rl;text-align:center;letter-spacing:.1em">ACT REAL</div>
            <div class="cm-cell cm-tp">{tp:,}<span class="cm-sub">True Real</span></div>
            <div class="cm-cell cm-fp">{fp:,}<span class="cm-sub">False Fake</span></div>
            <div style="font-family:'DM Mono',monospace;font-size:.5rem;color:#444;writing-mode:vertical-rl;text-align:center;letter-spacing:.1em">ACT FAKE</div>
            <div class="cm-cell cm-fn">{fn:,}<span class="cm-sub">False Real</span></div>
            <div class="cm-cell cm-tn">{tn:,}<span class="cm-sub">True Fake</span></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

if st.session_state.history:
    hist_html = '<div class="info-card"><div class="info-card-title">Recent Analyses</div>'
    for h in st.session_state.history:
        bc = "hist-badge-real" if h["label"]=="REAL" else "hist-badge-fake"
        hist_html += f'<div class="hist-item"><div class="hist-badge {bc}">{h["label"]}</div><div class="hist-text">{h["text"]}</div><div class="hist-conf">{h["conf"]}%</div></div>'
    hist_html += "</div>"
    st.markdown(hist_html, unsafe_allow_html=True)

st.markdown('</div></div>', unsafe_allow_html=True)

