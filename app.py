import streamlit as st
import numpy as np
import pickle
import re
import os

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Political Bias Analyzer",
    page_icon="⚖️",
    layout="centered"
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Mono', monospace !important;
    background-color: #0d0d10 !important;
    color: #e8e8f0 !important;
}
.stApp { background-color: #0d0d10; }

.verdict-box {
    border-radius: 12px;
    padding: 24px 28px;
    margin: 20px 0;
    border: 1px solid #2a2a38;
}
.verdict-left  { background: rgba(42,99,212,0.10); border-color: rgba(42,99,212,0.4); }
.verdict-right { background: rgba(199,49,49,0.10);  border-color: rgba(199,49,49,0.4); }
.verdict-center{ background: rgba(136,136,136,0.08);border-color: rgba(136,136,136,0.3);}

.verdict-title-left  { color: #2a63d4; font-size: 2rem; font-weight: 800; }
.verdict-title-right { color: #c73131; font-size: 2rem; font-weight: 800; }
.verdict-title-center{ color: #aaaaaa; font-size: 2rem; font-weight: 800; }

.logit-label {
    font-size: 12px; color: #6a6a82; margin-top: 6px;
}
.arch-pill {
    display: inline-block;
    background: #14141a;
    border: 1px solid #2a2a38;
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 11px;
    color: #6a6a82;
    margin: 3px;
}
.arch-pill span { color: #f5c842; }
.section-label {
    font-size: 11px;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #6a6a82;
    margin-bottom: 8px;
}
</style>
""", unsafe_allow_html=True)

# ── Load model weights ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    base = os.path.join(os.path.dirname(__file__), "model_files")

    with open(os.path.join(base, "vocab_and_preprocessing.pkl"), "rb") as f:
        vocab = pickle.load(f)

    def load_f32(name):
        with open(os.path.join(base, name), "rb") as f:
            return np.frombuffer(f.read(), dtype="<f4").astype(np.float32)

    return {
        "stoi":   vocab["stoi"],
        "PAD_IDX": vocab["PAD_IDX"],
        "UNK_IDX": vocab["UNK_IDX"],
        "MAXLEN":  vocab["MAXLEN"],
        "emb":    load_f32("emb.bin").reshape(10000, 128),
        "wih":    load_f32("wih.bin").reshape(256, 128),
        "whh":    load_f32("whh.bin").reshape(256, 64),
        "bih":    load_f32("bih.bin"),
        "bhh":    load_f32("bhh.bin"),
        "wih_r":  load_f32("wih_r.bin").reshape(256, 128),
        "whh_r":  load_f32("whh_r.bin").reshape(256, 64),
        "bih_r":  load_f32("bih_r.bin"),
        "bhh_r":  load_f32("bhh_r.bin"),
        "fcw":    load_f32("fcw.bin"),
        "fcb":    float(load_f32("fcb.bin")[0]),
    }

# ── Tokenizer (exact replica of your notebook) ────────────────────────────────
HTML_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
TOKEN_RE   = re.compile(r"[a-z0-9']+")

def tokenize(s):
    s = str(s)
    s = HTML_BREAK.sub(" ", s).lower()
    tokens = TOKEN_RE.findall(s)
    result, negate = [], False
    for t in tokens:
        if t == "not":
            negate = True
            result.append(t)
        elif negate:
            result.append("not_" + t)
            negate = False
        else:
            result.append(t)
    return result

def encode(tokens, stoi, UNK_IDX, MAXLEN, PAD_IDX):
    ids = [stoi.get(t, UNK_IDX) for t in tokens]
    if len(ids) >= MAXLEN:
        return ids[:MAXLEN]
    return ids + [PAD_IDX] * (MAXLEN - len(ids))

# ── LSTM step ─────────────────────────────────────────────────────────────────
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def lstm_step(x, h, c, wih, whh, bih, bhh):
    gates = wih @ x + whh @ h + bih + bhh
    H = len(h)
    i_g = sigmoid(gates[0:H])
    f_g = sigmoid(gates[H:2*H])
    g_g = np.tanh(gates[2*H:3*H])
    o_g = sigmoid(gates[3*H:4*H])
    c_new = f_g * c + i_g * g_g
    h_new = o_g * np.tanh(c_new)
    return h_new, c_new

# ── Full BiLSTM inference ─────────────────────────────────────────────────────
def predict(text, model):
    tokens = tokenize(text)
    ids    = encode(tokens, model["stoi"], model["UNK_IDX"], model["MAXLEN"], model["PAD_IDX"])
    embs   = model["emb"][ids]  # (MAXLEN, 128)

    HIDDEN = 64
    h, c = np.zeros(HIDDEN), np.zeros(HIDDEN)
    for t in range(model["MAXLEN"]):
        h, c = lstm_step(embs[t], h, c, model["wih"], model["whh"], model["bih"], model["bhh"])
    last_fwd = h.copy()

    h, c = np.zeros(HIDDEN), np.zeros(HIDDEN)
    for t in range(model["MAXLEN"] - 1, -1, -1):
        h, c = lstm_step(embs[t], h, c, model["wih_r"], model["whh_r"], model["bih_r"], model["bhh_r"])
    last_bwd = h.copy()

    last = np.concatenate([last_fwd, last_bwd])
    logit = float(np.dot(model["fcw"], last) + model["fcb"])
    prob_left  = float(sigmoid(logit))
    prob_right = 1.0 - prob_left
    return logit, prob_left, prob_right

def get_verdict(prob_left, prob_right):
    diff = prob_right - prob_left
    if diff >  0.45: return "Strong Right", "🔴", "right"
    if diff >  0.25: return "Lean Right",   "🟠", "right"
    if diff >  0.08: return "Center-Right", "🟡", "center"
    if diff < -0.45: return "Strong Left",  "🔵", "left"
    if diff < -0.25: return "Lean Left",    "🟣", "left"
    if diff < -0.08: return "Center-Left",  "🟡", "center"
    return "Center", "⚖️", "center"

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown("## ⚖️ Political Bias Analyzer")
st.markdown(
    '<p style="color:#6a6a82;font-size:13px;">Paste any text and your trained BiLSTM model classifies its political lean — running entirely on your weights.</p>',
    unsafe_allow_html=True
)

st.markdown("""
<div>
  <span class="arch-pill">Architecture: <span>Bi-LSTM</span></span>
  <span class="arch-pill">Embed dim: <span>128</span></span>
  <span class="arch-pill">Hidden dim: <span>64</span></span>
  <span class="arch-pill">Vocab: <span>10,000</span></span>
  <span class="arch-pill">Epochs: <span>12</span></span>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

PRESETS = {
    "Example A (Left)":  "The government must dramatically expand social welfare programs, raise the minimum wage, and implement a wealth tax on billionaires to combat rising inequality. Working families deserve universal healthcare, free college tuition, and strong union protections.",
    "Example B (Right)": "We need to cut government spending, reduce regulations on businesses, and lower taxes so the free market can drive economic growth. Individual liberty and personal responsibility are the foundations of a prosperous society.",
    "Example C (Left)":  "Climate change is an existential threat requiring immediate government intervention. We must transition to renewable energy, ban fossil fuel subsidies, and hold corporations accountable for their carbon emissions.",
    "Example D (Right)": "The border must be secured immediately. Illegal immigration undermines national sovereignty, strains public resources, and threatens the rule of law. We need stronger enforcement and a merit-based immigration system.",
}

col1, col2 = st.columns([3, 1])
with col2:
    preset = st.selectbox("Quick examples", ["— select —"] + list(PRESETS.keys()), label_visibility="collapsed")

default_text = PRESETS[preset] if preset != "— select —" else ""
text = st.text_area("Input Text", value=default_text, height=180,
                    placeholder="Paste a news headline, article, tweet, or political speech...")

analyze = st.button("Analyze with BiLSTM", type="primary", use_container_width=True)

if analyze:
    if len(text.strip()) < 20:
        st.warning("Please enter at least 20 characters.")
    else:
        with st.spinner("Running BiLSTM inference..."):
            try:
                model = load_model()
                logit, prob_left, prob_right = predict(text, model)
                label, emoji, cls = get_verdict(prob_left, prob_right)

                left_pct  = round(prob_left  * 100)
                right_pct = round(prob_right * 100)
                conf      = max(left_pct, right_pct)

                color_map = {"left": "#2a63d4", "right": "#c73131", "center": "#aaaaaa"}
                color = color_map[cls]

                st.markdown(f"""
                <div class="verdict-box verdict-{cls}">
                  <div class="verdict-title-{cls}">{emoji} {label}</div>
                  <div class="logit-label">logit: {logit:.4f} &nbsp;·&nbsp; confidence: {conf}%</div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown('<div class="section-label">Political Spectrum</div>', unsafe_allow_html=True)
                st.progress(prob_right, text=f"◀ Left ({left_pct}%)  ·  Right ({right_pct}%) ▶")

                col_l, col_r = st.columns(2)
                with col_l:
                    st.metric("◀ Left Lean", f"{left_pct}%")
                    st.progress(prob_left)
                with col_r:
                    st.metric("Right Lean ▶", f"{right_pct}%")
                    st.progress(prob_right)

            except FileNotFoundError:
                st.error("Model files not found. Make sure `model_files/` folder is in the same directory as app.py — see README.md.")

st.markdown("---")
st.markdown(
    '<p style="text-align:center;font-size:11px;color:#6a6a82;">Running your actual BiLSTM weights · vocab 10,000 · MAXLEN 200 · for educational purposes</p>',
    unsafe_allow_html=True
)
