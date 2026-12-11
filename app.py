"""Streamlit dashboard for the NumPy neural network.

Run:  streamlit run app.py
Every prediction shown here is computed by the trained NumPy model loaded
from models/*.npz. All metrics are read from files written by evaluate.py.
"""
from __future__ import annotations

import base64
import io

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

import config
from frontend import digit_canvas
from src.neural_network import NeuralNetwork
from src.preprocessing import preprocess_digit_image
from src.utils import load_json

st.set_page_config(page_title="Neural Network from Scratch · NumPy", page_icon="🧠", layout="wide")

ACCENT, ORANGE, BLUE, GREEN, RED, MUTED = "#8b5cf6", "#f97316", "#3b82f6", "#22c55e", "#ef4444", "#94a3b8"
MODEL_LABELS = {"improved": "Improved · 784-128-64-10", "baseline": "Baseline · 784-10-10"}

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 1250px;}
  .hero h1 {font-size: 2.3rem; margin-bottom: .2rem; background: linear-gradient(90deg,#a78bfa,#60a5fa);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
  .hero p {color: #94a3b8; font-size: 1.05rem;}
  .card {background: #141a2e; border: 1px solid #1f2a44; border-radius: 14px; padding: 16px 18px; height: 100%;}
  .card .label {color: #94a3b8; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em;}
  .card .value {font-size: 1.75rem; font-weight: 700; color: #f1f5f9; margin-top: 2px;}
  .card .sub {color: #64748b; font-size: .82rem;}
  .pill {display:inline-block; padding: 3px 10px; margin: 3px 4px 3px 0; border-radius: 999px;
         background:#1e1b4b; color:#c4b5fd; font-size:.82rem; border:1px solid #312e81;}
  .bigdigit {font-size: 5.5rem; font-weight: 800; line-height: 1; color: #a78bfa; text-align:center;}
  .muted {color:#94a3b8;}
  div[data-testid="stSidebarNav"] {display:none;}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading trained NumPy model…")
def load_model(name: str) -> NeuralNetwork | None:
    path = config.model_path(name)
    return NeuralNetwork.load(path) if path.exists() else None


@st.cache_data
def load_eval(name: str) -> dict | None:
    p = config.METRICS_DIR / f"{name}_evaluation.json"
    return load_json(p) if p.exists() else None


@st.cache_data
def load_history(name: str) -> dict | None:
    p = config.HISTORY_DIR / f"{name}_history.json"
    return load_json(p) if p.exists() else None


@st.cache_data(show_spinner="Loading MNIST test set…")
def load_test_set():
    from src.dataset import load_mnist_raw
    _, _, x_test, y_test = load_mnist_raw(config.DATA_DIR, verbose=False)
    return x_test.reshape(len(x_test), -1).astype(np.float32) / 255.0, y_test.astype(int)


@st.cache_data(show_spinner="Running the network on all 10,000 test images…")
def test_predictions(name: str):
    X, y = load_test_set()
    probs = load_model(name).predict_proba(X)
    return probs


def card(label: str, value: str, sub: str = "") -> str:
    return f'<div class="card"><div class="label">{label}</div><div class="value">{value}</div><div class="sub">{sub}</div></div>'


def plotly_layout(fig: go.Figure, height: int = 360, **kw) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif"), **kw)
    return fig


def prob_chart(probs: np.ndarray, title="Probability distribution") -> go.Figure:
    colors = [ACCENT if i == probs.argmax() else "#334155" for i in range(10)]
    fig = go.Figure(go.Bar(x=[str(i) for i in range(10)], y=probs * 100, marker_color=colors,
                           text=[f"{p:.1%}" for p in probs], textposition="outside",
                           hovertemplate="digit %{x}: %{y:.2f}%<extra></extra>"))
    fig.update_yaxes(range=[0, 112], title="probability (%)")
    fig.update_xaxes(title="digit", type="category")
    return plotly_layout(fig, 320, title=title)


def image_fig(img28: np.ndarray, title="", height=260) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=img28[::-1], colorscale="gray", showscale=False,
                               hovertemplate="row %{y}, col %{x}: %{z:.2f}<extra></extra>"))
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, scaleanchor="x")
    return plotly_layout(fig, height, title=title)


def require_model(name: str) -> NeuralNetwork:
    model = load_model(name)
    if model is None:
        st.error(f"No trained model found at `{config.model_path(name)}`.\n\n"
                 f"Train it first:  `python train.py --model {name}`  then  `python evaluate.py`.")
        st.stop()
    return model


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
PAGES = ["📊 Overview", "✍️ Live Digit Recognition", "📈 Training Analytics",
         "🕸️ Network Visualizer", "🔍 Prediction Explorer", "📚 About the Project"]
with st.sidebar:
    st.markdown("## 🧠 NN from Scratch")
    st.caption("Pure NumPy · no TensorFlow / PyTorch")
    page = st.radio("Navigate", PAGES, label_visibility="collapsed")
    st.divider()
    available = [n for n in ("improved", "baseline") if config.model_path(n).exists()]
    if available:
        model_name = st.selectbox("Model used for predictions", available, format_func=MODEL_LABELS.get)
    else:
        model_name = "improved"
        st.warning("No trained models found. Run `python train.py`.")
    ev = load_eval(model_name)
    if ev:
        st.metric("Test accuracy", f"{ev['test_accuracy']:.2%}")
    st.caption("All numbers are read from `outputs/` files produced by `train.py` and `evaluate.py`.")


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview():
    st.markdown('<div class="hero"><h1>Neural Network from Scratch</h1>'
                '<p>A fully connected neural network written in pure NumPy (forward propagation, '
                'backpropagation, softmax and cross-entropy, mini-batch gradient descent), trained on the '
                'original MNIST handwritten-digit dataset.</p></div>', unsafe_allow_html=True)
    model = require_model(model_name)
    ev = load_eval(model_name)
    meta = getattr(model, "metadata", {})
    ds = meta.get("dataset", {})
    cols = st.columns(4)
    cols[0].markdown(card("Test accuracy", f"{ev['test_accuracy']:.2%}" if ev else "n/a",
                          f"{ev['correct_predictions']:,} / {ev['test_samples']:,} correct" if ev else "run evaluate.py"),
                     unsafe_allow_html=True)
    cols[1].markdown(card("Dataset", "70,000", f"train {ds.get('train', '?'):,} · val {ds.get('validation', '?'):,} · test {ds.get('test', '?'):,}"),
                     unsafe_allow_html=True)
    cols[2].markdown(card("Trainable parameters", f"{model.num_parameters:,}", "weights + biases"), unsafe_allow_html=True)
    cols[3].markdown(card("Architecture", " → ".join(map(str, model.layer_sizes)), "ReLU hidden · softmax output"),
                     unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Model description")
        st.markdown(f"""
- **Input:** a 28×28 grayscale image flattened to 784 values scaled to [0, 1].
- **Hidden layers:** {", ".join(str(s) for s in model.layer_sizes[1:-1])} neurons with **ReLU**, using He-initialized weights.
- **Output:** 10 neurons with **softmax**, which gives a probability for each digit 0-9.
- **Training:** mini-batch gradient descent on categorical cross-entropy, with seeded shuffling, early stopping
  on validation loss and restoration of the best weights.
- **Evaluation:** the official 10,000-image MNIST test set, which was never used for training or model selection.
""")
        comp = config.METRICS_DIR / "model_comparison.json"
        if comp.exists():
            data = load_json(comp)
            st.subheader("Baseline vs. improved (test set)")
            st.dataframe(
                [{"Model": MODEL_LABELS.get(n, n), "Parameters": f"{r['parameters']:,}",
                  "Test accuracy": f"{r['test_accuracy']:.2%}", "Test loss": f"{r['test_loss']:.4f}",
                  "Macro F1": f"{r['macro_f1']:.4f}"} for n, r in data.items()],
                hide_index=True, width="stretch")
    with right:
        st.subheader("Technology stack")
        stack = ["Python", "NumPy (all neural-network math)", "Pandas", "Matplotlib", "Seaborn", "Plotly", "Pillow",
                 "scikit-learn (data split + metric cross-check only)", "Streamlit", "Pytest", "Jupyter"]
        st.markdown("".join(f'<span class="pill">{s}</span>' for s in stack), unsafe_allow_html=True)
        st.subheader("Not used")
        st.markdown("".join(f'<span class="pill" style="background:#2a1215;color:#fca5a5;border-color:#7f1d1d">{s}</span>'
                            for s in ["TensorFlow", "PyTorch", "Keras", "JAX", "autodiff", "pretrained models"]),
                    unsafe_allow_html=True)
        fig = config.FIGURES_DIR / "mnist_samples.png"
        if fig.exists():
            st.image(str(fig), caption="Random MNIST test digits", width="stretch")


def _decode_data_url(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))


def show_prediction(model: NeuralNetwork, image, source: str):
    x28 = preprocess_digit_image(image)
    if x28 is None:
        st.info("The canvas or image is empty. Draw a digit (0-9) to see a prediction.")
        return
    probs = model.predict_proba(x28.reshape(1, 784))[0]
    st.session_state["last_input"] = x28
    pred, conf = int(probs.argmax()), float(probs.max())
    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown(f'<div class="card"><div class="label">Predicted digit ({source})</div>'
                    f'<div class="bigdigit">{pred}</div>'
                    f'<div class="sub" style="text-align:center">confidence {conf:.2%}</div></div>',
                    unsafe_allow_html=True)
        if conf < 0.6:
            st.warning("Low confidence: the network is unsure. Try a larger, centered digit.")
    with c2:
        st.plotly_chart(image_fig(x28, "Preprocessed 28×28 network input", 240), width="stretch")
    st.plotly_chart(prob_chart(probs), width="stretch")


def page_live():
    st.title("✍️ Live Handwritten Digit Recognition")
    st.caption("Draw a digit with your mouse, finger or stylus. The prediction updates after each stroke, "
               "and it is computed by the trained NumPy network in this app.")
    model = require_model(model_name)
    tab_draw, tab_upload = st.tabs(["Draw", "Upload image"])
    with tab_draw:
        left, right = st.columns([1, 1.25])
        with left:
            result = digit_canvas(live=True, key="canvas")
            st.caption("Tip: draw large and centered, using a single digit. The app then crops it, scales it "
                       "to 20 px, and centers it by its center of mass in a 28×28 image, like MNIST.")
        with right:
            if result and result.get("image") and result.get("action") != "clear":
                show_prediction(model, _decode_data_url(result["image"]), "canvas")
            else:
                st.info("Draw a digit on the canvas to see the prediction.")
    with tab_upload:
        up = st.file_uploader("Upload a picture of a single handwritten digit", type=["png", "jpg", "jpeg", "bmp", "webp"])
        if up is not None:
            try:
                img = Image.open(up)
            except Exception as e:  # corrupt / unsupported file
                st.error(f"Could not read the image: {e}")
                return
            c1, c2 = st.columns([1, 2])
            c1.image(img, caption="Uploaded image", width="stretch")
            with c2:
                show_prediction(model, img, "upload")
            st.caption("Light and dark backgrounds are detected automatically. Photos with shadows, "
                       "clutter, or more than one digit will reduce accuracy.")


def page_training():
    st.title("📈 Training Analytics")
    names = [n for n in ("improved", "baseline") if load_history(n)]
    if not names:
        st.error("No training history found. Run `python train.py`.")
        return
    tabs = st.tabs([MODEL_LABELS[n] for n in names] + ["Comparison"])
    for tab, name in zip(tabs, names):
        with tab:
            h, ev = load_history(name), load_eval(name)
            c = st.columns(4)
            c[0].metric(f"Best epoch (of {len(h['epoch'])} run)", h["best_epoch"])
            c[1].metric("Best val. loss", f"{h['best_val_loss']:.4f}")
            c[2].metric("Test accuracy", f"{ev['test_accuracy']:.2%}" if ev else "n/a")
            c[3].metric("Training time" + (" (early stopped)" if h["stopped_early"] else ""), f"{h['total_time']:.1f}s")
            l, r = st.columns(2)
            for col, key, ylab, scale in ((l, "loss", "cross-entropy loss", 1), (r, "acc", "accuracy (%)", 100)):
                fig = go.Figure()
                fig.add_scatter(x=h["epoch"], y=np.array(h[f"train_{key}"]) * scale, name="training", line_color=BLUE)
                fig.add_scatter(x=h["epoch"], y=np.array(h[f"val_{key}"]) * scale, name="validation", line_color=ORANGE)
                fig.add_vline(x=h["best_epoch"], line_dash="dash", line_color=MUTED, annotation_text="best")
                fig.update_xaxes(title="epoch")
                fig.update_yaxes(title=ylab)
                col.plotly_chart(plotly_layout(fig, 330, title=f"{'Loss' if key == 'loss' else 'Accuracy'} vs. epochs",
                                               legend=dict(orientation="h", y=-0.25)), width="stretch")
            with st.expander("Training configuration", expanded=False):
                st.json(h["config"])
            if ev:
                l, r = st.columns([1.1, 1])
                cm = np.array(ev["classification_report"]["confusion_matrix"])
                fig = go.Figure(go.Heatmap(z=cm, x=list(map(str, range(10))), y=list(map(str, range(10))),
                                           colorscale="Purples", text=cm, texttemplate="%{text}",
                                           hovertemplate="true %{y} → predicted %{x}: %{z}<extra></extra>"))
                fig.update_yaxes(autorange="reversed", title="true digit")
                fig.update_xaxes(title="predicted digit", side="bottom")
                l.plotly_chart(plotly_layout(fig, 460, title="Confusion matrix (test set)"), width="stretch")
                pc = ev["classification_report"]["per_class"]
                rows = [{"digit": k, "precision": f"{v['precision']:.4f}", "recall": f"{v['recall']:.4f}",
                         "F1": f"{v['f1']:.4f}", "support": v["support"]} for k, v in pc.items()]
                for avg in ("macro_avg", "weighted_avg"):
                    a = ev["classification_report"][avg]
                    rows.append({"digit": avg.replace("_", " "), "precision": f"{a['precision']:.4f}",
                                 "recall": f"{a['recall']:.4f}", "F1": f"{a['f1']:.4f}", "support": ev["test_samples"]})
                r.markdown("**Classification report (test set)**")
                r.dataframe(rows, hide_index=True, width="stretch", height=470)
                st.markdown("**Most frequent confusions and likely causes**")
                st.dataframe([{"true → predicted": f"{c['true']} → {c['predicted']}", "count": c["count"],
                               "why": c["explanation"]} for c in ev["top_confusions"][:6]],
                             hide_index=True, width="stretch")
    with tabs[-1]:
        evs = {n: load_eval(n) for n in names if load_eval(n)}
        if len(evs) < 2:
            st.info("Train and evaluate both models to see the comparison.")
            return
        c = st.columns(3)
        for col, key, label, fmt in ((c[0], "test_accuracy", "Test accuracy", "{:.2%}"),
                                     (c[1], "macro_f1", "Macro F1", "{:.4f}"), (c[2], "test_loss", "Test loss", "{:.4f}")):
            fig = go.Figure(go.Bar(x=[MODEL_LABELS[n] for n in evs], y=[evs[n][key] for n in evs],
                                   marker_color=[ACCENT if n == "improved" else MUTED for n in evs],
                                   text=[fmt.format(evs[n][key]) for n in evs], textposition="outside"))
            col.plotly_chart(plotly_layout(fig, 320, title=label), width="stretch")
        fig = go.Figure()
        for n, color in zip(names, (ACCENT, MUTED)):
            h = load_history(n)
            fig.add_scatter(x=h["epoch"], y=np.array(h["val_acc"]) * 100, name=f"{n} validation", line_color=color)
            fig.add_scatter(x=h["epoch"], y=np.array(h["train_acc"]) * 100, name=f"{n} training",
                            line=dict(color=color, dash="dot"))
        fig.update_xaxes(title="epoch")
        fig.update_yaxes(title="accuracy (%)")
        st.plotly_chart(plotly_layout(fig, 380, title="Accuracy curves: baseline vs. improved"), width="stretch")
        st.caption("Both models were trained with the same data split, seed, learning rate (0.1), batch size (64) "
                   "and early-stopping rule, and both were evaluated on the same 10,000 test images.")


def network_diagram(layer_sizes, activations=None, max_drawn=16) -> go.Figure:
    fig = go.Figure()
    xs = np.linspace(0, 1, len(layer_sizes))
    pos = []
    for li, n in enumerate(layer_sizes):
        shown = min(n, max_drawn)
        if activations is not None and n > shown:  # show the most active neurons
            idx = np.sort(np.argsort(activations[li])[::-1][:shown])
        else:
            idx = np.arange(shown)
        pos.append((xs[li], np.linspace(0.05, 0.95, shown)[::-1], idx))
    ex, ey = [], []
    for (x0, y0s, _), (x1, y1s, _) in zip(pos[:-1], pos[1:]):
        for y0 in y0s:
            for y1 in y1s:
                ex += [x0, x1, None]
                ey += [y0, y1, None]
    fig.add_scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(148,163,184,0.12)", width=1), hoverinfo="skip")
    names = ["Input"] + [f"Hidden {i}" for i in range(1, len(layer_sizes) - 1)] + ["Output"]
    acts = ["x / 255"] + ["ReLU"] * (len(layer_sizes) - 2) + ["softmax"]
    for li, (x, ys, idx) in enumerate(pos):
        if activations is not None:
            a = activations[li][idx]
            vals = a / (activations[li].max() + 1e-9)
            hover = [f"{names[li]} neuron {i}: {v:.3f}" for i, v in zip(idx, a)]
            marker = dict(size=14, color=vals, colorscale="Plasma", cmin=0, cmax=1, line=dict(color="#0b1020", width=1))
        else:
            hover = [f"{names[li]} neuron {i}" for i in idx]
            marker = dict(size=14, color=[BLUE, ACCENT, ACCENT, ORANGE][min(li, 3) if li < len(layer_sizes) - 1 else 3])
        text = [str(i) for i in idx] if li == len(layer_sizes) - 1 else None
        fig.add_scatter(x=[x] * len(ys), y=ys, mode="markers+text" if text else "markers", marker=marker,
                        text=text, textposition="middle right", hovertext=hover, hoverinfo="text")
        shown_note = f"(showing {len(idx)})" if layer_sizes[li] > len(idx) else ""
        fig.add_annotation(x=x, y=1.08, text=f"<b>{names[li]}</b><br>{layer_sizes[li]} neurons {shown_note}<br>{acts[li]}",
                           showarrow=False, font=dict(size=12))
    fig.update_xaxes(visible=False, range=[-0.08, 1.1])
    fig.update_yaxes(visible=False, range=[-0.02, 1.2])
    return plotly_layout(fig, 520, showlegend=False)


def page_visualizer():
    st.title("🕸️ Neural Network Visualizer")
    model = require_model(model_name)
    rows = model.parameter_breakdown()
    c = st.columns(len(model.layer_sizes))
    for i, n in enumerate(model.layer_sizes):
        label = "Input" if i == 0 else ("Output" if i == len(model.layer_sizes) - 1 else f"Hidden {i}")
        sub = "pixels" if i == 0 else f"{rows[i - 1]['activation']} · {rows[i - 1]['total']:,} params"
        c[i].markdown(card(label, f"{n}", sub), unsafe_allow_html=True)
    st.write("")

    st.subheader("Forward propagation flow on a real input")
    src = st.radio("Input", ["Random MNIST test image", "My last drawing / upload"], horizontal=True)
    if src.startswith("My") and "last_input" in st.session_state:
        x = st.session_state["last_input"].reshape(1, 784)
        caption = "your drawing"
    else:
        if src.startswith("My"):
            st.info("No drawing yet. Showing a random test image instead. Draw a digit on the "
                    "Live Digit Recognition page first.")
        X, y = load_test_set()
        if st.button("🎲 New random sample") or "viz_idx" not in st.session_state:
            st.session_state["viz_idx"] = int(np.random.default_rng().integers(len(X)))
        i = st.session_state["viz_idx"]
        x = X[i:i + 1]
        caption = f"test image #{i} (true label {y[i]})"
    _, cache = model.forward(x)
    acts = [cache[f"A{l}"][0] for l in range(model.num_layers + 1)]
    st.plotly_chart(network_diagram(model.layer_sizes, acts), width="stretch")
    st.caption(f"Neuron color shows activation strength for {caption}. In large layers, the 16 most active "
               "neurons are drawn. Hover over a neuron to see its value.")

    cols = st.columns(model.num_layers + 1)
    cols[0].plotly_chart(image_fig(x.reshape(28, 28), "A0: input (28×28)", 250), width="stretch")
    for l in range(1, model.num_layers + 1):
        a = acts[l]
        if l < model.num_layers:
            w = 16 if a.size >= 64 else int(np.ceil(np.sqrt(a.size)))
            grid = np.full(int(np.ceil(a.size / w)) * w, np.nan)
            grid[:a.size] = a
            fig = go.Figure(go.Heatmap(z=grid.reshape(-1, w)[::-1], colorscale="Plasma", showscale=False,
                                       hovertemplate="activation %{z:.3f}<extra></extra>"))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(visible=False)
            dead = int((a == 0).sum())
            cols[l].plotly_chart(plotly_layout(fig, 250, title=f"A{l}: ReLU ({dead}/{a.size} inactive)"),
                                 width="stretch")
        else:
            cols[l].plotly_chart(prob_chart(a, f"A{l}: softmax → predicts {a.argmax()}").update_layout(height=250),
                                 width="stretch")

    st.subheader("Layer-by-layer equations and parameters")
    st.latex(r"Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}, \qquad A^{[l]} = \mathrm{ReLU}(Z^{[l]}) \;\; (\text{hidden}),"
             r"\qquad A^{[L]} = \mathrm{softmax}(Z^{[L]})")
    st.dataframe([{"Layer": f"{r['layer']}", "Weights shape": r["shape"].replace("->", "×"),
                   "Weights": f"{r['weights']:,}", "Biases": r["biases"], "Total": f"{r['total']:,}",
                   "Activation": r["activation"]} for r in rows] +
                 [{"Layer": "Σ", "Weights shape": "", "Weights": f"{sum(r['weights'] for r in rows):,}",
                   "Biases": sum(r["biases"] for r in rows), "Total": f"{model.num_parameters:,}", "Activation": ""}],
                 hide_index=True, width="stretch")


def page_explorer():
    st.title("🔍 Prediction Explorer")
    require_model(model_name)
    X, y = load_test_set()
    probs = test_predictions(model_name)
    pred, conf = probs.argmax(1), probs.max(1)
    correct = pred == y
    c = st.columns(4)
    c[0].metric("Test images", f"{len(y):,}")
    c[1].metric("Correct", f"{correct.sum():,}")
    c[2].metric("Misclassified", f"{(~correct).sum():,}")
    c[3].metric("Accuracy", f"{correct.mean():.2%}")

    f1, f2, f3, f4 = st.columns([1.3, 1, 1, 1])
    show = f1.selectbox("Show", ["All", "Correct only", "Misclassified only", "Low confidence (< 70%)"])
    digit = f2.selectbox("True digit", ["Any"] + list(range(10)))
    n = f3.slider("Samples", 8, 40, 16, step=8)
    if f4.button("🎲 Shuffle", width="stretch") or "explorer_seed" not in st.session_state:
        st.session_state["explorer_seed"] = int(np.random.default_rng().integers(1 << 30))
    mask = np.ones(len(y), bool)
    mask &= {"All": mask, "Correct only": correct, "Misclassified only": ~correct,
             "Low confidence (< 70%)": conf < 0.7}[show]
    if digit != "Any":
        mask &= y == digit
    idx = np.where(mask)[0]
    if idx.size == 0:
        st.info("No test images match these filters.")
        return
    rng = np.random.default_rng(st.session_state["explorer_seed"])
    chosen = rng.choice(idx, size=min(n, idx.size), replace=False)
    st.caption(f"{idx.size:,} test images match the filters. Showing {len(chosen)}. "
               "Green means a correct prediction and red means a misclassification.")
    per_row = 8
    for r in range(0, len(chosen), per_row):
        cols = st.columns(per_row)
        for col, i in zip(cols, chosen[r:r + per_row]):
            ok = correct[i]
            col.image((X[i].reshape(28, 28) * 255).astype(np.uint8), width="stretch", clamp=True)
            col.markdown(f"<div style='text-align:center;font-size:.85rem;color:{GREEN if ok else RED}'>"
                         f"pred <b>{pred[i]}</b> · true <b>{y[i]}</b><br>{conf[i]:.1%}</div>", unsafe_allow_html=True)
    st.divider()
    st.subheader("Inspect one test image")
    i = st.number_input("Test index (0-9999)", 0, len(y) - 1, int(chosen[0]))
    a, b = st.columns([1, 2])
    a.plotly_chart(image_fig(X[i].reshape(28, 28), f"#{i}: true {y[i]} · predicted {pred[i]}", 300),
                   width="stretch")
    b.plotly_chart(prob_chart(probs[i]), width="stretch")


def page_about():
    st.title("📚 About the Project")
    st.markdown("""
### Artificial Neural Networks
An artificial neural network is a chain of simple functions. Each **layer** multiplies its input by a weight matrix,
adds a bias vector, and passes the result through a non-linear **activation function**. With enough neurons and
non-linear layers, such a network can approximate very complex functions. Here, that function maps 784 pixels to
10 digit probabilities.

### Forward propagation
Data flows from the input to the output. Samples are stored as rows of the matrix $A^{[0]} = X$ (shape *m × 784*).
""")
    st.latex(r"Z^{[l]} = A^{[l-1]}W^{[l]} + b^{[l]} \qquad A^{[l]} = g^{[l]}(Z^{[l]})")
    st.markdown("### ReLU (hidden layers)")
    st.latex(r"\mathrm{ReLU}(z) = \max(0, z) \qquad \mathrm{ReLU}'(z) = \begin{cases}1 & z > 0\\ 0 & z \le 0\end{cases}")
    st.markdown("ReLU is cheap to compute, and its gradient is 1 for active units, so gradients do not shrink as "
                "they pass backwards through layers. This avoids the *vanishing gradient* problem of sigmoid/tanh.")
    st.markdown("### Softmax (output layer)")
    st.latex(r"\mathrm{softmax}(z)_k = \frac{e^{z_k - \max_j z_j}}{\sum_{i} e^{z_i - \max_j z_j}}")
    st.markdown("Softmax turns 10 raw scores (logits) into probabilities that sum to 1. Subtracting the maximum "
                "logit leaves the result unchanged and prevents `exp()` overflow.")
    st.markdown("### Cross-entropy loss")
    st.latex(r"\mathcal{L} = -\frac{1}{m}\sum_{i=1}^{m}\sum_{k=0}^{9} y_{ik}\,\log p_{ik}")
    st.markdown("Only the probability assigned to the *correct* class counts. A confident wrong answer "
                "($p \\to 0$) is penalized heavily. Probabilities are clipped to $[10^{-12}, 1]$ to avoid $\\log 0$.")
    st.markdown("### Backpropagation")
    st.markdown("The chain rule is applied layer by layer from the output backwards. Softmax and cross-entropy "
                "combine into a very simple output gradient:")
    st.latex(r"dZ^{[L]} = \tfrac{1}{m}(P - Y) \quad dW^{[l]} = A^{[l-1]\top} dZ^{[l]} \quad "
             r"db^{[l]} = \textstyle\sum_i dZ^{[l]}_i \quad dZ^{[l-1]} = (dZ^{[l]} W^{[l]\top}) \odot \mathrm{ReLU}'(Z^{[l-1]})")
    st.markdown("These hand-derived gradients are checked against numerical finite differences in the test suite "
                "(`tests/test_gradient_check.py`), with relative error below 1e-7.")
    st.markdown("### Gradient descent")
    st.latex(r"W^{[l]} \leftarrow W^{[l]} - \alpha\, dW^{[l]} \qquad b^{[l]} \leftarrow b^{[l]} - \alpha\, db^{[l]}")
    st.markdown("""
Each **epoch** shuffles the 54,000 training images and splits them into **mini-batches** of 64. After every
batch, the network takes one gradient step with learning rate α = 0.1. Validation loss is measured after each
epoch. Training stops when it has not improved for 5 epochs, and the weights from the best epoch are restored.

### Why build it from scratch?
* You **understand** every matrix shape, gradient and update rule. Nothing is hidden inside `model.fit()`.
* It is the best preparation for debugging real models: exploding losses, dead ReLUs, shape bugs, overfitting.
* It shows that "deep learning" is linear algebra plus calculus, and that a few hundred lines of NumPy
  can reach about 98% accuracy on MNIST.

### Acknowledgement
Conceptual reference: [this YouTube tutorial on building a neural network from scratch with NumPy](https://youtu.be/w8yWXqWQYmU).
The simple 784-10-10 baseline is modeled on the tutorial's approach. All code in this project was written
independently.
Dataset: MNIST by Y. LeCun, C. Cortes and C. J. C. Burges.
""")


{
    PAGES[0]: page_overview, PAGES[1]: page_live, PAGES[2]: page_training,
    PAGES[3]: page_visualizer, PAGES[4]: page_explorer, PAGES[5]: page_about,
}[page]()
