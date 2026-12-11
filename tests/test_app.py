"""Headless frontend tests using Streamlit's AppTest (no browser needed)."""
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "models" / "improved_model.npz").exists() or not (ROOT / "data" / "mnist.npz").exists(),
    reason="requires trained model and cached MNIST",
)

PAGES = ["📊 Overview", "✍️ Live Digit Recognition", "📈 Training Analytics",
         "🕸️ Network Visualizer", "🔍 Prediction Explorer", "📚 About the Project"]


def _app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exceptions(page):
    at = _app()
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception


@pytest.mark.parametrize("model", ["improved", "baseline"])
def test_overview_shows_real_test_accuracy(model):
    import json
    ev = json.loads((ROOT / "outputs" / "metrics" / f"{model}_evaluation.json").read_text())
    at = _app()
    at.run()
    at.sidebar.selectbox[0].set_value(model).run()
    assert at.sidebar.metric[0].value == f"{ev['test_accuracy']:.2%}"


def test_app_prediction_path_uses_saved_numpy_model():
    """The function the frontend calls must give the same answer as the saved model."""
    from PIL import Image
    import predict
    from src.dataset import load_mnist_raw
    from src.neural_network import NeuralNetwork
    _, _, x_test, y_test = load_mnist_raw(ROOT / "data", verbose=False)
    model = NeuralNetwork.load(ROOT / "models" / "improved_model.npz")
    hits = 0
    for i in range(50):
        # Upscale to canvas size, as if the user drew it, then run the full app preprocessing.
        img = Image.fromarray(x_test[i]).resize((280, 280), Image.BILINEAR)
        r = predict.predict_image(model, img)
        assert abs(sum(r["probabilities"]) - 1) < 1e-9
        hits += r["digit"] == y_test[i]
    assert hits >= 45  # re-centering MNIST digits should keep predictions almost always right
