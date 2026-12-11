"""Predict the digit in one or more image files with the trained NumPy network.

    python predict.py path/to/digit.png [more.png ...] [--model improved]
    python predict.py --test-index 0 5 42      # predict official MNIST test samples
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

import config
from src.neural_network import NeuralNetwork
from src.preprocessing import preprocess_digit_image


def load_model(name: str = "improved") -> NeuralNetwork:
    path = config.model_path(name)
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `python train.py --model {name}` first.")
    return NeuralNetwork.load(path)


def predict_image(model: NeuralNetwork, image) -> dict:
    """Preprocess an image (PIL / array) and return prediction details."""
    x28 = preprocess_digit_image(image)
    if x28 is None:
        raise ValueError("The image appears to be blank.")
    probs = model.predict_proba(x28.reshape(1, 784))[0]
    return {"digit": int(probs.argmax()), "confidence": float(probs.max()),
            "probabilities": probs.tolist(), "input_28x28": x28}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="*", type=Path)
    p.add_argument("--model", default="improved", choices=["baseline", "improved"])
    p.add_argument("--test-index", type=int, nargs="*", help="indices into the official MNIST test set")
    args = p.parse_args()
    model = load_model(args.model)
    print(f"Loaded {model}")

    for path in args.images:
        r = predict_image(model, Image.open(path))
        top3 = np.argsort(r["probabilities"])[::-1][:3]
        print(f"{path}: predicted {r['digit']} (confidence {r['confidence']:.2%}); top-3: "
              + ", ".join(f"{d}={r['probabilities'][d]:.2%}" for d in top3))

    if args.test_index:
        from src.dataset import load_mnist_raw
        _, _, x_test, y_test = load_mnist_raw(config.DATA_DIR, verbose=False)
        for i in args.test_index:
            probs = model.predict_proba(x_test[i].reshape(1, 784) / 255.0)[0]
            print(f"test[{i}]: true {y_test[i]} | predicted {probs.argmax()} ({probs.max():.2%})")
    if not args.images and not args.test_index:
        p.print_help()


if __name__ == "__main__":
    main()
