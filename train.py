"""Train the baseline and/or improved network on MNIST.

Examples:
    python train.py                       # train both models (full mode)
    python train.py --model improved      # train one model
    python train.py --quick               # fast smoke test on 5k samples, 3 epochs
    python train.py --model improved --lr 0.05 --epochs 40 --batch-size 128 --hidden 256 128
"""
from __future__ import annotations

import argparse
from dataclasses import replace

import config
from src.dataset import load_mnist
from src.neural_network import NeuralNetwork
from src.trainer import train
from src.utils import save_json, set_seed
from src.visualization import plot_training_curves


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["baseline", "improved", "both"], default="both")
    p.add_argument("--quick", action="store_true", help="quick mode: small subset, few epochs, separate output files")
    p.add_argument("--lr", type=float, help="learning rate")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--hidden", type=int, nargs="+", help="hidden layer sizes, e.g. --hidden 128 64")
    p.add_argument("--seed", type=int)
    p.add_argument("--patience", type=int, help="early stopping patience (0 disables)")
    p.add_argument("--optimizer", choices=["sgd", "momentum"])
    return p.parse_args()


def build_config(name: str, args) -> config.TrainConfig:
    cfg = config.MODEL_CONFIGS[name]
    overrides = {
        "learning_rate": args.lr, "epochs": args.epochs, "batch_size": args.batch_size,
        "hidden_sizes": args.hidden, "seed": args.seed, "patience": args.patience, "optimizer": args.optimizer,
    }
    cfg = replace(cfg, **{k: v for k, v in overrides.items() if v is not None})
    if args.quick:
        cfg = replace(cfg, name=f"{name}_quick", epochs=args.epochs or config.QUICK_EPOCHS)
    return cfg


def run(cfg: config.TrainConfig, data) -> dict:
    print(f"\n=== Training '{cfg.name}': {' -> '.join(map(str, cfg.layer_sizes))} ===")
    set_seed(cfg.seed)
    model = NeuralNetwork(cfg.layer_sizes, seed=cfg.seed)
    print(f"{model} | lr={cfg.learning_rate} batch={cfg.batch_size} epochs<={cfg.epochs} "
          f"patience={cfg.patience} optimizer={cfg.optimizer}")
    ckpt = config.model_path(cfg.name)
    history = train(
        model, data.X_train, data.Y_train, data.y_train, data.X_val, data.Y_val, data.y_val,
        learning_rate=cfg.learning_rate, epochs=cfg.epochs, batch_size=cfg.batch_size, seed=cfg.seed,
        patience=cfg.patience or None, min_delta=cfg.min_delta, optimizer=cfg.optimizer,
        momentum=cfg.momentum, checkpoint_path=ckpt,
        checkpoint_metadata={"name": cfg.name, "config": cfg.to_dict(), "dataset": data.summary()},
    )
    # Re-save the restored best weights together with the final training summary.
    model.save(ckpt, {"name": cfg.name, "config": cfg.to_dict(), "dataset": data.summary(),
                      "best_epoch": history["best_epoch"], "best_val_loss": history["best_val_loss"],
                      "val_acc": history["val_acc"][history["best_epoch"] - 1],
                      "parameters": model.num_parameters})
    record = {"config": cfg.to_dict(), "dataset": data.summary(), "parameters": model.num_parameters, **history}
    hist_path = save_json(record, config.HISTORY_DIR / f"{cfg.name}_history.json")
    fig_path = config.FIGURES_DIR / f"{cfg.name}_training_curves.png"
    plot_training_curves(history, fig_path, title=f"{cfg.name}: {' → '.join(map(str, cfg.layer_sizes))}")
    print(f"Saved model -> {ckpt}\nSaved history -> {hist_path}\nSaved curves -> {fig_path}")
    return record


def main():
    args = parse_args()
    names = ["baseline", "improved"] if args.model == "both" else [args.model]
    data = load_mnist(config.DATA_DIR, val_size=config.VALIDATION_SIZE, seed=args.seed or config.DEFAULT_SEED,
                      train_subset=config.QUICK_TRAIN_SAMPLES if args.quick else None)
    print(f"Dataset: {data.summary()}")
    for name in names:
        run(build_config(name, args), data)


if __name__ == "__main__":
    main()
