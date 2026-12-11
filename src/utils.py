"""Small shared helpers: seeding, JSON I/O, timing, formatting."""
from __future__ import annotations

import json
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np


def set_seed(seed: int) -> None:
    """Seed Python and NumPy's legacy global RNG (the model itself uses
    explicit `np.random.default_rng(seed)` generators)."""
    random.seed(seed)
    np.random.seed(seed)


class _NumpyEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return super().default(o)


def save_json(obj, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=_NumpyEncoder))
    return path


def load_json(path: str | Path):
    return json.loads(Path(path).read_text())


@contextmanager
def timer():
    """with timer() as t: ... ; t() -> elapsed seconds."""
    start = time.perf_counter()
    elapsed = {"v": None}
    yield lambda: elapsed["v"] if elapsed["v"] is not None else time.perf_counter() - start
    elapsed["v"] = time.perf_counter() - start


def format_seconds(s: float) -> str:
    return f"{s:.1f}s" if s < 60 else f"{int(s // 60)}m {s % 60:.0f}s"
