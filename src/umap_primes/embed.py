"""Run UMAP and save the coordinates together with everything needed to trace them."""

import json
import resource
import subprocess
import time
import warnings
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import umap

# compatibility_layout=True selects the umap-learn 0.5.x pipeline (PyNNDescent settings,
# immediate-update SGD). It is the closest available match to the 2018 original; the 0.6
# pipeline uses Adam and samples negatives differently.
FAITHFUL = dict(
    metric="cosine",
    n_epochs=500,
    n_neighbors=15,
    min_dist=0.1,
    n_components=2,
    init="spectral",
    spread=1.0,
    learning_rate=1.0,
    negative_sample_rate=5,
    repulsion_strength=1.0,
    set_op_mix_ratio=1.0,
    local_connectivity=1.0,
    low_memory=True,
    unique=False,
    compatibility_layout=True,
    optimizer="compatibility",
    nearest_neighbor_backend="pynndescent",
)

PACKAGES = ("umap-learn", "pynndescent", "numba", "numpy", "scipy", "scikit-learn")


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def knn_summary(indices: np.ndarray, dists: np.ndarray) -> dict:
    """How often UMAP's neighbour lists are only duplicates, or contain unrelated rows."""
    # Column 0 is normally the row itself.
    others = dists[:, 1:]
    return {
        "rows_all_neighbours_identical": int((others < 1e-6).all(axis=1).sum()),
        "rows_with_unrelated_neighbour": int((others > 1 - 1e-6).any(axis=1).sum()),
        "rows_all_neighbours_unrelated": int((others > 1 - 1e-6).all(axis=1).sum()),
        "missing_neighbours": int((indices < 0).sum()),
    }


def embed(x, seed: int | None, **overrides) -> tuple[np.ndarray, dict]:
    """Embed x. seed=None runs in parallel and is not repeatable."""
    params = FAITHFUL | overrides
    params |= {"random_state": seed, "n_jobs": -1 if seed is None else 1}
    git = git_state()
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = umap.UMAP(**params)
        coords = model.fit_transform(x)
    runtime = time.perf_counter() - start
    meta = {
        "n": x.shape[0],
        "shape": list(x.shape),
        "nnz": int(x.nnz),
        "seed": seed,
        # precomputed_knn holds whole arrays; the caller records where they came from.
        "umap_params": {k: v for k, v in model.get_params().items() if k != "precomputed_knn"},
        "versions": {p: version(p) for p in PACKAGES},
        "git": git,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_s": round(runtime, 1),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
        "knn": knn_summary(model._knn_indices, model._knn_dists),
        "non_finite_rows": int((~np.isfinite(coords)).any(axis=1).sum()),
    }
    return coords.astype(np.float32), meta


def save_run(path: Path, coords: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path.with_suffix(".npy"), coords)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def load_run(path: Path) -> tuple[np.ndarray, dict]:
    return np.load(path.with_suffix(".npy")), json.loads(path.with_suffix(".json").read_text())
