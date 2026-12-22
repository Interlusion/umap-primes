"""Run UMAP and save the coordinates together with everything needed to trace them."""

import inspect
import json
import resource
import subprocess
import time
import warnings
from contextlib import contextmanager, nullcontext
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import umap
import umap.umap_
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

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


@contextmanager
def shuffled_edges(seed: int):
    """Make UMAP's compatibility optimizer visit the graph edges in random order.

    By default it moves points one edge at a time in row order. This changes only that
    order, not the graph, its weights or the initial layout.
    """
    original = umap.umap_.optimize_layout_euclidean
    signature = inspect.signature(original)

    def patched(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        order = np.random.default_rng(seed).permutation(len(arguments["head"]))
        for name in ("head", "tail", "epochs_per_sample"):
            arguments[name] = arguments[name][order]
        return original(**arguments)

    umap.umap_.optimize_layout_euclidean = patched
    try:
        yield
    finally:
        umap.umap_.optimize_layout_euclidean = original


def embed(x, seed: int | None, shuffle_edges=False, **overrides) -> tuple[np.ndarray, dict]:
    """Embed x. seed=None runs in parallel and is not repeatable."""
    params = FAITHFUL | overrides
    params |= {"random_state": seed, "n_jobs": -1 if seed is None else 1}
    git = git_state()
    start = time.perf_counter()
    edges = shuffled_edges(seed or 0) if shuffle_edges else nullcontext()
    with warnings.catch_warnings(record=True) as caught, edges:
        warnings.simplefilter("always")
        model = umap.UMAP(**params)
        coords = model.fit_transform(x)
    runtime = time.perf_counter() - start
    meta = {
        "n": x.shape[0],
        "shape": list(x.shape),
        "nnz": int(x.nnz),
        "seed": seed,
        "edges_shuffled": shuffle_edges,
        # precomputed_knn holds whole arrays; the caller records where they came from.
        "umap_params": {k: v for k, v in model.get_params().items() if k != "precomputed_knn"},
        "versions": {p: version(p) for p in PACKAGES},
        "git": git,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_s": round(runtime, 1),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "warnings": sorted({f"{w.category.__name__}: {w.message}" for w in caught}),
        # Below 4096 rows umap uses full pairwise distances and keeps no neighbour lists.
        "knn": knn_summary(model._knn_indices, model._knn_dists)
        if hasattr(model, "_knn_indices")
        else None,
        "non_finite_rows": int((~np.isfinite(coords)).any(axis=1).sum()),
    }
    return coords.astype(np.float32), meta


def svd(x, seed: int) -> tuple[np.ndarray, dict]:
    """Linear baseline: TruncatedSVD of the rows scaled to unit length (cosine geometry)."""
    start = time.perf_counter()
    model = TruncatedSVD(n_components=2, random_state=seed)
    coords = model.fit_transform(normalize(x))
    return coords.astype(np.float32), {
        "n": x.shape[0],
        "shape": list(x.shape),
        "nnz": int(x.nnz),
        "seed": seed,
        "svd_params": model.get_params(),
        "explained_variance_ratio": model.explained_variance_ratio_.tolist(),
        "versions": {p: version(p) for p in PACKAGES},
        "git": git_state(),
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "runtime_s": round(time.perf_counter() - start, 1),
        "peak_memory_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        "warnings": [],
    }


def save_run(path: Path, coords: np.ndarray, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(f"{path}.npy", coords)  # not with_suffix: names may contain a dot, e.g. md-0.5
    Path(f"{path}.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")


def load_run(path: Path) -> tuple[np.ndarray, dict]:
    return np.load(f"{path}.npy"), json.loads(Path(f"{path}.json").read_text())
