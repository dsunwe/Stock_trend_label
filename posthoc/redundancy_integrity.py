"""Validate redundancy run manifests and checkpoint files before reuse."""

import redundancy_common as rc

from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cache
from itertools import product
import json
import os
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

NULL_REPS = 200
CONSTANT_REPS = 50
PLACEBO_SEEDS = 10
MIN_SHIFT = 250

NULL_COLUMNS = ("rep", "asset", "model", "input", "period", "fold", "selected",
                "n", "n_pos", "tp", "tn", "auc", "variant")
PREDICTION_COLUMNS = ("Asset", "Period", "Fold", "Model", "Seed", "Delta", "Date",
                      "Actual", "Probability", "Prediction", "Selected")
FIDELITY_COLUMNS = ("asset", "seed", "delta", "set", "r2_S_on_first_three", "r2_S_on_six",
                    *(f"{stat}__{feature}" for feature in rc.FEATURES
                      for stat in ("corr_with_S", "lag1_autocorr")))
COUNTS = ["n", "n_pos", "tp", "tn"]
CANDIDATES = {model: len(rc.PLAN["training"][model]["candidates"]) for model in rc.MODELS}


def require(condition, path, message):
    if not condition:
        raise ValueError(f"{path}: {message}")


def output_root(path):
    root = Path(path).resolve()
    require(not root.is_relative_to(rc.ROOT / "archives") and not rc.ROOT.is_relative_to(root),
            root, "outputs must be separate from the frozen archives and the repository root")
    return root


def inside(root, name):
    path = Path(root).resolve() / name
    require(not path.is_symlink() and path.resolve() == path, path, "redirected checkpoint path")
    return path


@contextmanager
def run_lock(root):
    """Exclude other writers and release the lock when the process exits."""
    root = output_root(root)
    root.mkdir(parents=True, exist_ok=True)
    with inside(root, ".run.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"{root}: another process may be using this run directory") from exc
        yield


def null_settings(variant, count, assets, identity):
    return {"variant": variant, "reps_requested": count, "assets": list(assets), "seed_base": rc.SEED_BASE,
            "identity": identity, "versions": rc.package_versions(),
            "design": ("random return signs, magnitudes kept" if variant == "clustered"
                       else "random return signs, constant magnitude")}


def placebo_settings(count, assets, identity):
    return {"seeds_requested": count, "assets": list(assets), "seed_base": rc.SEED_BASE,
            "min_shift": MIN_SHIFT, "identity": identity, "versions": rc.package_versions()}


def verify_manifest(root, settings):
    path = inside(root, "manifest.json")
    require(path.is_file(), path, "missing run manifest")
    saved = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(saved, dict), path, "run manifest must be a JSON object")
    mismatches = [key for key, value in settings.items() if saved.get(key) != value]
    require(not mismatches, path, f"run settings differ ({', '.join(mismatches)}); use the original settings or a new output directory")
    return saved


def verify_archived_outputs(*names):
    records = json.loads((rc.SAVED / "package_manifest.json").read_text(encoding="utf-8"))["files"]
    for name in names:
        record = records[name]
        path = rc.SAVED / name
        require(path.is_file() and path.stat().st_size == record["bytes"] and rc.rx.sha256(path) == record["sha256"],
                path, "archived input differs from the package manifest")


def prepare_run(root, settings, workers):
    path = inside(root, "manifest.json")
    current_platform = {"system": platform.system(), "machine": platform.machine()}
    if path.exists():
        saved = verify_manifest(root, settings)
        require("platform" not in saved or saved["platform"] == current_platform, path,
                "checkpoint platform differs; use the original platform or a new output directory")
        return
    names = ("reps", "predictions", "fidelity")
    require(not any(next(inside(root, name).glob("*.csv"), None) for name in names), path,
            "checkpoints exist without a run manifest; use a new output directory")
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), **settings,
                "workers": workers, "platform": current_platform}
    with NamedTemporaryFile(dir=path.parent, prefix=".manifest-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checkpoint_files(root, name, prefix, width, count, assets, require_complete):
    directory = inside(root, name)
    require(not directory.exists() or directory.is_dir(), directory, "expected a checkpoint directory")
    expected = {f"{prefix}{index:0{width}d}_{asset}.csv": (index, asset)
                for index, asset in product(range(count), assets)}
    present = {path.name for path in directory.glob("*.csv")}
    unexpected = sorted(present - expected.keys())
    require(not unexpected, directory, f"{len(unexpected)} unexpected checkpoint CSVs: {', '.join(unexpected[:3])}")
    if require_complete:
        missing = sorted(expected.keys() - present)
        require(not missing, directory, f"{len(missing)} checkpoint CSVs missing: {', '.join(missing[:3])}")
    return {expected[name]: inside(directory, name) for name in sorted(present)}


def read_csv(path, columns, **kwargs):
    require(path.is_file(), path, "expected a checkpoint file")
    try:
        frame = pd.read_csv(path, **kwargs)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid checkpoint CSV: {exc}") from exc
    require(tuple(frame.columns) == columns and isinstance(frame.index, pd.RangeIndex),
            path, "unexpected checkpoint CSV columns or index")
    return frame


def numeric(frame, columns, path):
    values = frame[list(columns)]
    require(all(dtype.kind in "iuf" for dtype in values.dtypes) and np.isfinite(values.to_numpy()).all(),
            path, f"invalid numeric values in {', '.join(columns)}")
    return values


@cache
def fold_sizes():
    design = json.loads((rc.STUDY / "newaudit/design_validation.json").read_text(encoding="utf-8"))
    sizes = {str(i): len(split["test_origin_indices"])
             for i, split in enumerate(design["split_definitions"], 1)}
    sizes["pooled"] = sum(sizes[str(i)] for i in range(1, 6))
    return sizes


def validate_null(path, index, asset, variant):
    frame = read_csv(path, NULL_COLUMNS, dtype={"fold": str})
    sizes = fold_sizes()
    keys = ["model", "input", "fold"]
    expected = set(product(rc.MODELS, ("M0", "M1"), sizes))
    require(len(frame) == len(expected) and set(frame[keys].itertuples(index=False, name=None)) == expected,
            path, "expected exactly one row per model, input and fold")
    require(frame.rep.eq(index).all() and frame.asset.eq(asset).all() and frame.variant.eq(variant).all(),
            path, "replicate, asset or variant does not match the manifest and filename")
    require(frame.period.eq(np.where(frame.fold.eq("6"), "audit", "development")).all()
            and frame.n.eq(frame.fold.map(sizes)).all(), path, "period or fold size does not match the frozen calendar")
    counts = numeric(frame, COUNTS, path)
    require((counts % 1).eq(0).all().all() and (frame.n_pos.gt(0) & frame.n_pos.lt(frame.n)).all()
            and (frame.tp.ge(0) & frame.tp.le(frame.n_pos)).all()
            and (frame.tn.ge(0) & frame.tn.le(frame.n - frame.n_pos)).all()
            and frame.groupby("fold").n_pos.nunique().eq(1).all(), path, "invalid or inconsistent confusion counts")
    numeric(frame, ("selected", "auc"), path)
    pooled = frame.fold.eq("pooled")
    candidates = frame.model.map(CANDIDATES)
    require(frame.auc.between(0, 1).all() and frame.loc[pooled, "selected"].eq(-1).all()
            and (frame.loc[~pooled, "selected"] % 1).eq(0).all()
            and (frame.loc[~pooled, "selected"].ge(0) & frame.loc[~pooled, "selected"].lt(candidates[~pooled])).all(),
            path, "invalid ROC-AUC or selected candidate")
    summed = frame.loc[~pooled & frame.period.eq("development")].groupby(["model", "input"])[COUNTS].sum()
    require(frame.loc[pooled].set_index(["model", "input"])[COUNTS].sort_index().eq(summed).all().all(),
            path, "pooled confusion counts differ from the development folds")


@cache
def placebo_calendar(asset):
    data = rc.rx.load_frame(asset)
    calendar = []
    for split in rc.rx.normalized_splits(data, rc.PLAN):
        test = data.iloc[split["test_origin_indices"]]
        calendar.append(pd.DataFrame({"Period": split["period"], "Fold": split["fold"],
                                      "Date": test.Date.dt.strftime("%Y-%m-%d"), "Actual": test.LabelL1}))
    return pd.concat(calendar).sort_values("Date").to_numpy(), len(data)


def placebo_shift(asset, seed, rows):
    rng = np.random.default_rng([rc.SEED_BASE, 3, seed, rc.ASSETS.index(asset)])
    return int(rng.integers(MIN_SHIFT, rows - MIN_SHIFT + 1))


def validate_predictions(path, seed, asset):
    frame = read_csv(path, PREDICTION_COLUMNS, float_precision="round_trip")
    calendar, rows = placebo_calendar(asset)
    require(len(frame) == len(calendar) * len(rc.MODELS) and set(frame.Model) == set(rc.MODELS)
            and frame.Asset.eq(asset).all() and frame.Seed.eq(seed).all()
            and frame.Delta.eq(placebo_shift(asset, seed, rows)).all(),
            path, "prediction identity, delta or row count does not match the run")
    for model, group in frame.groupby("Model"):
        actual = group.sort_values("Date")[["Period", "Fold", "Date", "Actual"]].to_numpy()
        require(np.array_equal(actual, calendar), path, f"{model} predictions do not match the frozen calendar and labels")
        numeric(group, ("Probability", "Prediction", "Selected"), path)
        require(group.Probability.between(0, 1).all()
                and group.Prediction.eq(group.Probability.ge(rc.THRESHOLD)).all()
                and (group.Selected % 1).eq(0).all()
                and group.Selected.between(0, CANDIDATES[model] - 1).all()
                and group.groupby("Fold").Selected.nunique().eq(1).all(),
                path, f"{model} has invalid probabilities, predictions or selected candidates")


def validate_fidelity(path, seed, asset):
    frame = read_csv(path, FIDELITY_COLUMNS)
    _, rows = placebo_calendar(asset)
    require(len(frame) == 2 and set(frame["set"]) == {"F6", "Z6"} and frame.asset.eq(asset).all()
            and frame.seed.eq(seed).all() and frame.delta.eq(placebo_shift(asset, seed, rows)).all(),
            path, "fidelity identity or feature sets do not match the run")
    values = numeric(frame, FIDELITY_COLUMNS[4:], path)
    require(values.abs().le(1 + 1e-12).all().all() and values.iloc[:, :2].ge(-1e-12).all().all(),
            path, "fidelity statistics outside the expected range")


def scan_null(root, settings, *, require_complete=False):
    files = checkpoint_files(root, "reps", "rep", 3, settings["reps_requested"], settings["assets"], require_complete)
    for (index, asset), path in files.items():
        validate_null(path, index, asset, settings["variant"])
    return files


def scan_placebo(root, settings, *, require_complete=False):
    predictions = checkpoint_files(root, "predictions", "seed", 2, settings["seeds_requested"],
                                   settings["assets"], require_complete)
    fidelity = checkpoint_files(root, "fidelity", "seed", 2, settings["seeds_requested"],
                                settings["assets"], require_complete)
    for (seed, asset), path in predictions.items():
        validate_predictions(path, seed, asset)
    for (seed, asset), path in fidelity.items():
        validate_fidelity(path, seed, asset)
    return {key: (path, fidelity[key]) for key, path in predictions.items() if key in fidelity}
