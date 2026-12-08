"""Shared provenance, deterministic fits, and paired inference for the v2 sprint."""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from uk_rnd_diagnostics import OUTPUT as V1, day_mean, monthly_mean, paired_interval
from uk_rnd_physics import LEADS, START, TEST
from uk_scada_harmonized import OUTPUT as REBUILT, sha256, write_csv, write_json


OUTPUT = V1.with_name("uk_rnd_v2")
KEY = ["farm", "asset", "origin"]
TARGETS = ("endpoint", "window_max")
HOLDOUT = pd.Timestamp("2024-01-01")
BLOCKS = (14, 28)


def hcols(name):
    return [f"{name}_h{h:02d}" for h in LEADS]


def path_columns(values):
    return pd.DataFrame({key: value for key, value in values.items()})


def read_json(path):
    return json.loads(Path(path).read_text(encoding="ascii"))


def put_parquet(frame, path):
    stage = path.with_suffix(".pending")
    frame.to_parquet(stage, index=False, compression="zstd")
    stage.replace(path)


def record(output, stage, code, files, metadata, dependencies=(), inputs=None):
    source = Path(__file__).resolve().parent
    files = sorted({Path(p).relative_to(output).as_posix() for p in files})
    names = [Path(code).name, Path(__file__).name]
    metadata = dict(metadata)
    metadata.update(dict(version=1, stage=stage,
                         software={k: version(k) for k in ["lightgbm", "numpy", "pandas", "scipy", "scikit-learn", "pyarrow"]},
                         code_sha256={n: sha256(source / n) for n in names},
                         prior_manifest_sha256={n: sha256(output / n) for n in ["baseline_snapshot.json", *dependencies]},
                         external_input_sha256=inputs or {},
                         outputs_sha256={p: sha256(output / p) for p in files}))
    write_json(metadata, output / f"{stage}_manifest.json")


def snapshot(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "baseline_snapshot.json"
    extensions = {".json", ".csv", ".parquet", ".gz"}
    if path.exists():
        return path
    # The previously audited inputs are read only. Omit unrelated workspace files.
    entries = {}
    for root in (V1, REBUILT):
        entries[root.name] = {p.relative_to(root).as_posix(): sha256(p) for p in sorted(root.rglob("*"))
                              if p.is_file() and p.suffix in extensions}
    write_json(dict(version=1, input_folders=entries, scope="Prior audited UK outputs. Source files are read only."), path)
    return path


def model(config, objective="regression_l1", alpha=None, threads=1):
    trees, leaves, min_leaf, rate, penalty = config
    extra = {"alpha": alpha} if alpha is not None else {}
    return LGBMRegressor(objective=objective, n_estimators=trees, num_leaves=leaves, min_child_samples=min_leaf,
                         learning_rate=rate, reg_lambda=penalty, verbosity=-1, n_jobs=threads, max_bin=63,
                         random_state=2061, deterministic=True, force_col_wise=True, **extra)


def predict(estimator, x):
    return estimator.booster_.predict(x, num_threads=estimator.n_jobs)


def point_summary(data, actual, ref_pred, new_pred):
    actual, ref_pred, new_pred = (np.asarray(col, dtype=float) for col in (actual, ref_pred, new_pred))
    keep = np.isfinite(actual) & np.isfinite(ref_pred) & np.isfinite(new_pred)
    return metric_summary(data.loc[keep], np.abs(ref_pred[keep] - actual[keep]), np.abs(new_pred[keep] - actual[keep]))


def metric_summary(data, before, after):
    if not len(data):
        return dict(pairs=0, days=0, reference=np.nan, candidate=np.nan, gain=np.nan,
                    lo14=np.nan, hi14=np.nan, lo28=np.nan, hi28=np.nan)
    a, b = (day_mean(data, np.asarray(x, dtype=float)) for x in (before, after))
    mean, lo, hi = paired_interval(a - b, block=14)
    _, lo28, hi28 = paired_interval(a - b, block=28)
    return dict(pairs=len(data), days=len(a), reference=monthly_mean(a), candidate=monthly_mean(b),
                gain=mean, lo14=lo, hi14=hi, lo28=lo28, hi28=hi28)


def season_robust_cost(data, loss, incumbent=None):
    """Equal prior quarter weights with a penalty for the worst quarter regret."""
    assembled = pd.DataFrame({"loss": loss, "date": data.origin.to_numpy()})
    dated = assembled.groupby("date").loss.mean()
    q = dated.groupby(dated.index.to_period("Q")).agg(["mean", "size"])
    q = q[q["size"].ge(35)]["mean"]
    if len(q) == 0:
        return np.inf, 0
    if incumbent is None:
        return float(q.mean()), len(q)
    base = pd.DataFrame({"loss": incumbent, "date": data.origin.to_numpy()}).groupby("date").loss.mean()
    qbase = base.groupby(base.index.to_period("Q")).mean().reindex(q.index)
    return float(q.mean() + .20 * max(0, (q - qbase).max())), len(q)


def maturity(data, cutoff):
    return data.end_time.lt(cutoff)
