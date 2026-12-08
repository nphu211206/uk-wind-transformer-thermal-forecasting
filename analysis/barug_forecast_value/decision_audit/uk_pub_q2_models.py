"""Compare matched direct and scenario residuals across model families."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256 as digest
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from uk_pub_q2_common import CASE, FROZEN, KEY, OUTPUT, exact_match, init, panels, record, save_table, sha256, table
from uk_rnd_physics import AIR, W80
from uk_rnd_v2_common import hcols
from uk_rnd_v3_readout_parallel import prepare
from uk_rnd_v3_transfer import FIT_START, inputs, pooled_geometry
from uk_scada_harmonized import ASSETS


FAMILIES = ("Ridge", "HistGradientBoosting", "TemporalConvNet")
CHANNELS = (tuple(AIR), tuple(W80), tuple(hcols("q_selected")))
SEEDS = (73, 101)
EPOCHS = 14
BATCH = 512
HGB = dict(loss="absolute_error", max_iter=120, max_leaf_nodes=31, min_samples_leaf=30,
           l2_regularization=10.0, learning_rate=.075, early_stopping=False, random_state=73)
READOUTS = ("direct", "anchored")


def configure_worker():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def fit_mask(frame, cutoff, target, held=None):
    valid = frame.end_time.lt(cutoff).to_numpy() & np.isfinite(frame[target].to_numpy())
    if target == "window_max":
        valid &= frame.past_peak_complete.to_numpy()
    if held is not None:
        valid &= frame.asset.ne(held).to_numpy() & frame.origin.ge(FIT_START).to_numpy()
    if not valid.any():
        raise ValueError("Empty historical training set")
    return valid


def prior_scaling(train, test):
    """Use finite moments of training rows only; absent features map to zero."""
    train, test = (np.asarray(a, dtype=np.float64) for a in (train, test))
    finite = np.isfinite(train)
    count = finite.sum(axis=0).clip(min=1)
    mean = np.where(finite, train, 0.).sum(axis=0) / count
    centered = np.where(finite, train - mean, 0.)
    scale = np.sqrt(np.square(centered).sum(axis=0) / count).clip(min=1e-5)
    prepared = [(centered / scale).clip(-8, 8), np.where(np.isfinite(test), (test - mean) / scale, 0.).clip(-8, 8)]
    return tuple(x.astype("float32", copy=False) for x in prepared)


def forcing(frame):
    return np.stack([frame[list(names)].to_numpy(dtype="float32") for names in CHANNELS], axis=1)


class SequenceHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.first = nn.Conv1d(3, 12, 5, padding=2)
        self.second = nn.Conv1d(12, 12, 3, dilation=3, padding=3)
        self.pool = nn.AdaptiveAvgPool1d(6)
        self.context = nn.Sequential(nn.Linear(width, 48), nn.SiLU(), nn.Linear(48, 32), nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(104, 40), nn.SiLU(), nn.Linear(40, 1))

    def forward(self, x, path):
        z = torch.nn.functional.silu(self.first(path))
        z = self.pool(z + torch.nn.functional.silu(self.second(z))).flatten(start_dim=1)
        return self.readout(torch.cat([self.context(x), z], dim=1)).flatten()


def train_sequence(x, path, y):
    x, path = torch.from_numpy(x), torch.from_numpy(path)
    median = float(np.median(y))
    scale = max(float(np.std(y)), 1.)
    y = torch.from_numpy(((y - median) / scale).astype("float32"))
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        head = SequenceHead(x.shape[1])
        optimizer = torch.optim.AdamW(head.parameters(), lr=.0025, weight_decay=.008)
        for epoch in range(EPOCHS):
            for part in torch.randperm(len(y), generator=generator).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = torch.nn.functional.l1_loss(head(x[part], path[part]), y[part])
                loss.backward()
                optimizer.step()
        models.append(head.eval())

    @torch.inference_mode()
    def predict(test_x, test_path):
        a, b = torch.from_numpy(test_x), torch.from_numpy(test_path)
        values = [head(a, b).numpy() for head in models]
        return median + scale * np.mean(values, axis=0)

    return predict


def predict_pair(frame, target, x, sequence, direct, anchor, train, test, meta):
    actual, initial = (frame[col].to_numpy() for col in (target, "T0"))
    bounds = np.quantile((actual - initial)[train], [.002, .998]) + [-4., 4.]
    x0, x1 = x[train], x[test]
    a0, a1 = prior_scaling(x0, x1)
    p0, p1 = prior_scaling(sequence[train], sequence[test])
    predictions, timings = [], []
    for family in FAMILIES:
        rows = frame.loc[test, KEY + ["W0"]].reset_index(drop=True)
        rows["actual"] = actual[test]
        rows["target"] = target
        rows["family"] = family
        rows["scope"] = meta["scope"]
        for name, base in zip(READOUTS, (direct, anchor)):
            y = (actual - base)[train]
            start = time.perf_counter()
            if family == "Ridge":
                model = Ridge(alpha=64.).fit(a0, y)
                predict = lambda: model.predict(a1)
            elif family == "HistGradientBoosting":
                model = HistGradientBoostingRegressor(**HGB).fit(x0, y)
                predict = lambda: model.predict(x1)
            else:
                model = train_sequence(a0, p0, y)
                predict = lambda: model(a1, p1)
            fit_seconds = time.perf_counter() - start
            point = predict()
            latency = []
            for _ in range(5):
                start = time.perf_counter()
                predict()
                latency.append(1000 * (time.perf_counter() - start) / len(point))
            rows[name] = (base[test] + point).clip(initial[test] + bounds[0], initial[test] + bounds[1])
            timings.append(dict(meta, target=target, family=family, branch=name,
                                latest_fit_end=frame.loc[train, "end_time"].max(), first_issue=frame.loc[test, "origin"].min(),
                                training_rows=int(train.sum()), forecasts=int(test.sum()), fit_seconds=fit_seconds,
                                predict_ms_per_forecast=float(np.median(latency)),
                                held_labels_fitted=int(frame.loc[train, "asset"].eq(meta["held_asset"]).sum())))
        predictions.append(rows)
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(timings)


@lru_cache(maxsize=3)
def frozen_keys():
    return panels()


def align_test(data, reference):
    lookup = pd.MultiIndex.from_frame(reference[KEY])
    test = pd.MultiIndex.from_frame(data[KEY]).isin(lookup)
    if test.sum() != len(reference):
        raise ValueError("A blocked test fold lost or duplicated an issue")
    return test


def within_farm(farm, quarter):
    data, _, designs, *_ = prepare(FROZEN, farm)
    panel, _ = frozen_keys()
    quarter = pd.Period(quarter, freq="Q")
    cutoff = quarter.start_time
    sequence = forcing(data)
    results = []
    for target, design in designs.items():
        ref = panel.loc[panel.farm.eq(farm) & panel.target.eq(target) & panel.origin.dt.to_period("Q").eq(quarter)]
        test = align_test(data, ref)
        x, direct, _, _ = design["direct_plain"]
        anchor = design["scenario_plain"][1]
        meta = dict(scope="within", farm=farm, held_asset="", cutoff=cutoff, fit_threads=1)
        results.append(predict_pair(data, target, x, sequence, direct, anchor, fit_mask(data, cutoff, target), test, meta))
    return tuple(pd.concat(x, ignore_index=True) for x in zip(*results))


def held_turbine(farm, held):
    data, base, blocks, history, wind, heat, fan, shuffled, store, legacy = inputs(FROZEN, farm)
    context, point, distribution, _, _ = pooled_geometry(data, history, wind, heat, fan, shuffled, store, legacy, held)
    x = np.column_stack([base, blocks, context, distribution]).astype("float32")
    anchor = .5 * (point + distribution[:, 1])
    direct, sequence = data.T0.to_numpy(), forcing(data)
    _, transfer = frozen_keys()
    held_panel = transfer[transfer.asset.eq(held)]
    results = []
    for year in sorted(held_panel.origin.dt.year.unique()):
        cutoff = pd.Timestamp(int(year), 1, 1)
        ref = held_panel.loc[held_panel.origin.dt.year.eq(year)]
        test = align_test(data, ref)
        meta = dict(scope="transfer", farm=farm, held_asset=held, cutoff=cutoff, fit_threads=1)
        results.append(predict_pair(data, "endpoint", x, sequence, direct, anchor,
                                    fit_mask(data, cutoff, "endpoint", held), test, meta))
    return tuple(pd.concat(x, ignore_index=True) for x in zip(*results))


def run_fold(scope, farm, group, prediction, timing):
    with threadpool_limits(limits=1):
        data, times = within_farm(farm, group) if scope == "within" else held_turbine(farm, group)
    save_table(times, timing)
    save_table(data, prediction)


def attach_frozen(computed, main, transfer):
    series = []
    for scope, data in (("within", main), ("transfer", transfer)):
        rows = data[CASE + ["actual", "direct_plain", "scenario_plain"]].copy()
        wind = computed.loc[computed.scope.eq(scope) & computed.family.eq(FAMILIES[0]), CASE + ["W0"]]
        rows = rows.merge(wind, on=CASE, validate="one_to_one")
        rows = rows.rename(columns={"direct_plain": "direct", "scenario_plain": "anchored"})
        series.append(rows.assign(scope=scope, family="LightGBM"))
    scored = pd.concat([computed, *series], ignore_index=True)
    nonlinear = scored[scored.family.isin(["HistGradientBoosting", "TemporalConvNet", "LightGBM"])]
    keys = ["scope", *CASE]
    if nonlinear.groupby(keys, sort=False).size().ne(3).any():
        raise ValueError("The fixed median ensemble requires all three nonlinear models")
    combined = nonlinear.groupby(keys, sort=False)[["actual", "W0", *READOUTS]].median().reset_index()
    scored = pd.concat([scored, combined.assign(family="Nonlinear median ensemble")], ignore_index=True)
    for (scope, family), values in scored.groupby(["scope", "family"]):
        exact_match(main if scope == "within" else transfer, values, CASE)
    if not np.isfinite(scored[[*READOUTS, "actual"]]).all().all():
        raise ValueError("Missing forecast or target")
    return scored.sort_values(["scope", *CASE, "family"])


def run(output, workers):
    snapshot = init(output)
    key = digest((sha256(Path(__file__)) + sha256(FROZEN / "verification.json") + sha256(snapshot)).encode("ascii"))
    temp = output / ("_model_folds_" + key.hexdigest()[:12])
    temp.mkdir(exist_ok=True)
    main, transfer = panels()
    schedule = [("within", farm, str(q)) for farm, block in main.groupby("farm")
                for q in sorted(block.origin.dt.to_period("Q").unique(), reverse=True)]
    schedule.extend(("transfer", farm, held) for farm, members in ASSETS.items() for held in members)
    parts = [(*job, temp / ("_".join(job) + ".parquet"), temp / ("_".join(job) + "_time.csv")) for job in schedule]
    pending = [entry for entry in parts if not all(path.exists() for path in entry[-2:])]
    completed = len(parts) - len(pending)
    print(f"Matched readout jobs: {completed}/{len(parts)} saved", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=configure_worker) as pool:
        futures = [pool.submit(run_fold, *entry) for entry in pending]
        for fut in as_completed(futures):
            fut.result()
            completed += 1
            if completed % 5 == 0 or completed == len(parts):
                print(f"Matched readout jobs: {completed}/{len(parts)} saved", flush=True)
    combined = attach_frozen(pd.concat([pd.read_parquet(pred) for *_, pred, _ in parts], ignore_index=True), main, transfer)
    times = pd.concat([pd.read_csv(runtime, keep_default_na=False) for *_, runtime in parts], ignore_index=True)
    paths = [table(output, "model_predictions.parquet", combined), table(output, "readout_folds_and_timing.csv", times)]
    dependencies = ("uk_rnd_v3_readout_parallel.py", "uk_rnd_v3_transfer.py", "uk_rnd_v3_readouts.py")
    record(output, "models", paths, [Path(__file__).name, *dependencies], design=dict(
        ridge_alpha=64, hgb=HGB, temporal_seeds=SEEDS, epochs=EPOCHS, batch_size=BATCH, workers=workers,
        clock="12 UTC, exact locked common issue/target cases",
        fits="Expanding quarterly within-farm and annual held-turbine fits. All labels must mature before cutoff.",
        scope="Held unit allowed issue-time local measurements and current service. All its target labels excluded.",
        predictors="Same issued features and scenario summaries in each matched pair. Temporal CNN additionally reshapes ordered ambient, hub wind and heat features.",
        support="Shared prior 0.2 to 99.8 percent support of temperature change expanded by 4 degC on each side.",
        ensemble="Fixed median across the three nonlinear families, separately for direct and anchored. No trained ensemble weights.",
        timing="Single-threaded model fit and median of five warm batched prediction timings, normalized by issue count. Excludes feature assembly and upstream weather/current services.",
    ))
    for *_, pred, runtime in parts:
        pred.unlink()
        runtime.unlink()
    if not any(temp.iterdir()):
        temp.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()
    run(args.output, args.workers)
