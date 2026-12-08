"""Forecast heat moments and joint wind/heat trajectories from prior vintages."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from uk_rnd_v2_common import START, TEST, metric_summary, model, predict
from uk_rnd_v3_common import (KEY, LEADS, OUTPUT, V2, array, common_panel, hcols,
                              record_stage, save_table)
from uk_rnd_v3_inputs import LOCAL, PEER, lead_design, load_inputs
from uk_scada_harmonized import END_YEAR


DRAW_COUNT = 16
HOURLY = (125, 35, 100, .054, 12.)
BRIDGE = (88, 27, 112, .065, 10.)
BLOCK = (150, 27, 28, .055, 10.)
HEAT_METHODS = ("local_mean", "context_mean", "context_median", "energy", "bridge_mean",
                "bridge_median", "moment_blend")
KERNEL_DECAYS = (4., 12., 24.)
SHUFFLE = (np.arange(DRAW_COUNT)[:, None] + np.random.default_rng(73).permutation(len(LEADS))[None, :]) % DRAW_COUNT


def sectors(a):
    return a.reshape(len(a), 4, 6).mean(axis=2)


def scale_to_energy(path, block, cap):
    """Retain the lead shape as far as bounds permit and conserve each block's mean."""
    levels = block.clip(0, cap)
    shape = path.reshape(len(path), 4, 6)
    centered = shape - shape.mean(axis=-1, keepdims=True)
    low = levels / np.maximum(-centered.min(axis=-1), 1e-12)
    high = (cap - levels) / np.maximum(centered.max(axis=-1), 1e-12)
    scale = np.minimum(1., np.minimum(low, high))
    return (levels[:, :, None] + scale[:, :, None] * centered).reshape(path.shape)


def case_design(d):
    w = array(d, "w80")
    a = array(d, "air")
    return np.column_stack([sectors(w), sectors(a), w.max(axis=1), w.min(axis=1),
                            w.std(axis=1), (w >= 12).mean(axis=1), (w < 4).mean(axis=1),
                            d.wind_lag0 - d.gfs_issue_w80]).astype("float32")


def add_case_features(x, other):
    return np.dstack([x, np.broadcast_to(other[:, None, :], (*x.shape[:2], other.shape[1]))])


def block_design(d, farm, summary):
    local = d[LOCAL + PEER].to_numpy(dtype="float32")
    whole = np.column_stack([local, summary, *(sectors(array(d, "w80_" + other))
                                               for other in END_YEAR if other != farm)])
    return np.dstack([np.broadcast_to(whole[:, None, :], (len(d), 4, whole.shape[1])),
                      np.broadcast_to(np.arange(4), (len(d), 4))]).astype("float32")


def using(model_, x):
    return predict(model_, x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1])


def learn(d, x, y, mature, config, objective="regression", decay=365.):
    fit = mature[:, None] & np.isfinite(y)
    days = (d.origin[mature].max() - d.origin).dt.days.to_numpy().clip(0)
    w = np.broadcast_to((.25 + .75 * np.exp2(-days / decay))[:, None], y.shape)
    return model(config, objective, threads=2).fit(x[fit], y[fit], sample_weight=w[fit])


def donor_design(d, q, w):
    return np.column_stack([sectors(q), sectors(w), d[["wind_lag0", "Q1_lag0", "Q1_lag6",
                                                     "sin_doy", "cos_doy"]].to_numpy(),
                            d.wind_lag0.to_numpy() - d.gfs_issue_w80.to_numpy()])


def donor_indices(d, features, bank, use):
    """Retrieve at most one donor per prior issue date for each candidate library."""
    hold = np.flatnonzero(use)
    selections = np.full((len(hold), DRAW_COUNT), -1, dtype=int)
    if bank.sum() < DRAW_COUNT:
        return selections
    assets = d.asset.to_numpy()
    for asset in np.unique(assets[hold]):
        scope = assets[hold] == asset
        same = bank & (assets == asset)
        eligible = same if same.sum() >= 120 else bank
        donors = d.loc[eligible].drop_duplicates("origin").index.to_numpy()
        if len(donors) < DRAW_COUNT:
            continue
        library = features[donors]
        center, scale = library.mean(axis=0), np.maximum(library.std(axis=0), 1e-5)
        values = (features[hold[scope]] - center) / scale
        idx = cKDTree((library - center) / scale).query(values, k=DRAW_COUNT)[1]
        selections[scope] = donors[idx]
    return selections


def shuffled(wind, heat):
    hours = np.arange(heat.shape[2])[None, :]
    return wind[:, SHUFFLE, hours], heat[:, SHUFFLE, hours]


def build_draws(d, use, learned, bridge, w_forecast, q_direct, w_error, load_error, cap, cut):
    eligible = ((d.end_time.lt(cut) & d.origin.ge(cut - pd.Timedelta(days=730))).to_numpy()
                & np.isfinite(w_error).all(axis=1) & np.isfinite(load_error).all(axis=1))
    features = donor_design(d, q_direct, w_forecast)
    picks = donor_indices(d, features, eligible, use)
    counts = (picks >= 0).sum(axis=1)
    rows = np.flatnonzero(use)
    wd = np.empty((len(rows), DRAW_COUNT, 24), dtype="float32")
    qd = np.empty_like(wd)
    for a in range(0, len(rows), 96):
        take = slice(a, a + 96)
        donor = picks[take]
        keep = donor >= 0
        selected_rows = rows[take]
        innov = np.where(keep[:, :, None], w_error[donor], 0)
        heat_innov = np.where(keep[:, :, None], load_error[donor], 0)
        trial = (w_forecast[selected_rows, None, :] + innov).clip(0, 40)
        design = np.repeat(learned[selected_rows], DRAW_COUNT, axis=0)
        offset = len(LOCAL) + 3
        design[:, :, offset] = trial.reshape(-1, 24)
        design[:, :, offset + 1] = np.clip(trial, 3, 13).reshape(-1, 24) ** 3 / 13 ** 3
        q = using(bridge, design).reshape(trial.shape)
        wd[take] = trial
        qd[take] = (q + heat_innov).clip(0, cap)
    latest = d.loc[np.unique(picks[picks >= 0]), "end_time"].max()
    if pd.notna(latest) and latest >= cut:
        raise ValueError("A scenario donor was not mature at issue")
    return wd, qd, counts, latest


def score_paths(farm, common, old, truth, forecasts):
    d = common.loc[common.farm.eq(farm), KEY].drop_duplicates().merge(old, on=KEY, validate="one_to_one")
    d = d.merge(forecasts, on=KEY, validate="one_to_one").merge(truth, on=KEY, validate="one_to_one")
    q = array(d, "heat")
    w = array(d, "wind")
    complete = np.isfinite(q).all(axis=1) & np.isfinite(w).all(axis=1)
    d = d.loc[complete].reset_index(drop=True)
    q, w = q[complete], w[complete]
    c = array(d, "q_selected")
    rows = []
    for tag in HEAT_METHODS:
        v = array(d, "q_" + tag)
        weights = np.exp(-(24 - LEADS)[None, :] / np.asarray(KERNEL_DECAYS)[:, None])
        weights /= weights.sum(axis=1, keepdims=True)
        stats = [
            ("hourly_heat_mae", np.abs(c - q).mean(axis=1), np.abs(v - q).mean(axis=1)),
            ("day_heat_mae", np.abs((c - q).mean(axis=1)), np.abs((v - q).mean(axis=1))),
            ("day_heat_bias", (c - q).mean(axis=1), (v - q).mean(axis=1)),
            ("block_energy_mae", np.abs(sectors(c - q)).mean(axis=1), np.abs(sectors(v - q)).mean(axis=1)),
            ("memory_heat_mae", np.abs((c - q) @ weights.T).mean(axis=1),
             np.abs((v - q) @ weights.T).mean(axis=1)),
            ("peak_block_heat_mae", np.abs(sectors(c).max(axis=1) - sectors(q).max(axis=1)),
             np.abs(sectors(v).max(axis=1) - sectors(q).max(axis=1))),
        ]
        for metric, before, after in stats:
            rows.append(dict(farm=farm, metric=metric, reference_model="v2_selected", candidate_model=tag,
                             **metric_summary(d, before, after)))
    rows.append(dict(farm=farm, metric="hourly_wind_mae", reference_model="v2_calibrated", candidate_model="v3_wind",
                     **metric_summary(d, np.abs(array(d, "w_cal") - w).mean(axis=1),
                                      np.abs(array(d, "wind_issued") - w).mean(axis=1))))
    return rows


def run_farm(output, farm, common):
    started = perf_counter()
    d, realized = load_inputs(output, farm)
    q, w = (array(realized, name) for name in ("heat", "wind"))
    summary = case_design(d)
    local = add_case_features(lead_design(d, farm), summary)
    context = add_case_features(lead_design(d, farm, "both"), summary)
    bridge_train = lead_design(d, farm, "both", wind=w)
    bridge_issue = lead_design(d, farm, "both", wind=array(d, "w80"))
    block_x = block_design(d, farm, summary)
    q_blocks = sectors(q)
    starts = d.origin.ge(START).to_numpy()
    eras = d.origin.dt.to_period("Q")
    heating = {tag: np.full_like(q, np.nan) for tag in HEAT_METHODS}
    wforecast, werror, loaderror = [np.full_like(w, np.nan) for _ in range(3)]
    wind_draws = np.empty((len(d), DRAW_COUNT, 24), dtype="float32")
    heat_draws = np.empty_like(wind_draws)
    donor_count = np.zeros(len(d), dtype=int)
    traces = []
    for quarter in sorted(eras[starts].unique()):
        cut = quarter.start_time
        mature = d.end_time.lt(cut).to_numpy()
        use = eras.eq(quarter).to_numpy()
        cap = 1.1 * np.nanquantile(q[mature], .999)
        for tag, design, objective in [("local_mean", local, "regression"), ("context_mean", context, "regression"),
                                       ("context_median", context, "regression_l1")]:
            fit = learn(d, design, q, mature, HOURLY, objective)
            heating[tag][use] = using(fit, design[use]).clip(0, cap)
        w_fit = learn(d, context, w, mature, HOURLY)
        wforecast[use] = using(w_fit, context[use]).clip(0, 40)
        energy_fit = learn(d, block_x, q_blocks, mature, BLOCK)
        heating["energy"][use] = scale_to_energy(heating["context_mean"][use], using(energy_fit, block_x[use]), cap)
        bridge = learn(d, bridge_train, np.where(np.isfinite(w), q, np.nan), mature, BRIDGE, decay=245.)
        loaderror[use] = np.where(np.isfinite(w[use]), q[use] - using(bridge, bridge_train[use]), np.nan)
        werror[use] = w[use] - wforecast[use]
        wb, qb, counts, latest = build_draws(d, use, bridge_issue, bridge, wforecast, heating["energy"],
                                            werror, loaderror, cap, cut)
        wind_draws[use], heat_draws[use] = wb, qb
        donor_count[use] = counts
        heating["bridge_mean"][use] = qb.mean(axis=1)
        heating["bridge_median"][use] = np.median(qb, axis=1)
        heating["moment_blend"][use] = .5 * (heating["energy"][use] + heating["bridge_mean"][use])
        traces.append(dict(farm=farm, fit_cutoff_utc=cut, max_train_end_utc=d.loc[mature, "end_time"].max(),
                           first_issue_utc=d.loc[use, "origin"].min(), max_donor_end_utc=latest,
                           forecast_cases=int(use.sum()), mature_train_cases=int(mature.sum()),
                           donor_draws=int(counts.sum()), forecast_cap_A2_per_million=cap))
        if quarter.quarter == 4:
            print(f"V3 wind and heat {farm}: finished {quarter.year} in {perf_counter() - started:.1f}s", flush=True)
    archive = d.loc[starts, [*KEY, "end_time", "nwp_init_utc", "last_observation_end_utc"]].reset_index(drop=True)
    archive["ensemble_row"] = np.arange(len(archive))
    archive["donor_count"] = donor_count[starts]
    columns = {}
    for name, data in [("wind_issued", wforecast), *[("q_" + key, value) for key, value in heating.items()]]:
        columns.update(zip(hcols(name), data[starts].T))
    forecast = pd.concat([archive, pd.DataFrame(columns)], axis=1)
    files = [save_table(forecast, output / f"forcing_paths_{farm}.parquet")]
    path = output / f"forcing_draws_{farm}.npz"
    np.savez_compressed(path, wind=wind_draws[starts], heat=heat_draws[starts])
    files.append(path)
    old = pd.read_parquet(V2 / f"current_paths_{farm}.parquet", columns=[*KEY, *hcols("q_selected"), *hcols("w_cal")])
    return files, traces, score_paths(farm, common, old, realized, forecast)


def worker(output, farm, common):
    with threadpool_limits(limits=1):
        return run_farm(output, farm, common)


def run(output, workers):
    common = common_panel()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(worker, output, farm, common.loc[common.farm.eq(farm), KEY]) for farm in END_YEAR]
        result = [task.result() for task in tasks]
    files = [path for paths, _, _ in result for path in paths]
    for name, index in [("forcing_folds", 1), ("forcing_scores", 2)]:
        table = pd.DataFrame([row for r in result for row in r[index]])
        files.append(save_table(table, output / f"{name}.csv"))
    record_stage(output, "forcing", files, [__file__, "uk_rnd_v3_inputs.py", "uk_rnd_v2_common.py"],
                 ("inputs", "decomposition"),
                 dict(models=HEAT_METHODS, configs=[HOURLY, BRIDGE, BLOCK],
                      fitting="Quarters use only mature current and wind labels with soft recency weighting.",
                      projections="Four separately supervised six-hour heat moments. Bounded disaggregation preserves their energy.",
                      coherent=("Joint samples of wind forecast errors and conditional electrical heating errors. "
                                "Analog neighbors use only issue covariates and matured error trajectories. "
                                "Same hourly wind/heat marginals are used for the shuffled control."),
                      thermal_blend="Equal blend of projected heat energy path and ensemble conditional mean.",
                      donors=DRAW_COUNT, heat_units="Million A squared"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.output, a.workers)
