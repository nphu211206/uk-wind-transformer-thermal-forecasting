"""Extend held-turbine tests to a dense endpoint head and paired peak heads."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from uk_pub_q2_common import CASE, FROZEN, KEY, OUTPUT, V2, exact_match, panels, record, table
from uk_pub_q2_models import BATCH, EPOCHS, HGB, READOUTS, SEEDS, configure_worker, fit_mask, forcing, prior_scaling
from uk_pub_q2_stats import attach_thresholds, model_scores
from uk_rnd_diagnostics import thermal_path
from uk_rnd_physics import AIR
from uk_rnd_v2_thermal import from_stats
from uk_rnd_v3_common import LEGACY_PARAMS, array
from uk_rnd_v3_states import init_modes, state_path
from uk_rnd_v3_transfer import FIT_START, inputs, pooled_geometry


MODELS = {"endpoint": ("Dense neural head",), "window_max": ("Ridge", "HistGradientBoosting")}


def peak_panel(main, endpoint):
    peaks = main.loc[main.target.eq("window_max"), CASE + ["actual"]]
    result = endpoint[KEY].merge(peaks, on=KEY, validate="one_to_one")
    if result.empty:
        raise ValueError("No complete held-turbine maximum cases")
    return result.sort_values(KEY, ignore_index=True)


def add_peak_labels(data, farm):
    columns = KEY + ["window_max", "past_peak_complete"]
    peak = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet", columns=columns,
                           filters=[("origin", ">=", FIT_START)])
    exact_match(data, peak, KEY, label=None)
    return data.merge(peak, how="left", on=KEY, validate="one_to_one")


def pooled_peak(data, history, wind, heat, fan, store, legacy, held):
    """Propagate static cooling for each issued draw with source-only parameters."""
    source = legacy.loc[legacy.farm.eq(data.farm.iloc[0]) & legacy.asset.ne(held)]
    old_params = source[LEGACY_PARAMS].median().to_numpy()
    t0, air = data.T0.to_numpy(), array(data, "air_local")
    old = thermal_path(old_params, t0, data[AIR].to_numpy(), array(data, "q_selected") * 1e6).max(axis=1)
    point, distribution = np.empty(len(data)), np.empty((len(data), 4))
    for period, positions in data.groupby(data.origin.dt.to_period("Q"), sort=True).indices.items():
        cfg, params, _ = from_stats(store, period, "free_two", exclude=held)
        mode = init_modes(cfg, params, t0[positions], history[positions])
        args = (cfg, params, mode, air[positions], wind[positions])
        point[positions] = state_path(*args, heat[positions]).sum(axis=-1).max(axis=-1)
        maxima = state_path(*args, fan[positions]).sum(axis=-1).max(axis=-1)
        distribution[positions, :3] = np.quantile(maxima, [.1, .5, .9], axis=1).T
        distribution[positions, 3] = maxima.mean(axis=1)
    return .5 * (old + point), distribution


def dense_forecast(train, test, response):
    a, b = prior_scaling(train, test)
    a, b = torch.from_numpy(a), torch.from_numpy(b)
    center, scale = float(np.median(response)), max(float(np.std(response)), 1.)
    y = torch.from_numpy(((response - center) / scale).astype("float32"))
    values = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        net = nn.Sequential(nn.Linear(a.shape[1], 40), nn.SiLU(), nn.Linear(40, 24),
                            nn.SiLU(), nn.Linear(24, 1))
        optimizer = torch.optim.AdamW(net.parameters(), lr=.0025, weight_decay=.008)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(y), generator=order).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.l1_loss(net(a[batch]).flatten(), y[batch])
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            values.append(net.eval()(b).flatten().numpy())
    return center + scale * np.mean(values, axis=0)


def prediction(family, train, test, response):
    if family == "Dense neural head":
        return dense_forecast(train, test, response)
    if family == "HistGradientBoosting":
        return HistGradientBoostingRegressor(**HGB).fit(train, response).predict(test)
    a, b = prior_scaling(train, test)
    return Ridge(alpha=64.).fit(a, response).predict(b)


def train_pair(data, target, x, anchor, fit, use, held, cutoff, sources):
    initial = data.T0.to_numpy()
    actual = data[target].to_numpy()
    limits = np.quantile((actual - initial)[fit], [.002, .998]) + [-4, 4]
    rows, folds = [], []
    for family in MODELS[target]:
        out = data.loc[use, KEY + ["W0", "end_time"]].reset_index(drop=True)
        out = out.assign(scope="transfer", target=target, family=family, actual=actual[use],
                         issue_temperature=initial[use], raw_anchor=anchor[use])
        for name, base in zip(READOUTS, (initial, anchor)):
            start = perf_counter()
            delta = prediction(family, x[fit], x[use], (actual - base)[fit])
            out[name] = (base[use] + delta).clip(initial[use] + limits[0], initial[use] + limits[1])
            folds.append(dict(farm=data.farm.iloc[0], held_asset=held, family=family, branch=name, target=target,
                              cutoff=cutoff, latest_fit_end=data.loc[fit, "end_time"].max(),
                              first_issue=data.loc[use, "origin"].min(), cases=int(use.sum()), fit_rows=int(fit.sum()),
                              held_labels_fitted=int(data.loc[fit, "asset"].eq(held).sum()),
                              source_assets=",".join(sorted(data.loc[fit, "asset"].unique())),
                              thermal_source_assets=",".join(sources), fit_and_predict_s=perf_counter()-start))
        rows.append(out)
    return rows, folds


def held_one(farm, held, endpoint, peak):
    started = perf_counter()
    with threadpool_limits(limits=1):
        args = inputs(FROZEN, farm)
        data, base, blocks, history, wind, heat, fan, shuffled, store, legacy = args
        context, point, dist, _, audits = pooled_geometry(data, history, wind, heat, fan, shuffled, store, legacy, held)
        sources = sorted(set(store["assets"]) - {held})
        assert all(held not in row["source_assets"].split(",") and
                   row["max_train_end_utc"] < row["fit_cutoff_utc"] <= row["first_issue_utc"] for row in audits)
        data = add_peak_labels(data, farm)
        point_max, dist_max = pooled_peak(data, history, wind, heat, fan, store, legacy, held)
        head_inputs = {
            "endpoint": (endpoint, .5 * (point + dist[:, 1]), [context, dist, forcing(data).reshape(len(data), -1)]),
            "window_max": (peak, .5 * (point_max + dist_max[:, 1]), [context, dist, point_max, dist_max]),
        }
        rows, folds, thresholds = [], [], []
        for target, (panel, anchor, features) in head_inputs.items():
            if panel.empty:
                continue
            x = np.column_stack([base, blocks, *features]).astype("float32")
            years = sorted(panel.origin.dt.year.unique())
            prior = fit_mask(data, pd.Timestamp(int(years[0]), 1, 1), target, held)
            labels = data.loc[prior, target]
            thresholds.append(dict(scope="transfer", farm=farm, target=target, held_asset=held,
                                   trained_labels=len(labels), cutoff=pd.Timestamp(int(years[0]), 1, 1),
                                   p90=labels.quantile(.90), p95=labels.quantile(.95), hot_threshold=labels.quantile(.90)))
            for year in years:
                cutoff = pd.Timestamp(int(year), 1, 1)
                ref = panel.loc[panel.origin.dt.year.eq(year)]
                score_keys = pd.MultiIndex.from_frame(ref[KEY])
                use = pd.MultiIndex.from_frame(data[KEY]).isin(score_keys)
                exact_match(ref, data.loc[use, KEY + [target]].rename(columns={target: "actual"}), KEY)
                fit = fit_mask(data, cutoff, target, held)
                preds, log = train_pair(data, target, x, anchor, fit, use, held, cutoff, sources)
                rows.extend(preds)
                folds.extend(log)
    print(f"Held extension {held}: {len(endpoint)} endpoints, {len(peak)} maxima, {perf_counter()-started:.1f}s", flush=True)
    return pd.concat(rows, ignore_index=True), folds, thresholds


def run(output, workers):
    main, endpoint = panels()
    peaks = peak_panel(main, endpoint)
    jobs = [(farm, held, ep, peaks[peaks.asset.eq(held)]) for (farm, held), ep in endpoint.groupby(["farm", "asset"])]
    with ProcessPoolExecutor(max_workers=workers, initializer=configure_worker) as pool:
        results = list(pool.map(held_one, *zip(*jobs)))
    pred = pd.concat([x for x, _, _ in results], ignore_index=True).sort_values([*CASE, "family"])
    folds = pd.DataFrame([row for _, rows, _ in results for row in rows])
    thresholds = pd.DataFrame([row for _, _, rows in results for row in rows])
    score, dm = model_scores(attach_thresholds(pred, thresholds))
    names = ("held_extension_predictions.parquet", "held_extension_folds.csv", "held_extension_tails.csv",
             "held_extension_scores.csv", "held_extension_dm.csv")
    paths = [table(output, name, values) for name, values in zip(names, (pred, folds, thresholds, score, dm))]
    record(output, "held_extension", paths, [Path(__file__).name, "uk_pub_q2_models.py", "uk_pub_q2_stats.py",
                                              "uk_rnd_v3_transfer.py", "uk_rnd_v3_states.py", "uk_rnd_v2_thermal.py"],
           parents=("models", "statistics"), design=dict(
               peak="Exact intersection of strict endpoint keys and frozen common window maxima.",
               endpoint="Exact frozen held endpoints. Dense head flattens the already issued sequences.",
               thermal="Legacy median and quarterly pooled coefficients exclude the held turbine.",
               neural="Two 14-epoch seeds with the same absolute loss and optimizer as the temporal comparison.",
               peak_heads="Fixed Ridge and histogram-boosting settings from the principal benchmark.",
               inference="Exploratory extension. Holm corrections are within the extension, by loss and lag."
           ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.output, args.workers)
