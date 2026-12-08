"""Evaluate coherent physics readouts with all held-turbine targets excluded."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from uk_rnd_diagnostics import thermal_path
from uk_rnd_physics import AIR, RICH
from uk_rnd_v2_common import HOLDOUT, point_summary
from uk_rnd_v2_thermal import from_stats
from uk_rnd_v3_common import (KEY, LEGACY_PARAMS, OUTPUT, REBUILT, V2, array, exact_match, hcols,
                              record_stage, save_table)
from uk_rnd_v3_forcing import shuffled
from uk_rnd_v3_readouts import common_features, fit_head
from uk_rnd_v3_states import (KNOTS, endpoint_delta, history_inputs, init_modes, load_forecasts,
                              recentered_draws, state_path)
from uk_scada_harmonized import ASSETS


START = pd.Timestamp("2023-01-01")
FIT_START = pd.Timestamp("2022-01-01")
CONFIG = (110, 23, 38, .061, 10.)
TRANSFER_HEADS = ("direct_plain", "point_tail", "direct_tail", "scenario_plain",
                  "scenario_tail", "shuffled_tail")


@lru_cache(maxsize=1)
def inputs(output, farm):
    selected = list(dict.fromkeys([*KEY, "end_time", "endpoint", *RICH, *hcols("q_selected"), *hcols("air_local")]))
    data = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet", columns=selected,
                           filters=[("origin", ">=", FIT_START)])
    data = data.sort_values(["origin", "asset"]).reset_index(drop=True)
    frame, wind, heat = load_forecasts(output, farm, data)
    caps = pd.read_csv(output / "forcing_folds.csv", parse_dates=["fit_cutoff_utc"])
    cap = caps.loc[caps.farm.eq(farm)].set_index("fit_cutoff_utc").forecast_cap_A2_per_million
    cap = cap.reindex(data.origin.dt.to_period("Q").dt.start_time).to_numpy()
    point_w, point_q = (array(frame, k) for k in ("wind_issued", "q_moment_blend"))
    wind, heat = recentered_draws(wind, heat, point_w, point_q, cap)
    _, scramble = shuffled(wind, heat)
    base = common_features(data, transfer=True)
    blocks = np.column_stack([x.reshape(-1, 4, 6).mean(axis=2) for x in
                              (point_q, point_w, array(frame, "q_energy"))]).astype("float32")
    history = history_inputs(data, farm)
    with np.load(V2 / f"thermal_stats_{farm}.npz", allow_pickle=False) as source:
        store = dict(source)
    legacy = pd.read_csv(REBUILT / "rc_2021_coefficients.csv")
    return data, base, blocks, history, point_w, point_q, heat, scramble, store, legacy


def pooled_geometry(d, history, wind, heat, fan, scrambled_fan, store, legacy, held):
    """Use disjoint temperature-label inventories for every thermal fit."""
    era = d.origin.dt.to_period("Q")
    t0, old_air, air = d.T0.to_numpy(), d[AIR].to_numpy(), array(d, "air_local")
    q_old = array(d, "q_selected")
    names = set(store["assets"]) - {held}
    farm = d.farm.iloc[0]
    eligible = legacy.loc[legacy.farm.eq(farm) & legacy.asset.ne(held)]
    if set(eligible.asset) != names:
        raise ValueError("Pooled thermal source-turbine inventories differ")
    old_params = eligible[LEGACY_PARAMS].median().to_numpy()
    old = thermal_path(old_params, t0, old_air, q_old * 1e6)[:, -1]
    p = np.empty((len(d), len(KNOTS) * 3 + 4), dtype="float32")
    plain, distributions, shuffled_distributions = np.empty(len(d)), np.empty((len(d), 4)), np.empty((len(d), 4))
    audits = []
    for period in sorted(era.unique()):
        cut = period.start_time
        use = era.eq(period).to_numpy()
        for i, variant in enumerate(("free_two", "wind_two")):
            config, params, loss = from_stats(store, period, variant, exclude=held)
            mode = init_modes(config, params, t0[use], history[use])
            states = state_path(config, params, mode, air[use], wind[use], heat[use])
            values = states.sum(axis=-1)
            look = np.asarray(KNOTS) - 1
            p[use, i * len(KNOTS):(i + 1) * len(KNOTS)] = values[:, look]
            if variant == "free_two":
                plain[use] = .5 * (old[use] + values[:, -1])
                p[use, 2 * len(KNOTS):3 * len(KNOTS)] = states[:, look, -1]
                p[use, -4:] = np.column_stack([mode[:, 0] - t0[use] / 2,
                                              np.tile(params[1:], (use.sum(), 1))])
                for target, samples in ((distributions, fan), (shuffled_distributions, scrambled_fan)):
                    difference = endpoint_delta(config, params, samples[use] - heat[use, None, :])
                    z = values[:, -1, None] + difference
                    target[use] = np.column_stack([np.quantile(z, [.1, .5, .9], axis=1).T, z.mean(axis=1)])
            prior = store["quarter"] < str(period)
            finite = store["assets"] != held
            active = store["count"][finite, config].sum(axis=(0, 2)) > 0
            last_quarter = max(store["quarter"][prior & active].tolist())
            latest = pd.Period(last_quarter, freq="Q").end_time.floor("h")
            audits.append(dict(farm=farm, held_asset=held, fit_cutoff_utc=cut, max_train_end_utc=latest,
                               first_issue_utc=d.loc[use, "origin"].min(), structure=variant, config=config,
                               source_assets=",".join(sorted(names)), ambient_gain=params[1], loss=loss))
    return np.column_stack([p, old, plain]), plain, distributions, shuffled_distributions, audits


def transfer_one(output, farm, held):
    started = perf_counter()
    with threadpool_limits(limits=1):
        d, base, blocks, history, wind, heat, fan, scrambled, store, legacy = inputs(output, farm)
        common, point, coherent, shuffled_fan, audits = pooled_geometry(
            d, history, wind, heat, fan, scrambled, store, legacy, held)
        x = np.column_stack([base, blocks, common, coherent]).astype("float32")
        ctl = np.column_stack([base, blocks, common, shuffled_fan]).astype("float32")
        anchor = .5 * (point + coherent[:, 1])
        shuffle = .5 * (point + shuffled_fan[:, 1])
        source = d.asset.ne(held).to_numpy()
        y = d.endpoint.to_numpy()
        eligible = ~source & np.isfinite(y) & d.origin.ge(START).to_numpy()
        t0 = d.T0.to_numpy()
        designs = {
            "direct_plain": (x, t0, False),
            "point_tail": (x, point, True),
            "direct_tail": (x, t0, True),
            "scenario_plain": (x, anchor, False),
            "scenario_tail": (x, anchor, True),
            "shuffled_tail": (ctl, shuffle, True),
        }
        logs, rows = [], []
        for year in sorted(d.loc[eligible, "origin"].dt.year.unique()):
            cut = pd.Timestamp(int(year), 1, 1)
            fit = source & d.end_time.lt(cut).to_numpy() & np.isfinite(y)
            use = eligible & d.origin.dt.year.eq(year).to_numpy()
            out = d.loc[use, [*KEY, "end_time", "endpoint"]].rename(columns={"endpoint": "actual"}).copy()
            for key, (design, level, tail) in designs.items():
                out[key] = fit_head(d, design, y, level, fit, use, cut, weighted=tail, config=CONFIG)
            out["pooled_point"] = point[use]
            out["pooled_scenario"] = anchor[use]
            logs.append(dict(farm=farm, held_asset=held, fit_cutoff_utc=cut, max_train_end_utc=d.loc[fit, "end_time"].max(),
                             first_issue_utc=out.origin.min(), train_cases=int(fit.sum()), cases=len(out),
                             source_assets=",".join(sorted(d.loc[fit, "asset"].unique())),
                             held_turbine_fit_rows=int((fit & ~source).sum())))
            rows.append(out)
    print(f"V3 transfer {farm}/{held}: {sum(map(len, rows)):,} issues in {perf_counter()-started:.1f}s", flush=True)
    return pd.concat(rows, ignore_index=True), logs, audits


def scores(d):
    tests = [("direct_plain", "scenario_plain"), ("scenario_plain", "scenario_tail"), ("direct_tail", "scenario_tail"),
             ("point_tail", "scenario_tail"), ("shuffled_tail", "scenario_tail"), ("pooled_point", "pooled_scenario")]
    tests += [(old, new) for old in ("v2_exp_physical", "v2_exp_matched")
              for new in ("direct_tail", "scenario_tail", "scenario_plain")]
    rows = []
    for farm, all_data in d.groupby("farm"):
        for tag, sub in [("all", all_data), ("2023", all_data[all_data.origin.lt(HOLDOUT)]),
                         ("2024_onward", all_data[all_data.origin.ge(HOLDOUT)])]:
            for a, b in tests:
                rows.append(dict(farm=farm, cohort=tag, reference_model=a, candidate_model=b,
                                 **point_summary(sub, sub.actual, sub[a], sub[b])))
    return pd.DataFrame(rows)


def run(output, workers):
    ref = pd.read_parquet(V2 / "transfer_daily.parquet", columns=[*KEY, "actual", "exp_matched", "exp_physical"])
    ref = ref.rename(columns={"exp_matched": "v2_exp_matched", "exp_physical": "v2_exp_physical"})
    results = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(transfer_one, output, farm, held) for farm in ASSETS for held in ASSETS[farm]]
        for job in as_completed(jobs):
            results.append(job.result())
    data = pd.concat([d for d, _, _ in results], ignore_index=True)
    exact_match(ref, data, KEY)
    data = data.merge(ref.drop(columns="actual"), on=KEY, validate="one_to_one").sort_values(KEY)
    files = [save_table(data, output / "transfer_daily.parquet"), save_table(scores(data), output / "transfer_scores.csv"),
             save_table(pd.DataFrame(row for _, f, _ in results for row in f).sort_values(["farm", "held_asset", "fit_cutoff_utc"]),
                        output / "transfer_folds.csv"),
             save_table(pd.DataFrame(row for _, _, f in results for row in f).sort_values(["farm", "held_asset", "fit_cutoff_utc", "structure"]),
                        output / "transfer_thermal_folds.csv")]
    record_stage(output, "transfer", files, [__file__, "uk_rnd_v3_forcing.py", "uk_rnd_v3_states.py",
                                             "uk_rnd_v3_readouts.py", "uk_rnd_v2_thermal.py"],
                 ("forcing",),
                 dict(cohort="Exact v2 held-turbine endpoint cases.",
                      source="Annual expanding source heads and quarterly expanding source thermal statistics. "
                             "No held-turbine temperature label enters either fit. Local past temperatures and current are available.",
                      scenarios="Same v3 joint heating draws, with static two-mode analytic endpoint propagation. "
                                "The separate wind-state deterministic path is common to all heads.",
                      match="Matched direct uses the same physical and scenario predictors, weights, and model budget."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args()
    run(a.output, a.workers)
