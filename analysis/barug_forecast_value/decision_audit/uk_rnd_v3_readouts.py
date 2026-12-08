"""Matched direct and stable physics readouts with a tail-weighting factorial."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from uk_rnd_physics import RICH
from uk_rnd_v2_common import HOLDOUT, day_mean, metric_summary, model, monthly_mean, point_summary, predict
from uk_rnd_v3_common import (CASE, KEY, OUTPUT, TARGETS, V2, common_panel, exact_match, hcols,
                              record_stage, save_table)
from uk_rnd_v3_states import KNOTS
from uk_scada_harmonized import END_YEAR


CONFIG = (135, 31, 31, .06, 10.)
START = pd.Timestamp("2021-10-01")
INTENSITY = 1.25
LOWER = .90
READOUTS = ("scalar_rc", "direct_plain", "point_plain", "scenario_plain", "direct_tail",
            "scenario_tail", "shuffled_tail", "recent_tail")


def common_features(frame, transfer=False):
    local = [name for name in RICH if not transfer or name != "asset_idx"]
    return frame[local + hcols("q_selected")].to_numpy(dtype="float32")


def geometry_features(data):
    return data[[*(f"{kind}_at{hour:02d}" for kind in ("static", "wind", "heated", "slow") for hour in KNOTS),
                 "mode_fast_initial", "ambient_gain", "fast_tau", "slow_tau", "wind_gamma",
                 *(f"{kind}_block_{block}" for kind in ("energy", "moment", "wind") for block in range(1, 5))]
                ].to_numpy(dtype="float32")


def fan_features(d, prefix, target):
    return d[[f"{prefix}_{tag}_{target}" for tag in ("p10", "p50", "p90", "mean")]].to_numpy(dtype="float32")


def fit_head(frame, x, y, base, train, use, cut, weighted=False, half_life=None, threads=1,
             config=CONFIG, category=None, objective="regression_l1", alpha=None, gap=False):
    fit = train & np.isfinite(y)
    if fit.sum() < 60:
        raise ValueError("Insufficient historical labels for readout")
    observed = y[fit]
    weights = 1 + INTENSITY * (observed >= np.quantile(observed, LOWER)) if weighted else np.ones(len(observed))
    if half_life is not None:
        age = (cut - frame.loc[fit, "end_time"]).dt.days.to_numpy()
        weights *= .25 + .75 * np.exp2(-age / half_life)
    fitted = model(config, objective, alpha=alpha, threads=threads).fit(
        x[fit], (y - base)[fit], sample_weight=weights, categorical_feature=category or "auto")
    estimate = base[use] + predict(fitted, x[use])
    # Apply the same learned output support to every head, independent of its anchor.
    level = np.zeros(len(frame)) if gap else frame.T0.to_numpy()
    lo, hi = np.quantile((y - level)[fit], [.002, .998]) + np.array([-4., 4.])
    return np.clip(estimate, level[use] + lo, level[use] + hi)


def weighted_median(values, weights):
    i = np.argsort(values, kind="stable")
    cdf = np.cumsum(weights[i])
    return values[i[np.searchsorted(cdf, cdf[-1] * .5)]]


def offset_calibration(d, pred, y, level, allowed=None):
    """Estimate a bounded OOF correction using recently matured issue-date errors."""
    err = y - pred
    allowed = np.ones(len(d), dtype=bool) if allowed is None else allowed
    valid = np.isfinite(err) & allowed & np.isfinite(level)
    result = pred.copy()
    period = d.origin.dt.to_period("M")
    logs = []
    for month in sorted(period.unique()):
        t = month.start_time
        use = period.eq(month).to_numpy()
        train = valid & (d.end_time.lt(t) & d.origin.ge(t - pd.Timedelta(days=210))).to_numpy()
        dates = d.loc[train, "origin"]
        n_days = dates.nunique()
        if n_days < 45:
            continue
        counts = dates.groupby(dates).transform("size").to_numpy()
        weights = np.exp2(-(t - dates).dt.days.to_numpy() / 90.) / counts
        shift = weighted_median(err[train], weights)
        levels = np.digitize(level, np.quantile(level[train], [.35, .75]))
        for i in range(3):
            selected = levels[train] == i
            n = dates.iloc[np.flatnonzero(selected)].nunique()
            shift_local = weighted_median(err[train][selected], weights[selected]) if n >= 18 else shift
            pooled = (n * shift_local + 70 * shift) / (n + 70)
            adjustment = np.clip(pooled * n_days / (n_days + 45), -3., 3.)
            result[use & (levels == i)] += adjustment
            logs.append(dict(fit_cutoff_utc=t, max_train_end_utc=d.loc[train, "end_time"].max(),
                             first_issue_utc=d.loc[use, "origin"].min(), group=i, issue_dates=n_days,
                             adjustment_C=adjustment))
    return result, logs


def frames(output, farm):
    data = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet",
                           columns=list(dict.fromkeys([*KEY, "end_time", "nwp_init_utc", "last_observation_end_utc",
                                                       *RICH, *hcols("q_selected"), *TARGETS, "past_peak_complete"])))
    state = pd.read_parquet(output / f"state_features_{farm}.parquet")
    merged = data.merge(state, on=KEY, how="outer", validate="one_to_one", indicator=True)
    if not merged._merge.eq("both").all():
        raise ValueError("Missing thermal state features")
    return merged.drop(columns="_merge").sort_values(["origin", "asset"]).reset_index(drop=True)


def fit_farm(output, farm):
    then = perf_counter()
    d = frames(output, farm)
    cutoff = d.origin.dt.to_period("Q")
    score = d.origin.ge(START).to_numpy()
    local, geometry = common_features(d), geometry_features(d)
    pending = {}
    for target in TARGETS:
        v2 = d[f"v2_point_{target}"].to_numpy()
        joint = d[f"joint_anchor_{target}"].to_numpy()
        shuffle = d[f"shuffled_anchor_{target}"].to_numpy()
        common = np.column_stack([local, geometry, v2, d[f"v3_joint_{target}"], d[f"static_state_{target}"],
                                  d[f"wind_state_{target}"], d[f"projection_median_{target}"], d[f"projection_mean_{target}"],
                                  d[f"forecast_static_{target}"], d[f"forecast_wind_{target}"]])
        x = np.column_stack([common, fan_features(d, "coherent", target),
                             fan_features(d, "wind_coherent", target)])
        ctl = np.column_stack([common, fan_features(d, "shuffled", target),
                               fan_features(d, "wind_shuffled", target)])
        narrow = np.column_stack([local, v2])
        hold = d.T0.to_numpy()
        pending[target] = {
            "scalar_rc": (narrow, v2, False, None),
            "direct_plain": (x, hold, False, None),
            "point_plain": (x, d[f"v3_joint_{target}"].to_numpy(), False, None),
            "scenario_plain": (x, joint, False, None),
            "direct_tail": (x, hold, True, None),
            "scenario_tail": (x, joint, True, None),
            "shuffled_tail": (ctl, shuffle, True, None),
            "recent_tail": (x, joint, True, 210.),
        }
    first = RICH.index("asset_idx")
    logs, calibration, result = [], [], []
    forecasts = {target: {tag: np.full(len(d), np.nan) for tag in READOUTS} for target in TARGETS}
    excursion = np.full(len(d), np.nan)
    gap = np.maximum(0., d.window_max.to_numpy() - d.endpoint.to_numpy())
    gap_base = np.maximum(0, d.joint_anchor_window_max.to_numpy() - d.joint_anchor_endpoint.to_numpy())
    gap_x = np.column_stack([pending["window_max"]["scenario_tail"][0], d.joint_anchor_endpoint, gap_base])
    for quarter in sorted(cutoff[score].unique()):
        cut = quarter.start_time
        mature = d.end_time.lt(cut).to_numpy()
        use = cutoff.eq(quarter).to_numpy()
        for target in TARGETS:
            y = d[target].to_numpy()
            train = mature & np.isfinite(y)
            if target == "window_max":
                train = train & d.past_peak_complete.to_numpy()
            for tag, (x, base, weighted, half_life) in pending[target].items():
                forecasts[target][tag][use] = fit_head(d, x, y, base, train, use, cut, weighted,
                                                       half_life, category=[first])
            logs.append(dict(farm=farm, target=target, fit_cutoff_utc=cut, max_train_end_utc=d.loc[train, "end_time"].max(),
                             first_issue_utc=d.loc[use, "origin"].min(), train_cases=int(train.sum()), cases=int(use.sum())))
        gap_fit = mature & d.past_peak_complete.to_numpy()
        excursion[use] = np.maximum(0., fit_head(d, gap_x, gap, gap_base, gap_fit, use, cut, True,
                                                category=[first], gap=True))
    for target, fields in forecasts.items():
        y = d[target].to_numpy()
        name = "scenario_tail"
        calib, audit = offset_calibration(d, fields[name], y, d[f"joint_anchor_{target}"].to_numpy())
        fields["calibrated_tail"] = calib
        fields["linked_tail"] = fields[name] if target == "endpoint" else forecasts["endpoint"][name] + excursion
        out = d.loc[score, [*KEY, "end_time", "nwp_init_utc", "last_observation_end_utc", target]].copy()
        out = out.rename(columns={target: "actual"}).reset_index(drop=True)
        out["target"] = target
        result.append(pd.concat([out, pd.DataFrame({name: v[score] for name, v in fields.items()})], axis=1))
        calibration.extend(dict(farm=farm, target=target, **row) for row in audit)
    print(f"V3 readouts {farm}: fits completed in {perf_counter()-then:.1f}s", flush=True)
    return pd.concat(result, ignore_index=True), logs, calibration


def cohorts(d):
    return [("all", d), ("2022H2", d[d.origin.lt("2023-01-01")]), ("pre2024", d[d.origin.lt(HOLDOUT)]),
            ("2024_onward", d[d.origin.ge(HOLDOUT)]), ("hot_tail", d[d.actual.ge(d.hot_threshold_C)])]


def scores(data):
    pairs = [("direct_plain", "point_plain"), ("point_plain", "scenario_plain"),
             ("scalar_rc", "scenario_plain"), ("scenario_plain", "scenario_tail"),
             ("direct_tail", "scenario_tail"), ("shuffled_tail", "scenario_tail"),
             ("scenario_tail", "recent_tail"), ("scenario_tail", "calibrated_tail"),
             ("scenario_tail", "linked_tail")]
    pairs += [(a, b) for a in ("v2_physical", "v2_tail_weighted", "v2_matched_direct",
                               "v1_statistical_residual", "direct_early_train")
              for b in ("scenario_plain", "scenario_tail", "calibrated_tail", "recent_tail", "linked_tail")]
    rows = []
    for (farm, target), group in data.groupby(["farm", "target"]):
        for label, d in cohorts(group):
            for a, b in pairs:
                rows.append(dict(farm=farm, target=target, cohort=label, reference_model=a, candidate_model=b,
                                 bias_before=monthly_mean(day_mean(d, d[a] - d.actual)),
                                 bias_after=monthly_mean(day_mean(d, d[b] - d.actual)),
                                 **point_summary(d, d.actual, d[a], d[b])))
    return pd.DataFrame(rows)


def switch_attribution(common):
    rows = []
    for (farm, target), d in common.groupby(["farm", "target"]):
        errors = (d.v1_physical_residual - d.actual).abs() - (d.polished - d.actual).abs()
        for tag, chosen in d.groupby("readout_choice"):
            counts = d.index.isin(chosen.index)
            rows.append(dict(farm=farm, target=target, v2_policy_choice=tag, choice_cases=len(chosen),
                             **metric_summary(d, errors.where(counts, 0), np.zeros(len(d)))))
    return pd.DataFrame(rows)


def worker(output, farm):
    with threadpool_limits(limits=1):
        return fit_farm(output, farm)


def run(output, workers):
    common = common_panel()
    columns = ["physical", "tail_weighted", "matched_direct", "polished"]
    ref = common[[*CASE, "actual", "hot_threshold_C", *columns, "v1_statistical_residual", "direct_early_train"]]
    ref = ref.rename(columns={c: f"v2_{c}" for c in columns})
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(worker, output, farm) for farm in END_YEAR]
        results = [task.result() for task in tasks]
    daily = pd.concat([d for d, _, _ in results], ignore_index=True)
    d = ref.merge(daily.drop(columns="actual"), on=CASE, validate="one_to_one")
    exact_match(common, d, CASE)
    truth = daily[CASE + ["actual"]].merge(d[CASE], on=CASE, validate="one_to_one")
    exact_match(common, truth, CASE)
    files = [save_table(d.sort_values(CASE), output / "point_daily.parquet"),
             save_table(scores(d), output / "point_scores.csv"),
             save_table(switch_attribution(common), output / "v2_switch_attribution.csv"),
             save_table(pd.DataFrame(row for _, f, _ in results for row in f), output / "point_folds.csv"),
             save_table(pd.DataFrame(row for _, _, f in results for row in f), output / "offset_folds.csv")]
    record_stage(output, "readout", files, [__file__, "uk_rnd_v3_states.py", "uk_rnd_v2_common.py"], ("states",),
                 dict(cutoffs="Expanding quarterly heads with strictly matured target labels.",
                      controls="Matched direct uses identical issue variables, physics states and fan summaries. "
                               "Point-anchor ablation keeps the same information. Shuffled fan replaces coherent innovations.",
                      stability="Fixed readout factorial. No adaptive switch among linear variants. "
                                "Common train-only robust support bounds for all heads.",
                      tail="Weight past labels above the prior 90th percentile by 2.25.",
                      recency="Test a 210-day half-life and a separate mature OOF monthly signed-offset calibration.",
                      link="A jointly issued endpoint plus a nonnegative predicted excursion gives a consistent maximum."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.output, a.workers)
