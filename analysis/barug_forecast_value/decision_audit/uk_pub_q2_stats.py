"""Calendar-based paired inference, conditional scores and publication tables."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from uk_pub_q2_common import CASE, FROZEN, KEY, LABELS, OUTPUT, SOURCE, V2, exact_match, panels, record, table
from uk_rnd_v2_common import TEST, day_mean, metric_summary, monthly_mean, point_summary
from uk_rnd_v3_readouts import frames
from uk_scada_harmonized import ASSETS


HAC = (14, 28)
HOLDOUT = pd.Timestamp("2024-01-01")
METHODS = {
    "raw_ordered": "Uncalibrated quantiles",
    "risk_ordered": "Risk-group CQR",
    "guard_ordered": "Upper-tail guard",
    "raw_scenario": "Uncalibrated scenario quantiles",
    "risk_scenario": "Scenario risk-group CQR",
    "guard_scenario": "Scenario upper-tail guard",
    "feedback_scenario": "Feedback upper-tail guard",
}


def monthly_score(frame, loss):
    return monthly_mean(day_mean(frame, np.asarray(loss))) if len(frame) else np.nan


def dm_calendar(daily, lag):
    """DM normal test for a month-weighted loss differential and actual calendar lags."""
    if len(daily) <= 2 * lag + 1:
        return np.nan, np.nan
    s = daily.sort_index()
    grid = pd.date_range(s.index[0], s.index[-1], freq="D")
    months = s.index.to_period("M")
    counts = pd.Series(months).value_counts()
    weights = 1 / (len(counts) * counts.reindex(months).to_numpy())
    mean = float(weights @ s.to_numpy())
    z = pd.Series(len(grid) * weights * (s.to_numpy() - mean), index=s.index)
    values = z.reindex(grid, fill_value=0.).to_numpy()
    total = len(values)
    variance = values @ values / total
    for shift in range(1, lag + 1):
        variance += 2 * (1 - shift / (lag + 1)) * (values[shift:] @ values[:-shift]) / total
    if variance <= 1e-15:
        return (0., 1.) if abs(mean) < 1e-10 else (np.nan, np.nan)
    statistic = float(mean * np.sqrt(total / variance))
    return statistic, float(2 * norm.sf(abs(statistic)))


def holm(values):
    p = np.asarray(values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    selected = np.flatnonzero(np.isfinite(p))
    sorted_p = selected[np.argsort(p[selected], kind="stable")]
    rank = np.arange(len(sorted_p), 0, -1)
    adjusted[sorted_p] = np.minimum(1., np.maximum.accumulate(p[sorted_p] * rank))
    return adjusted


def train_thresholds(main, transfer):
    rows = []
    for farm in ASSETS:
        d = frames(FROZEN, farm)
        for target in ("endpoint", "window_max"):
            train = d.end_time.lt(TEST) & d[target].notna()
            if target == "window_max":
                train &= d.past_peak_complete
            high = main.loc[main.farm.eq(farm) & main.target.eq(target), "hot_threshold_C"].dropna().unique()
            if len(high) != 1:
                raise ValueError("Expected one frozen hot threshold per farm and target")
            rows.append(dict(scope="within", farm=farm, target=target, held_asset="", cutoff=TEST,
                             trained_labels=int(train.sum()), p90=d.loc[train, target].quantile(.90),
                             p95=d.loc[train, target].quantile(.95), hot_threshold=float(high[0])))
        for asset, sub in transfer[transfer.farm.eq(farm)].groupby("asset"):
            cut = pd.Timestamp(sub.origin.dt.year.min(), 1, 1)
            train = d.asset.ne(asset) & d.origin.ge("2022-01-01") & d.end_time.lt(cut) & d.endpoint.notna()
            history = d.loc[train, "endpoint"]
            rows.append(dict(scope="transfer", farm=farm, target="endpoint", held_asset=asset, cutoff=cut,
                             trained_labels=len(history), p90=history.quantile(.90), p95=history.quantile(.95),
                             hot_threshold=history.quantile(.90)))
    return pd.DataFrame(rows)


def attach_thresholds(model, thresholds):
    labels = model.asset.where(model.scope.eq("transfer"), "")
    return model.assign(held_asset=labels).merge(thresholds, on=["farm", "scope", "target", "held_asset"],
                                                validate="many_to_one")


def strata(d):
    return {
        "all": d, "2022 to 2023": d[d.origin.lt(HOLDOUT)], "2024 onward": d[d.origin.ge(HOLDOUT)],
        "pretest P90": d[d.actual.ge(d.p90)], "pretest P95": d[d.actual.ge(d.p95)],
        "frozen hot tail": d[d.actual.ge(d.hot_threshold)],
    }


def model_scores(model):
    result, tests = [], []
    for (scope, farm, target, family), scored in model.groupby(["scope", "farm", "target", "family"]):
        ids = dict(scope=scope, farm=farm, target=target, family=family)
        for tag, d in strata(scored).items():
            if d.empty:
                continue
            e0, e1 = (d[name].to_numpy() - d.actual.to_numpy() for name in ("direct", "anchored"))
            stats = point_summary(d, d.actual, d.direct, d.anchored)
            result.append(dict(ids, stratum=tag, **stats,
                               rmse_direct=np.sqrt(monthly_score(d, e0 ** 2)),
                               rmse_anchored=np.sqrt(monthly_score(d, e1 ** 2)),
                               bias_direct=monthly_score(d, e0), bias_anchored=monthly_score(d, e1)))
            if tag != "all":
                continue
            for loss, errors in [("absolute", np.abs(e0) - np.abs(e1)), ("squared", e0 ** 2 - e1 ** 2)]:
                daily = day_mean(d, errors)
                for lag in HAC:
                    statistic, pvalue = dm_calendar(daily, lag)
                    tests.append(dict(ids, loss=loss, hac_days=lag, issue_days=len(daily),
                                      effect=monthly_mean(daily), dm_statistic=statistic, p_value=pvalue))
    restrictions = pd.DataFrame(tests)
    restrictions["p_holm"] = restrictions.groupby(["scope", "loss", "hac_days"]).p_value.transform(holm)
    return pd.DataFrame(result), restrictions


def ensemble_scores(model):
    result = []
    for (scope, farm, target), d in model.groupby(["scope", "farm", "target"]):
        expected = d[d.family.eq("Nonlinear median ensemble")][CASE + ["actual", "direct", "anchored"]]
        for name in ("LightGBM", "HistGradientBoosting", "TemporalConvNet"):
            ref = d[d.family.eq(name)][CASE + ["actual", "direct", "anchored"]]
            exact_match(ref, expected, CASE)
            joined = ref.merge(expected.drop(columns="actual"), on=CASE, validate="one_to_one", suffixes=("_one", "_ensemble"))
            for branch in ("direct", "anchored"):
                result.append(dict(scope=scope, farm=farm, target=target, branch=branch, member=name,
                                   **point_summary(joined, joined.actual, joined[branch + "_one"],
                                                   joined[branch + "_ensemble"])))
    return pd.DataFrame(result)


def pinball(actual, forecast, tau):
    diff = np.asarray(actual) - np.asarray(forecast)
    return np.maximum(tau * diff, (tau - 1) * diff)


def interval_losses(actual, lo, hi, alpha=.10):
    actual, lo, hi = map(np.asarray, (actual, lo, hi))
    if np.any(lo > hi):
        raise ValueError("Interval endpoints crossed")
    below, above = np.maximum(lo - actual, 0.), np.maximum(actual - hi, 0.)
    return {"covered": (below + above == 0).astype(float), "upper_miss": (above > 0).astype(float), "width": hi - lo,
            "winkler": hi - lo + 2 / alpha * (above + below),
            "pinball_05": pinball(actual, lo, .05), "pinball_95": pinball(actual, hi, .95)}


def interval_inputs(output, main, thresholds):
    old = pd.read_parquet(V2 / "interval_daily.parquet").query("common").copy()
    v2_names = {"raw": "raw_ordered", "cqr_risk": "risk_ordered", "cqr_hot_guard": "guard_ordered"}
    lohi = ("lower", "upper")
    old = old.rename(columns={f"{a}_{side}": f"{b}_{side}" for a, b in v2_names.items() for side in lohi})
    new_names = {"raw": "raw_scenario", "scenario_risk": "risk_scenario", "scenario_guard": "guard_scenario",
                 "feedback_guard": "feedback_scenario"}
    new = pd.read_parquet(FROZEN / "interval_daily.parquet")
    fields = [*CASE, "actual", *(f"{a}_{side}" for a in new_names for side in lohi)]
    new = new[fields].rename(columns={f"{a}_{side}": f"{b}_{side}" for a, b in new_names.items() for side in lohi})
    exact_match(main, old, CASE)
    exact_match(main[main.target.eq("endpoint")], new, CASE)
    all_cases = old.merge(new.drop(columns="actual"), on=CASE, how="left", validate="one_to_one")
    all_cases["scope"] = "within"
    return attach_thresholds(all_cases, thresholds)


def interval_scores(data):
    scores, paired = [], []
    for (farm, target), all_cases in data.groupby(["farm", "target"]):
        names = list(METHODS) if target == "endpoint" else list(METHODS)[:3]
        cols = [f"{name}_{side}" for side in ("lower", "upper") for name in names]
        keep = np.isfinite(all_cases[cols]).all(axis=1) & all_cases.v1_flat_radius.notna()
        d = all_cases.loc[keep].copy()
        d["season"] = d.origin.dt.month.map({m: ("DJF", "MAM", "JJA", "SON")[(m % 12) // 3] for m in range(1, 13)})
        groups = [("all", d), ("frozen hot tail", d[d.actual.ge(d.hot_threshold)]),
                  ("pretest P95", d[d.actual.ge(d.p95)]), ("wind < 5 m/s", d[d.W0.lt(5)]),
                  ("wind 5 to < 10 m/s", d[d.W0.ge(5) & d.W0.lt(10)]), ("wind >= 10 m/s", d[d.W0.ge(10)])]
        groups.extend((season, x) for season, x in d.groupby("season"))
        contrasts = [("raw_ordered", "risk_ordered"), ("risk_ordered", "guard_ordered")]
        if target == "endpoint":
            contrasts += [("raw_scenario", "risk_scenario"), ("risk_ordered", "risk_scenario"),
                          ("guard_ordered", "guard_scenario"), ("guard_scenario", "feedback_scenario")]
        for stratum, sub in groups:
            if sub.empty:
                continue
            loss = {name: interval_losses(sub.actual, sub[f"{name}_lower"], sub[f"{name}_upper"]) for name in names}
            ids = dict(farm=farm, target=target, stratum=stratum)
            for name, values in loss.items():
                scores.append(dict(ids, method=METHODS[name], pairs=len(sub), issue_days=sub.origin.nunique(),
                                   **{k: monthly_score(sub, val) for k, val in values.items()}))
            if stratum in ("all", "frozen hot tail"):
                for a, b in contrasts:
                    for score in ("winkler", "width", "covered", "upper_miss"):
                        x, y = loss[a][score], loss[b][score]
                        ordinary = metric_summary(sub, x, y) if score != "covered" else metric_summary(sub, 1-x, 1-y)
                        paired.append(dict(ids, reference_method=METHODS[a], candidate_method=METHODS[b],
                                           score="miscoverage" if score == "covered" else score, **ordinary))
    return pd.DataFrame(scores), pd.DataFrame(paired)


def mechanism_tables():
    peak = pd.read_csv(FROZEN / "max_estimand_scores.csv")
    peak = peak[peak.cohort.eq("all") & peak.candidate_model.eq("coherent_mean")
                & peak.reference_model.isin(["v2_point", "equal_mean_point"])].copy()
    peak["reference_model"] = peak.reference_model.map(
        {"v2_point": "Selected point RC", "equal_mean_point": "Max of mean path"})
    peak["candidate_model"] = "Mean of scenario maxima"
    attribution = pd.read_csv(FROZEN / "forcing_attribution_scores.csv").query("cohort == 'all'").copy()
    attribution["factor"] = attribution.factor.map({
        "wind_level": "Wind level", "wind_phase": "Constant wind shift", "wind_shape": "Wind shape",
        "electrical_proxy": "Observed electrical load", "remaining_heat": "Residual heat",
    })
    ramp = pd.read_csv(V2 / "trajectory_scores.csv").query("cohort == 'all' and metric == 'six_hour_ramp'").copy()
    ramp["candidate_model"] = "Thermal residual trajectory"
    ramp["reference_model"] = ramp.reference_model.map(
        {"hold": "Persistence", "v1_raw_physics_ramp": "Uncalibrated RC trajectory",
         "trajectory_direct_ramp": "Direct trajectory"})
    if ramp.reference_model.isna().any() or attribution.factor.isna().any():
        raise ValueError("Missing scientific display label")
    return peak, attribution, ramp


def external_tables():
    root = SOURCE / "results"
    meps = pd.read_csv(root / "meps_cycle_all_clocks_windings.csv").query("metric == 'thermal_gain'").copy()
    if len(meps) != 18 or meps.duplicated(["cycle", "clock", "target"]).any():
        raise ValueError("Barug sensitivity grid does not have its 18 unique cells")
    switching = pd.read_csv(root / "frozen_step_summary.csv").query("clock == 'Europe/Oslo'").copy()
    edp = pd.read_csv(root / "edp_phase_daily.csv.gz", parse_dates=["origin"]).dropna(subset=["current_learned"])
    dates = edp.groupby("origin").asset.nunique()
    coincident = edp.loc[edp.origin.isin(dates[dates.eq(edp.asset.nunique())].index)].copy()
    rows = []
    for asset, d in coincident.groupby("asset"):
        rows.append(dict(asset=asset, matched_dates=d.origin.nunique(),
                         current_MAE_reduction_A=monthly_score(d, d.current_day - d.current_learned),
                         phase_temperature_MAE_reduction_C=monthly_score(
                             d, (d.thermal_day - d.actual_C).abs() - (d.thermal_learned - d.actual_C).abs())))
    contrasts = pd.DataFrame(rows)
    archived = pd.read_csv(root / "edp_common_dates.csv").query("baseline == 'day'").sort_values("asset")
    np.testing.assert_allclose(contrasts.iloc[:, 1:], archived[["n", "current_A", "thermal_C"]], rtol=0, atol=1e-10)
    return meps, switching, contrasts


def run(output):
    main, transfer = panels()
    threshold = train_thresholds(main, transfer)
    model = attach_thresholds(pd.read_parquet(output / "tables" / "model_predictions.parquet"), threshold)
    summary, dm = model_scores(model)
    intervals, interval_contrasts = interval_scores(interval_inputs(output, main, threshold))
    times = pd.read_csv(output / "tables" / "readout_folds_and_timing.csv")
    latency = times.groupby(["scope", "family", "branch"]).agg(
        folds=("fit_seconds", "size"), median_fit_s=("fit_seconds", "median"),
        p90_fit_s=("fit_seconds", lambda x: x.quantile(.90)),
        median_inference_ms=("predict_ms_per_forecast", "median"),
        p90_inference_ms=("predict_ms_per_forecast", lambda x: x.quantile(.90))).reset_index()
    peak, attr, ramps = mechanism_tables()
    barug, switching, edp = external_tables()
    named = {"model_family_scores.csv": summary, "diebold_mariano_hac.csv": dm,
             "pretest_tail_thresholds.csv": threshold, "ensemble_contrasts.csv": ensemble_scores(model),
             "interval_conditional_scores.csv": intervals, "interval_paired_scores.csv": interval_contrasts,
             "cpu_runtime_summary.csv": latency, "peak_aggregation.csv": peak, "forcing_attribution.csv": attr,
             "six_hour_ramps.csv": ramps, "barug_meps_robustness.csv": barug,
             "barug_switching.csv": switching, "edp_phase_boundary.csv": edp}
    paths = [table(output, name, data) for name, data in named.items()]
    external = [SOURCE / "results" / name for name in ("meps_cycle_all_clocks_windings.csv", "frozen_step_summary.csv",
                                                        "edp_phase_daily.csv.gz", "edp_common_dates.csv")]
    record(output, "statistics", paths, [Path(__file__).name, "uk_rnd_v2_common.py", "uk_rnd_diagnostics.py"],
           parents=("models",), inputs=external, design=dict(
               point="Exact farm-paired keys. Equal months, equal available dates within months, equal turbines within each date.",
               bootstrap="Locked calendar-block code, disjoint 14 and 28 day date blocks, 4000 replicates.",
               dm="Calendar-indexed Bartlett HAC with maximum lags 14 or 28 days. Absolute and squared losses. Holm within scope, loss and lag.",
               tails="Fixed observed-temperature percentiles from pretest labels. Transfer thresholds omit the held unit.",
               intervals="Exact paired eligible cases. Endpoint includes both interval pipelines. Window max has the ordered-path pipeline.",
               pinball="Pinball at nominal lower and upper quantiles. Guard intervals assessed as decisions using the same scores.",
           ))
    print(f"Scored {len(summary)} paired family rows and {len(dm)} HAC tests", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
