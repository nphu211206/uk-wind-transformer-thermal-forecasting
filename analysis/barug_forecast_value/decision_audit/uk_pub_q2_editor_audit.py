"""Reconcile transfer loss components and issue-time operational examples."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from uk_pub_q2_common import CASE, FROZEN, KEY, OUTPUT, V2, exact_match, panels, record, table
from uk_pub_q2_stats import monthly_score
from uk_rnd_v2_common import point_summary


PEAK_ESTIMATORS = ("equal_mean_point", "coherent_mean")


def persistence_controls(main):
    """Keep the original case keys and the timestamp of the latest allowed telemetry."""
    asof = "last_observation_end_utc"
    rows = []
    for farm, case in main.groupby("farm"):
        fields = [*KEY, asof, "T0", "T_past_peak24"]
        history = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet", columns=fields)
        d = case.merge(history, on=[*KEY, asof], validate="many_to_one")
        exact_match(case, d, CASE)
        assert d[asof].le(d.origin).all()
        for target, block in d.groupby("target"):
            baselines = {"Latest temperature": "T0"}
            if target == "window_max":
                baselines["Previous 24 h maximum"] = "T_past_peak24"
            for name, field in baselines.items():
                assert np.isfinite(block[field]).all()
                for branch, model in (("direct", "direct_plain"), ("anchored", "scenario_plain")):
                    rows.append(dict(farm=farm, target=target, baseline=name, branch=branch,
                                     **point_summary(block, block.actual, block[field], block[model])))
    return pd.DataFrame(rows)


def calibrate_peak(site, min_dates=90):
    """Fit one additive median residual per estimator and farm at each monthly cutoff."""
    assert site.farm.nunique() == 1
    assert np.isfinite(site[["actual", *PEAK_ESTIMATORS]]).all().all()
    rows, folds = [], []
    for period, block in site.groupby(site.origin.dt.to_period("M")):
        cutoff = period.start_time
        history = site.loc[site.origin.ge(cutoff - pd.Timedelta(days=365)) & site.end_time.lt(cutoff)]
        days = history.origin.nunique()
        if days < min_dates:
            continue
        offsets = {name: float((history.actual - history[name]).median()) for name in PEAK_ESTIMATORS}
        rows.append(block.assign(**{name + "_adjusted": block[name] + offset for name, offset in offsets.items()}))
        folds.append(dict(farm=site.farm.iloc[0], cutoff=cutoff, first_issue=block.origin.min(),
                          latest_fit_end=history.end_time.max(), fit_cases=len(history), fit_dates=days,
                          scored_cases=len(block), **{name + "_offset": offset for name, offset in offsets.items()}))
    if not folds:
        raise ValueError("No monthly fold with sufficient matured peak forecasts")
    return pd.concat(rows, ignore_index=True), pd.DataFrame(folds)


def peak_bias_controls(main):
    peaks = main.loc[main.target.eq("window_max"), CASE + ["actual", "end_time"]]
    frozen = pd.read_parquet(FROZEN / "max_estimand_daily.parquet", columns=CASE + ["actual", *PEAK_ESTIMATORS])
    exact_match(peaks, frozen, CASE)
    panel = peaks.merge(frozen.drop(columns="actual"), on=CASE, validate="one_to_one")
    assert (panel.end_time - panel.origin).eq(pd.Timedelta(days=1)).all()
    scores, logs = [], []
    for farm, site in panel.groupby("farm"):
        scored, folds = calibrate_peak(site)
        logs.append(folds)
        for adjustment, suffix in (("No correction", ""), ("Rolling median residual", "_adjusted")):
            ref, candidate = (scored[name + suffix] for name in PEAK_ESTIMATORS)
            scores.append(dict(farm=farm, adjustment=adjustment, first_issue=scored.origin.min(),
                               last_issue=scored.origin.max(), reference_bias=monthly_score(scored, ref-scored.actual),
                               candidate_bias=monthly_score(scored, candidate-scored.actual),
                               **point_summary(scored, scored.actual, ref, candidate)))
    return pd.DataFrame(scores), pd.concat(logs, ignore_index=True)


def loss_components(actual, direct, anchored):
    direct, anchored = np.asarray(direct) - actual, np.asarray(anchored) - actual
    shift = anchored - direct
    over = np.maximum(anchored, 0) - np.maximum(direct, 0)
    under = np.maximum(-anchored, 0) - np.maximum(-direct, 0)
    return over, under, shift, shift**2, 2*direct*shift


def diagnose_transfer(output):
    pred = pd.read_parquet(output / "tables/model_predictions.parquet")
    pred = pred.query("scope == 'transfer' and farm == 'penmanshiel' and family == 'TemporalConvNet'").copy()
    pool = pd.read_parquet(FROZEN / "transfer_daily.parquet", columns=KEY + ["actual", "pooled_scenario"])
    pool = pool.loc[pool.farm.eq("penmanshiel")]
    exact_match(pool, pred, KEY)
    pred = pred.merge(pool.drop(columns="actual"), on=KEY, validate="one_to_one")
    pred["year"] = pred.origin.dt.year
    pred["wind"] = pd.cut(pred.W0, [-np.inf, 5, 10, 15, np.inf], right=False,
                         labels=["< 5", "5 to < 10", "10 to < 15", ">= 15"])
    base = [("all", "All", pred)]
    for tag in ("year", "asset", "wind"):
        base += [(tag, str(key), group) for key, group in pred.groupby(tag, observed=True)]
    rows = []
    for group_name, name, d in base:
        over, under, shift, size, alignment = loss_components(d.actual, d.direct, d.anchored)
        metrics = point_summary(d, d.actual, d.direct, d.anchored)
        values = {key: monthly_score(d, val) for key, val in dict(
            direct_bias=d.direct-d.actual, anchor_bias=d.anchored-d.actual, raw_anchor_bias=d.pooled_scenario-d.actual,
            added_over=over, added_under=under, mean_shift=shift,
            squared_shift=size, residual_alignment=alignment).items()}
        np.testing.assert_allclose(values["added_over"]+values["added_under"], -metrics["gain"], atol=1e-10)
        rows.append(dict(group=group_name, stratum=name, **metrics, **values))
    return pd.DataFrame(rows)


def episode_rows(data, radius=7):
    """Deterministically illustrate each site's hottest eligible full date window."""
    candidates = []
    for _, group in data.groupby("asset"):
        group = group.sort_values("origin").reset_index(drop=True)
        if len(group) < 2*radius+1:
            continue
        span = group.origin.shift(-radius) - group.origin.shift(radius)
        eligible = group.loc[span.eq(pd.Timedelta(days=2*radius)) & group.guard_active]
        if not eligible.empty:
            i = eligible.actual.idxmax()
            candidates.append(group.iloc[i-radius:i+radius+1].assign(center_issue=group.origin.iloc[i]))
    if not candidates:
        raise ValueError("The audit needs a complete, calibrated example")
    return max(candidates, key=lambda block: block.actual.iloc[radius])


def operational_examples(output):
    main, _ = panels()
    main = main.loc[main.target.eq("endpoint"), CASE + ["actual", "end_time", "nwp_init_utc", "last_observation_end_utc"]]
    intervals = pd.read_parquet(FROZEN / "interval_daily.parquet")
    prediction = pd.read_parquet(output / "tables/model_predictions.parquet").query(
        "scope == 'within' and target == 'endpoint' and family == 'LightGBM'")
    exact_match(main, intervals, CASE)
    exact_match(main, prediction, CASE)
    columns = ["raw_lower", "raw_upper", "scenario_risk_lower", "scenario_risk_upper",
               "scenario_guard_lower", "scenario_guard_upper"]
    d = main.merge(intervals[CASE + columns], on=CASE, validate="one_to_one").merge(
        prediction[CASE + ["direct", "anchored"]], on=CASE, validate="one_to_one")
    d = d.loc[np.isfinite(d[columns]).all(axis=1)].copy()
    d["guard_active"] = d.scenario_guard_upper.ne(d.raw_upper) | d.scenario_guard_lower.ne(d.raw_lower)
    assert d.nwp_init_utc.dt.hour.eq(0).all()
    assert d.nwp_init_utc.lt(d.origin).all() and d.last_observation_end_utc.le(d.origin).all()
    assert (d.end_time - d.origin).eq(pd.Timedelta(hours=24)).all()
    return pd.concat([episode_rows(group) for _, group in d.groupby("farm")], ignore_index=True).sort_values(KEY)


def run(output):
    main, _ = panels()
    bias, bias_folds = peak_bias_controls(main)
    paths = [table(output, "penmanshiel_transfer_loss_components.csv", diagnose_transfer(output)),
             table(output, "hot_episode_forecasts.csv", operational_examples(output)),
             table(output, "point_persistence_controls.csv", persistence_controls(main)),
             table(output, "peak_bias_controls.csv", bias), table(output, "peak_bias_calibration_folds.csv", bias_folds)]
    record(output, "editor_audit", paths, [Path(__file__).name, "uk_pub_q2_stats.py"],
           parents=("models", "statistics"), design=dict(
               diagnosis="Paired endpoint losses reconstructed with the original equal-month score.",
               examples="Hottest observed endpoint with an active guard in a full 15-case date window at each farm. Retrospective illustration.",
               persistence="Repeat the last temperature or, for maxima, the past 24 hourly values known at issue. Exact frozen within-farm cases.",
               peak_bias="One median residual per estimator and site. Monthly fits use 365 days of issued cases with labels matured strictly before the cutoff and at least 90 distinct issue dates. Both raw and corrected contrasts use the same eligible keys."
           ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
