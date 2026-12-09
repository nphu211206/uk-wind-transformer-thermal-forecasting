"""Score fixed exceedance alarms from issued forecasts on common endpoint keys."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from uk_pub_q2_common import CASE, FROZEN, KEY, OUTPUT, V2, exact_match, panels, record, table
from uk_pub_q2_stats import interval_losses


INTERVALS = {"raw": "Raw quantiles", "scenario_risk": "Risk-group CQR", "scenario_guard": "Scenario upper-tail guard"}
POLICIES = {"persistence": "Persistence", "direct": "Direct LightGBM", "anchored": "Anchored LightGBM",
            **{k+"_upper": v for k, v in INTERVALS.items()}}
WIND_LABELS = ("<5", "5 to <10", "10 to <15", ">=15")
TEMP_LABELS = ("Below P90", "P90 to <P95", "P95 and above")
RATIOS = (2, 5, 10)


def case_panel(output):
    main, _ = panels()
    asof = "last_observation_end_utc"
    endpoint = main.loc[main.target.eq("endpoint"), CASE + ["actual", asof, "end_time"]]
    prediction = pd.read_parquet(output / "tables/model_predictions.parquet", columns=CASE + ["actual", "direct", "anchored", "W0"],
                                 filters=[("scope", "=", "within"), ("target", "=", "endpoint"), ("family", "=", "LightGBM")])
    interval_cols = [f"{method}_{bound}" for method in INTERVALS for bound in ("lower", "upper")]
    intervals = pd.read_parquet(FROZEN / "interval_daily.parquet", columns=CASE + ["actual", *interval_cols])
    exact_match(endpoint, prediction, CASE)
    exact_match(endpoint, intervals, CASE)
    observed = []
    for farm in sorted(endpoint.farm.unique()):
        old = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet", columns=KEY + [asof, "T0"])
        observed.append(old.rename(columns={"T0": "persistence"}))
    d = (endpoint.merge(pd.concat(observed), on=KEY+[asof], validate="one_to_one")
         .merge(prediction.drop(columns="actual"), on=CASE, validate="one_to_one")
         .merge(intervals.drop(columns="actual"), on=CASE, validate="one_to_one"))
    exact_match(endpoint, d, CASE)
    cut = pd.read_csv(output / "tables/pretest_tail_thresholds.csv", parse_dates=["cutoff"])
    cut = cut.query("scope == 'within' and target == 'endpoint'")[["farm", "cutoff", "p90", "p95"]]
    d = d.merge(cut, on="farm", validate="many_to_one")
    assert d[asof].le(d.origin).all() and d.cutoff.le(d.origin).all()
    assert d.p90.le(d.p95).all() and (d.end_time-d.origin).eq(pd.Timedelta(hours=24)).all()
    fields = ["actual", "p90", "p95", "W0", "persistence", "direct", "anchored", *interval_cols]
    d = d.loc[np.isfinite(d[fields]).all(axis=1)].copy()
    if set(d.farm) != set(endpoint.farm):
        raise ValueError("A farm has no common alarm case")
    return d.sort_values(CASE, ignore_index=True)


def alarm_metrics(event, alert):
    tp, fp = int(np.sum(alert & event)), int(np.sum(alert & ~event))
    fn, tn = int(np.sum(~alert & event)), int(np.sum(~alert & ~event))
    n = tp + fn + fp + tn

    def ratio(a, b):
        return a / b if b else np.nan

    return dict(pairs=n, events=tp+fn, alerts=tp+fp, hit=tp, miss=fn, false_alarm=fp, correct_negative=tn,
                recall=ratio(tp, tp+fn), precision=ratio(tp, tp+fp), false_alarm_rate=ratio(fp, fp+tn),
                f1=ratio(2*tp, 2*tp+fp+fn), csi=ratio(tp, tp+fp+fn),
                **{f"regret_{r}": ratio(100*(fp+r*fn), n) for r in RATIOS})


def alarm_scores(panel):
    rows = []
    for farm, d in panel.groupby("farm"):
        for threshold in ("p90", "p95"):
            level = d[threshold].item() if len(d) == 1 else d[threshold].unique().item()
            event = d.actual.ge(level).to_numpy()
            options = {name: d[key].ge(level).to_numpy() for key, name in POLICIES.items()}
            options.update({"Never alert": np.zeros(len(d), dtype=bool), "Always alert": np.ones(len(d), dtype=bool)})
            for name, alert in options.items():
                rows.append(dict(farm=farm, threshold=threshold.upper(), level=level, policy=name,
                                 issue_days=d.origin.nunique(), **alarm_metrics(event, alert)))
    return pd.DataFrame(rows)


def alarm_cost_contrasts(panel):
    """Paired cost differences with temporal clustering and equal weight per case."""
    rows = []
    epoch = pd.Timestamp("2020-12-28")
    for farm, cases in panel.groupby("farm"):
        dates = (cases.origin.dt.normalize() - epoch).dt.days
        for threshold in ("p90", "p95"):
            level = cases[threshold]
            event = cases.actual.ge(level)
            raw = cases.raw_upper.ge(level)
            for key in ("scenario_risk", "scenario_guard"):
                candidate = cases[key + "_upper"].ge(level)
                extra_false = (candidate & ~event).astype(int) - (raw & ~event)
                extra_miss = (~candidate & event).astype(int) - (~raw & event)
                for ratio in RATIOS:
                    delta = extra_false + ratio * extra_miss
                    result = dict(farm=farm, threshold=threshold.upper(), miss_cost=ratio, policy=INTERVALS[key],
                                  pairs=len(cases), issue_days=dates.nunique(), difference=100 * delta.mean())
                    for block in (14, 28):
                        totals = delta.groupby(dates // block).agg(["sum", "size"])
                        if len(totals) < 2:
                            lo, hi = np.nan, np.nan
                        else:
                            rng = np.random.default_rng(1623 + block)
                            draw = rng.integers(len(totals), size=(4000, len(totals)))
                            sample = 100 * totals["sum"].to_numpy()[draw].sum(axis=1) / totals["size"].to_numpy()[draw].sum(axis=1)
                            lo, hi = np.quantile(sample, [.025, .975])
                        result.update({f"blocks{block}": len(totals), f"lo{block}": lo, f"hi{block}": hi})
                    rows.append(result)
    return pd.DataFrame(rows)


def coverage_scores(panel):
    rows = []
    wind_group = pd.cut(panel.W0, [-np.inf, 5, 10, 15, np.inf], right=False, labels=WIND_LABELS)
    temp_group = np.select([panel.actual.lt(panel.p90), panel.actual.lt(panel.p95)], TEMP_LABELS[:2], default=TEMP_LABELS[2])
    for farm, d in panel.assign(wind_group=wind_group, temp_group=temp_group).groupby("farm"):
        for wind in ("All wind", *WIND_LABELS):
            span = d if wind == "All wind" else d.loc[d.wind_group.eq(wind)]
            for temp in ("All temperatures", *TEMP_LABELS):
                cases = span if temp == "All temperatures" else span.loc[span.temp_group.eq(temp)]
                for key, method in INTERVALS.items():
                    losses = interval_losses(cases.actual, cases[key + "_lower"], cases[key + "_upper"])
                    scores = {k: float(np.mean(losses[k])) if len(cases) else np.nan
                              for k in ("covered", "upper_miss", "width", "winkler")}
                    rows.append(dict(farm=farm, wind=wind, temperature=temp, method=method,
                                     pairs=len(cases), issue_days=cases.origin.nunique(), **scores))
    return pd.DataFrame(rows)


def run(output):
    panel = case_panel(output)
    paths = [table(output, "excursion_cases.parquet", panel), table(output, "excursion_alarm_scores.csv", alarm_scores(panel)),
             table(output, "excursion_interval_strata.csv", coverage_scores(panel)),
             table(output, "excursion_alarm_cost_contrasts.csv", alarm_cost_contrasts(panel))]
    record(output, "alarms", paths, [Path(__file__).name, "uk_pub_q2_stats.py"], parents=("models", "statistics"),
           design=dict(estimand="Hour 24 case-level fixed alarms at each farm's frozen pretest P90 and P95. Thresholded held-out predictions are never refit.",
                       costs="Cost per 100 paired cases above perfect classification, in false-alarm cost units. Miss-to-false-alarm ratios 2, 5 and 10.",
                       contrasts="Candidate minus raw upper-bound cost per 100 cases on identical endpoints. Pointwise percentile intervals use 4000 paired resamples of 14- or 28-day calendar blocks from 2020-12-28.",
                       strata="Use wind available at issue. Temperature strata are retrospective evaluation groups. Show empty cells and denominators."))
    print(f"Excursion audit: {len(panel):,} common endpoints across {panel.farm.nunique()} farms", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=OUTPUT)
    run(ap.parse_args().output)
