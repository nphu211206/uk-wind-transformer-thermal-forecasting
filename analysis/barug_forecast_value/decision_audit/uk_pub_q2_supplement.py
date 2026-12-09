"""Build paginated supplement tables from the locked publication CSVs."""

from dataclasses import dataclass

import pandas as pd

from uk_pub_q2_article import Table, count, data


GLOSSARY = (
    "K, P and T denote Kelmarsh, Penmanshiel and Hill of Towie. E is hour 24 and M is the "
    "maximum of hours 1 to 24. W denotes within-farm and H denotes held-turbine evaluation. "
    "D/A gives the matched direct and anchored values. Gain is direct minus anchored error "
    "unless the table specifies a different reference. CV and UM denote coverage and upper misses.",
    "Ridge, HGB, CNN, LGBM, Median and Dense denote the linear, histogram boosting, temporal "
    "convolution, LightGBM, nonlinear median and dense neural heads. Dense endpoint and held "
    "maximum results have a separate multiplicity family. The original contrasts and adjustment are retained.",
    "Ord and Sc denote the ordered-path and scenario interval pipelines. Raw uses the lower and "
    "upper quantile heads. Risk uses risk-grouped CQR. Guard adds upper-tail protection and "
    "Feedback adapts the upper correction with matured errors. Nominal central coverage is 90%.",
    "14d and 28d denote calendar block lengths for confidence intervals or maximum HAC lags for "
    "DM tests. Intervals are 95% and unadjusted. Holm p-values adjust the DM families stated in "
    "the manuscript. Temperatures and errors use degC unless indicated. Squared loss effects use degC squared. "
    "Numbers are rounded for display. The machine-readable tables retain working precision.",
)

FARMS = {"kelmarsh": "K", "penmanshiel": "P", "towie": "T"}
TARGETS = {"endpoint": "E", "window_max": "M"}
FAMILIES = {"Ridge": "Ridge", "HistGradientBoosting": "HGB", "TemporalConvNet": "CNN",
            "LightGBM": "LGBM", "Nonlinear median ensemble": "Median", "Dense neural head": "Dense"}
METHODS = {"Uncalibrated quantiles": "Ord raw", "Risk-group CQR": "Ord risk",
           "Upper-tail guard": "Ord guard", "Uncalibrated scenario quantiles": "Sc raw",
           "Scenario risk-group CQR": "Sc risk", "Scenario upper-tail guard": "Sc guard",
           "Feedback upper-tail guard": "Sc feedback"}
STRATA = {"all": "All", "frozen hot tail": "Frozen hot", "2022 to 2023": "To 2023",
          "2024 onward": "From 2024", "pretest P90": "Pretest P90", "pretest P95": "Pretest P95"}


@dataclass(frozen=True)
class Sheet:
    title: str
    note: str
    table: Table


def num(x, precision=3):
    return f"{x:.{precision}f}" if pd.notna(x) else "NA"


def ci(row, length):
    return f"[{num(getattr(row, 'lo'+str(length)))}, {num(getattr(row, 'hi'+str(length)))}]"


def pair(x, y):
    return f"{num(x)} / {num(y)}"


def case(row):
    return f"{FARMS[row.farm]}/{TARGETS[row.target]}"


def scope(row):
    return "W" if row.scope == "within" else "H"


def contrast(row):
    return count(row.pairs), num(row.reference), num(row.candidate), num(row.gain), ci(row, 14), ci(row, 28)


def audit_sections(root):
    scores = data(root, "model_family_scores.csv")
    extension = data(root, "held_extension_scores.csv")
    paired = ("Pairs", "Ref.", "Cand.", "Gain", "95% CI 14d", "95% CI 28d")
    for tag, name, rows in (("A1", "Principal point forecasts", scores), ("A2", "Held-turbine extensions", extension)):
        yield Sheet(f'{tag}  {name}',
                    "D/A reports absolute temperature error, RMSE and signed forecast minus observed bias.",
                    Table("", ("Scope", "Site", "Head", "Stratum", "Pairs", "MAE D/A", "Gain", "95% CI 14d",
                         "95% CI 28d", "RMSE D/A", "Bias D/A"),
                    tuple((scope(r), case(r), FAMILIES[r.family], STRATA[r.stratum], count(r.pairs),
                           pair(r.reference, r.candidate), num(r.gain), ci(r, 14), ci(r, 28),
                           pair(r.rmse_direct, r.rmse_anchored), pair(r.bias_direct, r.bias_anchored))
                          for r in rows.itertuples(index=False))))
    for tag, file, title in (("B1", "diebold_mariano_hac.csv", "Diebold-Mariano tests"),
                             ("B2", "held_extension_dm.csv", "Diebold-Mariano tests for the extensions")):
        tests = data(root, file)
        keys = ["scope", "farm", "target", "family", "loss", "issue_days", "effect"]
        tests = tests[tests.hac_days.eq(14)].merge(tests[tests.hac_days.eq(28)], on=keys, validate="one_to_one")
        p = lambda v: f"{v:.3g}" if pd.notna(v) else "NA"
        yield Sheet(f'{tag}  {title}',
                    "Two-sided Bartlett HAC tests for paired loss. The sign of the effect favors the anchor when positive.",
                    Table("", ("Scope", "Site", "Head", "Loss", "Days", "Effect", "DM14", "p14", "Holm14",
                         "DM28", "p28", "Holm28"),
                    tuple((scope(r), case(r), FAMILIES[r.family], r.loss, count(r.issue_days), num(r.effect),
                           num(r.dm_statistic_x), p(r.p_value_x), p(r.p_holm_x),
                           num(r.dm_statistic_y), p(r.p_value_y), p(r.p_holm_y)) for r in tests.itertuples(index=False))))
    condition = data(root, "interval_conditional_scores.csv")
    yield Sheet(f'{"C1"}  {"Conditional coverage and proper scores"}',
                "CV and UM are percentages. Pinball is evaluated at the nominal 0.05 and 0.95 bounds.",
                Table("", ("Site", "Stratum", "Method", "Pairs", "Days", "CV (%)", "UM (%)",
                     "Width", "Winkler", "Pinball .05", "Pinball .95"),
                tuple((case(r), STRATA.get(r.stratum, r.stratum), METHODS[r.method], count(r.pairs), count(r.issue_days),
                       num(100*r.covered, 2), num(100*r.upper_miss, 2), num(r.width), num(r.winkler),
                       num(r.pinball_05), num(r.pinball_95)) for r in condition.itertuples(index=False))))
    interval = data(root, "interval_paired_scores.csv")
    yield Sheet(f'{"C2"}  {"Paired probability and interval contrasts"}',
                "Coverage comparisons use miscoverage. Miscoverage and upper miss rates are proportions. Positive gain means a smaller candidate score.",
                Table("", ("Site", "Stratum", "Ref. method", "Cand. method", "Score", *paired),
                tuple((case(r), STRATA[r.stratum], METHODS[r.reference_method], METHODS[r.candidate_method],
                       r.score.replace("_", " "), *contrast(r)) for r in interval.itertuples(index=False))))
    ensembles = data(root, "ensemble_contrasts.csv")
    yield Sheet(f'{"D"}  {"Median ensemble contrasts"}',
                "Each individual nonlinear head is compared on the same cases against the fixed median for that branch.",
                Table("", ("Scope", "Site", "Branch", "Member", *paired),
                tuple((scope(r), case(r), r.branch, FAMILIES[r.member], *contrast(r))
                      for r in ensembles.itertuples(index=False))))
    tails = pd.concat([data(root, "pretest_tail_thresholds.csv"),
                       data(root, "held_extension_tails.csv").query("target == 'window_max'")], ignore_index=True)
    yield Sheet(f'{"E"}  {"Temperature strata"}',
                "Thresholds are fixed from pretest source labels. Held maximum thresholds use the source-turbine history before the first held test year.",
                Table("", ("Scope", "Site", "Held asset", "Cutoff", "Training labels", "P90", "P95", "Frozen hot"),
                tuple((scope(r), case(r), r.held_asset if pd.notna(r.held_asset) else "-", r.cutoff[:10],
                       count(r.trained_labels), num(r.p90), num(r.p95), num(r.hot_threshold))
                      for r in tails.itertuples(index=False))))
    cpu = data(root, "cpu_runtime_summary.csv")
    yield Sheet(f'{"F1"}  {"Single-thread CPU timing"}',
                "Inference columns are warm, batched ms per forecast. Timing excludes upstream weather, current, feature assembly and scenario processing.",
                Table("", ("Scope", "Head", "Branch", "Folds", "Median fit s", "P90 fit s", "Median infer ms", "P90 infer ms"),
                tuple((scope(r), FAMILIES[r.family], r.branch, count(r.folds), num(r.median_fit_s), num(r.p90_fit_s),
                       num(r.median_inference_ms, 5), num(r.p90_inference_ms, 5)) for r in cpu.itertuples(index=False))))
    more = data(root, "held_extension_folds.csv")
    timing = more.groupby(["target", "family", "branch"]).fit_and_predict_s.agg(["size", "median", "max"]).reset_index()
    yield Sheet(f'{"F2"}  {"CPU timing for the held extensions"}',
                "Measured fit and prediction wall time per worker. This timing includes per-fold feature scaling and excludes thermal-path construction.",
                Table("", ("Target", "Head", "Branch", "Folds", "Median s", "Longest s"),
                tuple((TARGETS[r.target], FAMILIES[r.family], r.branch, count(r.size), num(r.median), num(r.max))
                      for r in timing.itertuples(index=False))))
    for tag, name, by_member in (("G1", "kelmarsh_cleaning_by_year.csv", False),
                                 ("G2", "kelmarsh_source_members.csv", True)):
        recount = data(root, name)
        yield Sheet(f'{tag}  {"Kelmarsh source recount"}',
                    "Counts refer to the selected transformer-temperature channel and aligned 10-minute asset-time keys. Recovered keys held agreeing valid values alongside null copies.",
                    Table("", ("Year", "Unit", "Resets", "Raw rows", "Repeated keys", "Excess rows",
                         "Recovered", "Still missing", "Below -10 degC", "Sentinel"),
                    tuple((str(r.year), r.asset if by_member else "All", count(r.time_order_resets), count(r.raw_rows),
                           count(r.duplicate_timestamps), count(r.duplicate_rows_removed),
                           count(r.repeated_timestamps_with_valid_temp_and_nulls),
                           count(r.repeated_timestamps_still_missing_temp), count(r.below_minus10_rows),
                           count(r.float32_minus273_2_rows)) for r in recount.itertuples(index=False))))
    for tag, file, label, note, item in (
        ("H1", "peak_aggregation.csv", "Peak aggregation", "The mean of scenario maxima is the candidate.",
         lambda r: (FARMS[r.farm], r.reference_model)),
        ("H2", "forcing_attribution.csv", "Heating-path error attribution", "Marginal contribution averaged over substitution orders. Observed inputs are retrospective controls.",
         lambda r: (case(r), r.factor)),
        ("H3", "six_hour_ramps.csv", "Six-hour ramps", "The thermal residual trajectory is the candidate.",
         lambda r: (FARMS[r.farm], r.reference_model))):
        yield Sheet(f'{tag}  {label}',
                    note,
                    Table("", ("Site", "Comparison", *paired),
                    tuple((*item(r), *contrast(r)) for r in data(root, file).itertuples(index=False))))
    persistence = data(root, "point_persistence_controls.csv")
    yield Sheet("H4  Observation-only persistence controls",
                "The LightGBM candidate uses the same frozen case keys as the observation-only reference. "
                "Both LightGBM branches are shown.",
                Table("", ("Site", "Reference", "LightGBM branch", *paired),
                      tuple((case(r), r.baseline, r.branch, *contrast(r)) for r in persistence.itertuples(index=False))))
    bias = data(root, "peak_bias_controls.csv")
    yield Sheet("H5  Peak aggregation with rolling bias correction",
                "The reference is the maximum of the mean trajectory. The candidate is the mean of scenario maxima. "
                "The raw and corrected rows have identical cases. Bias is prediction minus observation.",
                Table("", ("Site", "Correction", "Bias ref./cand.", *paired),
                      tuple((FARMS[r.farm], r.adjustment, pair(r.reference_bias, r.candidate_bias), *contrast(r))
                            for r in bias.itertuples(index=False))))
    penalty = data(root, "penmanshiel_transfer_loss_components.csv")
    yield Sheet(f'{"I"}  {"Penmanshiel CNN transfer decomposition"}',
                "Added positive and negative error parts sum to anchored minus direct MAE. Bias is prediction minus observation. The two squared-loss contributions sum to anchored minus direct MSE.",
                Table("", ("Group", "Level", "Pairs", "Gain", "95% CI 14d", "95% CI 28d", "Bias D/A",
                     "Add over", "Add under", "Shift squared", "Align."),
                tuple((r.group, r.stratum, count(r.pairs), num(r.gain), ci(r, 14), ci(r, 28),
                       pair(r.direct_bias, r.anchor_bias), num(r.added_over), num(r.added_under),
                       num(r.squared_shift), num(r.residual_alignment)) for r in penalty.itertuples(index=False))))
    meps = data(root, "barug_meps_robustness.csv")
    yield Sheet(f'{"J1"}  {"Barug winding challenges"}',
                "Weather-informed current versus the reference in each MEPS cycle, clock and measured winding condition. Conditions reuse cases.",
                Table("", ("Cycle", "Clock", "Winding", "Sample", "MAE gain", "95% CI lower", "95% CI upper"),
                tuple((r.cycle, r.clock, r.target, count(r.n), num(r.mean), num(r.lo), num(r.hi))
                      for r in meps.itertuples(index=False))))
    sw = data(root, "barug_switching.csv")
    yield Sheet(f'{"J2"}  {"Barug switching-regime rollout"}',
                "Errors on the later rollout under the Oslo clock. Labels identify the fixed, rolling and oracle comparisons.",
                Table("", ("Evaluation", "Cases", "Mean degC", "95% CI lower", "95% CI upper"),
                tuple((r.metric.replace("_", " "), count(r.n), num(r.mean_C), num(r.lo), num(r.hi))
                      for r in sw.itertuples(index=False))))
    edp = data(root, "edp_phase_boundary.csv")
    yield Sheet(f'{"J3"}  {"EDP phase-temperature boundary"}',
                "Positive reductions favor the learned current service compared with the previous-day current path on common dates.",
                Table("", ("Turbine", "Matched dates", "Current gain (A)", "Phase-temperature gain (degC)"),
                tuple((r.asset, count(r.matched_dates), num(r.current_MAE_reduction_A),
                       num(r.phase_temperature_MAE_reduction_C)) for r in edp.itertuples(index=False))))

    alert = data(root, "excursion_alarm_scores.csv")
    yield Sheet("K1  Fixed endpoint excursion alarms",
                "Observed and forecast exceedance use the same frozen threshold. Rates are percentages. H/M/F/N gives hits, misses, false alarms and correct negatives. Regret is false-alarm cost units per 100 cases, at miss costs of 2, 5 and 10.",
                Table("", ("Site", "Threshold", "Policy", "Level", "Pairs", "H / M / F / N", "Recall", "Precision", "FAR", "F1", "CSI", "Regret 2 / 5 / 10"),
                      tuple((FARMS[r.farm], r.threshold, r.policy, num(r.level, 2), count(r.pairs),
                             " / ".join(count(v) for v in (r.hit, r.miss, r.false_alarm, r.correct_negative)),
                             *(num(100*v, 1) for v in (r.recall, r.precision, r.false_alarm_rate, r.f1, r.csi)),
                             " / ".join(num(v, 2) for v in (r.regret_2, r.regret_5, r.regret_10)))
                            for r in alert.itertuples(index=False))))
    strata = data(root, "excursion_interval_strata.csv")
    yield Sheet("K2  Reliability by observed temperature and wind at issue",
                "Wind bins use m/s at issue. Temperatures are retrospective groups defined by the frozen pretest percentiles. Coverage and upper miss rates are percentages. Empty groups appear as NA.",
                Table("", ("Site", "Wind", "Temperature stratum", "Interval", "Pairs", "Issue days", "Coverage", "Upper miss", "Width", "Winkler"),
                      tuple((FARMS[r.farm], r.wind, r.temperature, r.method, count(r.pairs), count(r.issue_days),
                             num(100*r.covered, 1), num(100*r.upper_miss, 1), num(r.width), num(r.winkler))
                            for r in strata.itertuples(index=False))))
    costs = data(root, "excursion_alarm_cost_contrasts.csv").sort_values(["threshold", "farm", "miss_cost", "policy"])
    yield Sheet("K3  Paired alarm cost differences against raw upper bounds",
                "Positive differences favor the raw upper bound. Differences are in false-alarm cost units per 100 cases. "
                "Pointwise percentile intervals use 4000 resamples of occupied calendar blocks aligned to 2020-12-28, "
                "with the random seed 1623 plus the block length. Each draw retains all cases on its selected dates.",
                Table("", ("Threshold", "Site", "Miss cost", "Candidate", "Pairs", "Blocks 14d / 28d",
                           "Cost difference", "95% CI 14d", "95% CI 28d"),
                      tuple((r.threshold, FARMS[r.farm], count(r.miss_cost), r.policy, count(r.pairs),
                             f"{r.blocks14} / {r.blocks28}", num(r.difference, 2), ci(r, 14), ci(r, 28))
                            for r in costs.itertuples(index=False))))
    abbreviations = {"direct": "Direct", "uncentered": "Anchor", "pooled_offset": "Pooled offset",
                     "conditional_offset": "Tercile offset", "bounded": "Bounded", "decoupled": "Decoupled"}
    neural = data(root, "neural_ablation_scores.csv")
    yield Sheet("L1  Source-only held endpoint neural ablation",
                "All variants use matching held endpoints. Bias is forecast minus observed. Added positive and negative error parts sum to candidate minus reference MAE.",
                Table("", ("Site", "Head", "Reference", "Candidate", "Pairs", "MAE ref. / cand.", "Gain", "95% CI 14d",
                           "95% CI 28d", "Bias ref. / cand.", "Added over", "Added under"),
                      tuple((FARMS[r.farm], FAMILIES[r.family], abbreviations[r.reference_arm], abbreviations[r.candidate_arm],
                             count(r.pairs), pair(r.reference, r.candidate), num(r.gain), ci(r, 14), ci(r, 28),
                             pair(r.reference_bias, r.candidate_bias), num(r.added_over), num(r.added_under))
                            for r in neural.itertuples(index=False))))
    dm = data(root, "neural_ablation_dm.csv")
    yield Sheet("L2  Held endpoint neural forecast comparison tests",
                "Two-sided Diebold-Mariano tests use Bartlett HAC at 28 days. Holm adjustment spans both sites, both architectures and the stated contrasts within each loss family.",
                Table("", ("Site", "Head", "Reference", "Candidate", "Loss", "DM", "Unadjusted p", "Holm p"),
                      tuple((FARMS[r.farm], FAMILIES[r.family], abbreviations[r.reference_arm], abbreviations[r.candidate_arm],
                             r.loss, num(r.dm), f"{r.p_value:.4g}", f"{r.p_holm:.4g}") for r in dm.itertuples(index=False))))


def supplement(root, capacity=28):
    pages = []
    for sheet in audit_sections(root):
        block = sheet.table
        rows_per_page = min(capacity, {"K1": 16, "K3": 18, "L1": 18}.get(sheet.title.split()[0], capacity))
        total = (len(block.rows) + rows_per_page - 1) // rows_per_page
        for i in range(total):
            header = sheet.title
            if total > 1:
                header += f" ({i+1} of {total})"
            pages.append(Sheet(header, sheet.note, Table("", block.columns,
                                                    block.rows[i*rows_per_page:(i+1)*rows_per_page])))
    return pages
