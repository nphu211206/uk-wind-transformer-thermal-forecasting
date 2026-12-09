"""Single evidence-backed article used by both manuscript renderers."""

from dataclasses import dataclass

import pandas as pd

from uk_pub_q2_common import FROZEN, LABELS, read_json


TITLE = "Day-ahead wind-turbine transformer temperatures under uncertain heating"
KEYWORDS = ("Transformer temperature", "Day-ahead forecasting", "Wind turbine SCADA",
            "Thermal scenarios", "Conformal calibration", "Turbine transfer")
FARMS = ("kelmarsh", "penmanshiel", "towie")
FAMILIES = ("Ridge", "HistGradientBoosting", "TemporalConvNet", "LightGBM", "Nonlinear median ensemble")
METHOD_HEADINGS = ("Data and issue-time protocol", "Forecast architectures and transfer design",
                   "Paired and probabilistic evaluation", "AI-assisted preparation")
RESULT_HEADINGS = ("Within-farm model-family results", "Heating uncertainty and the daily maximum",
                   "Operational ramps and prediction intervals", "Held-turbine transfer",
                   "Optical winding and phase-temperature checks")


@dataclass(frozen=True)
class Table:
    caption: str
    columns: tuple
    rows: tuple
    key: str = ""
    note: str = ""


@dataclass(frozen=True)
class Figure:
    stem: str
    caption: str


@dataclass(frozen=True)
class Equation:
    tex: str


def data(root, name):
    return pd.read_csv(root / "tables" / name)


def one(frame, **where):
    for name, value in where.items():
        frame = frame[frame[name].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected one source row for {where}, found {len(frame)}")
    return frame.iloc[0]


def ci(row, block=28, digits=3):
    return f"[{row[f'lo{block}']:.{digits}f}, {row[f'hi{block}']:.{digits}f}]"


def effect(row):
    return f"{row.gain:+.3f} {ci(row)}"


def count(value):
    return str(int(value))


def supported(data, direction):
    if direction > 0:
        return int((data.lo14.gt(0) & data.lo28.gt(0)).sum())
    return int((data.hi14.lt(0) & data.hi28.lt(0)).sum())


def article(root):
    frozen_check = FROZEN / "verification.json"
    if frozen_check.is_file():
        verification = read_json(frozen_check)["matching"]
    else:
        results = read_json(root / "verification.json")["results"]
        verification = dict(common_cases=results["exact_temperature_targets"],
                            transfer_cases=results["exact_held_turbine_endpoints"],
                            held_turbines=results["number_of_held_turbines"])
    main_n, transfer_n = (f"{verification[key]:,}" for key in ("common_cases", "transfer_cases"))
    family = data(root, "model_family_scores.csv")
    all_rows = family[family.stratum.eq("all")]
    within, transfer = (all_rows[all_rows.scope.eq(x)] for x in ("within", "transfer"))
    core = within[within.family.ne("Nonlinear median ensemble")]
    core_wins, core_losses = supported(core, 1), supported(core, -1)
    peak_wins = supported(core[core.target.eq("window_max")], 1)
    peak = data(root, "peak_aggregation.csv")
    attribution = data(root, "forcing_attribution.csv")
    raw_peak = {farm: one(peak, farm=farm, reference_model="Selected point RC") for farm in FARMS}
    same_mean = {farm: one(peak, farm=farm, reference_model="Max of mean path") for farm in FARMS}
    bias = data(root, "peak_bias_controls.csv").query("adjustment == 'Rolling median residual'")
    adjusted = {farm: one(bias, farm=farm) for farm in FARMS}
    persistence = data(root, "point_persistence_controls.csv")
    interval = data(root, "interval_conditional_scores.csv")
    dm = data(root, "diebold_mariano_hac.csv")
    tests = dm[dm.loss.eq("absolute") & dm.hac_days.eq(28) & dm.family.ne("Nonlinear median ensemble")]
    dm_within, dm_transfer = (tests[tests.scope.eq(scope)] for scope in ("within", "transfer"))
    cleanup = data(root, "kelmarsh_cleaning_by_year.csv")
    hourly = data(root, "scada_hourly_coverage.csv")
    meps = data(root, "barug_meps_robustness.csv")
    switching = data(root, "barug_switching.csv")
    edp = data(root, "edp_phase_boundary.csv")
    runtime = data(root, "cpu_runtime_summary.csv")
    ramp = data(root, "six_hour_ramps.csv")
    ensembles = data(root, "ensemble_contrasts.csv")
    hold_transfer = one(transfer, farm="kelmarsh", family="LightGBM", target="endpoint")
    hot0 = one(interval, farm="kelmarsh", target="endpoint", stratum="frozen hot tail", method="Upper-tail guard")
    hot1 = one(interval, farm="kelmarsh", target="endpoint", stratum="frozen hot tail", method="Scenario upper-tail guard")
    kel_max_boost = one(within, farm="kelmarsh", target="window_max", family="HistGradientBoosting")
    kel_end_boost = one(within, farm="kelmarsh", target="endpoint", family="HistGradientBoosting")
    pen_endpoint = one(within, farm="penmanshiel", target="endpoint", family="LightGBM")
    pen_conv_transfer = one(transfer, farm="penmanshiel", target="endpoint", family="TemporalConvNet")
    pen_conv_dm = one(tests, scope="transfer", farm="penmanshiel", target="endpoint", family="TemporalConvNet")
    towie_max_conv = one(within, farm="towie", target="window_max", family="TemporalConvNet")
    raw_towie = one(ramp, farm="towie", reference_model="Uncalibrated RC trajectory")
    hold_towie = one(ramp, farm="towie", reference_model="Persistence")
    match_towie = one(ramp, farm="towie", reference_model="Direct trajectory")
    extension = data(root, "held_extension_scores.csv")
    loss_parts = data(root, "penmanshiel_transfer_loss_components.csv")
    overall_parts = one(loss_parts, group="all")
    first_parts = one(loss_parts, group="year", stratum="2023")
    second_parts = one(loss_parts, group="year", stratum="2024")
    affected_units = loss_parts.query("group == 'asset'")
    dense_pen = one(extension, farm="penmanshiel", target="endpoint", family="Dense neural head", stratum="all")
    held_peaks = extension.query("target == 'window_max' and stratum == 'all'")
    held_n = f'{held_peaks.loc[held_peaks.family.eq("Ridge"), "pairs"].sum():,}'
    kel_hold_max = one(held_peaks, farm="kelmarsh", family="HistGradientBoosting")
    pen_hold_max = one(held_peaks, farm="penmanshiel", family="HistGradientBoosting")
    pen_ridge_max = one(held_peaks, farm="penmanshiel", family="Ridge")
    h = family.query("scope == 'within' and target == 'window_max' and stratum == 'frozen hot tail'")
    hot_kel = h[h.farm.eq("kelmarsh") & h.family.ne("Nonlinear median ensemble")]
    hot_pen_conv = one(h, farm="penmanshiel", family="TemporalConvNet")
    paired_interval = data(root, "interval_paired_scores.csv")
    raw_to_risk = paired_interval.query(
        "target == 'endpoint' and stratum == 'frozen hot tail' and score == 'winkler' and "
        "reference_method == 'Uncalibrated scenario quantiles' and candidate_method == 'Scenario risk-group CQR'")
    same_guard = paired_interval.query(
        "target == 'endpoint' and stratum == 'frozen hot tail' and score == 'winkler' and "
        "reference_method == 'Upper-tail guard' and candidate_method == 'Scenario upper-tail guard'")
    neural = data(root, "neural_ablation_scores.csv")
    endpoint_alarms = data(root, "excursion_alarm_scores.csv")
    alarm_n = endpoint_alarms.query("threshold == 'P95' and policy == 'Persistence'").pairs.sum()
    alarm_contrasts = data(root, "excursion_alarm_cost_contrasts.csv")
    p95_costs = alarm_contrasts.query("threshold == 'P95'")
    towie_cqr_5 = one(p95_costs, farm="towie", miss_cost=5, policy="Risk-group CQR")
    towie_cqr_10 = one(p95_costs, farm="towie", miss_cost=10, policy="Risk-group CQR")
    pen_raw = one(endpoint_alarms, farm="penmanshiel", threshold="P95", policy="Raw quantiles")
    pen_guard = one(endpoint_alarms, farm="penmanshiel", threshold="P95", policy="Scenario upper-tail guard")
    pen_bounded = one(neural, farm="penmanshiel", family="TemporalConvNet", reference_arm="direct", candidate_arm="bounded")
    pen_dense_bounded = one(neural, farm="penmanshiel", family="Dense neural head", reference_arm="direct", candidate_arm="bounded")
    abstract = (
        "Uncertain electrical heating can alter both the daily maximum and the hour-24 value of wind-turbine "
        "transformer temperatures. We use archived weather forecasts and observed telemetry from 41 turbines at "
        f"three UK farms to compare direct and thermal-residual models on identical predictors and {main_n} "
        "paired day-ahead targets. Both calendar-block intervals favor anchoring in "
        f"{core_wins} of {len(core)} within-farm contrasts, including {peak_wins} daily-maximum contrasts. "
        "A separate experiment holds the scenario mean path fixed. After each estimator receives a rolling bias "
        f"correction, averaging scenario maxima lowers mean absolute error by {adjusted['kelmarsh'].gain:.3f} degC "
        f"at Kelmarsh and {adjusted['penmanshiel'].gain:.3f} degC at Penmanshiel. The {adjusted['towie'].gain:.3f} degC "
        f"gain at Hill of Towie is uncertain. On {held_n} held-turbine maxima, histogram boosting gains "
        f"{kel_hold_max.gain:.3f} degC at Kelmarsh and {pen_hold_max.gain:.3f} degC at Penmanshiel. Both neural "
        "models lose endpoint accuracy when anchored at Penmanshiel. Risk-group calibration improves hot-endpoint "
        "interval scores at all three farms. For fixed excursion alerts, the preferable upper bound depends on "
        "the relative cost of missing an excursion."
    )
    comparison = read_json(root / "audit/literature_audit.json")["related_studies"]
    related = Table("Comparison with closely related studies",
                    ("Study", "Target and asset", "Weather input and horizon", "Transfer evaluation", "Uncertainty calibration", "Empirical boundary"),
                    (*tuple(tuple(row[1:]) for row in comparison),
                     ("This study", "Logged temperature, 41 wind turbines", "Issued GFS, 24 h and window maximum",
                      "Held turbine at known farm", "Risk-group CQR and upper guard", "Fixed telemetry thresholds and one weather cycle")),
                    key="related", note="Entries describe the evaluation reported in the cited source.")
    introduction = [
        "Operators can use day-ahead temperature forecasts to plan monitoring before a turbine transformer warms. "
        "A forecast for the end of the day can miss an earlier peak. Both targets depend on future wind and electrical "
        "loading, which enter the thermal model with forecast error. We ask when a thermal anchor improves predictions "
        "of the logged temperature channel given the same information available to a direct model. We evaluate the "
        "hour-24 endpoint and the maximum of the 24 hourly means separately.",
        "Top-oil studies provide important benchmarks with different information sets. Tembo et al. studied a single "
        "transformer over 190 days using station weather, multiple neural architectures and raw quantile intervals. "
        "Wang et al. examined 15 min top-oil forecasts on two ONAN transformers with IEEE/IEC and neural controls. "
        "Hadzhamolla et al. compared physics-aware neural ODEs and LSTMs across fifteen Norwegian transformers and "
        "documented a minimum history requirement for stable integration. Angus et al. used quantile boosting across "
        "644 LV transformers and studied forecast sensitivity by perturbing measured temperature. This study extends "
        "that design space with archived issued NWP, matched current streams and temperature-label exclusion for a "
        "held turbine. Absolute errors from these studies refer to different sensors, horizons and inputs "
        "<<tembo,wang,hadzhamolla,angus>>.",
        "In wind energy, Hartmann et al. connect wind farm output to substation transformer loading. Jia et al. "
        "study wind turbine drivetrain state. Hu and Hu evaluate short-horizon fleet power prediction and retrain "
        "on Penmanshiel for an external-site check. Wu et al. benchmark offshore flow surrogates and Shi et al. "
        "evaluate distributed wind and solar power forecasters with ablations. WPBench emphasizes identical "
        "information and evaluation cases across model families. Conformal prognostics has also been applied to "
        "wind turbine thermal anomalies. These studies motivate a matched design and operational scoring "
        "<<hartmann,jia,hu,wu,shi,zhu,benabdesselam>>.",
        "The direct model sees the same thermal summaries as the anchored model. The paired comparison therefore "
        "estimates the effect of using the thermal prediction as an additive starting point. We also hold the mean "
        "thermal path fixed to test whether averaging scenario peaks adds value after rolling bias correction. "
        "The held-turbine analysis repeats the matched model comparison with the target turbine's temperature "
        "labels excluded from fitting. Finally, we compare fixed excursion alerts to test whether better interval "
        "scores translate into lower alarm cost. [[tab:related]] locates the study among related approaches.",
        related,
    ]
    scada_table = Table("SCADA inventory after hourly aggregation",
                       ("Farm", "Turbines", "Hourly rows", "Valid temperature", "All channels"),
                       tuple((LABELS[r.farm], count(r.assets), count(r.hourly_rows), count(r.complete_temperature),
                              count(r.complete_all)) for r in hourly.itertuples(index=False)), key="inventory",
                       note="The last column requires all four primary channels.")
    cleaning_table = Table("Recount of the selected Kelmarsh temperature channel",
                          ("Year", "Raw rows", "Excess rows", "Recovered stamps", "Below -10 degC", "Float32 sentinel"),
                          tuple((str(r.year), count(r.raw_rows), count(r.duplicate_rows_removed),
                                 count(r.repeated_timestamps_with_valid_temp_and_nulls),
                                 count(r.below_minus10_rows), count(r.float32_minus273_2_rows))
                                for r in cleanup.itertuples(index=False)), key="cleaning",
                          note="Excess rows and recovered temperature stamps refer to asset and aligned time keys.")
    methods_data = [
        "The UK panel uses public Kelmarsh, Penmanshiel and Hill of Towie SCADA releases. The first two "
        "farms use the Greenbyte transformer temperature channel. Towie uses the logged transformer-temperature "
        "field from the temperature table. Sensor mounting, winding hotspot equivalence and thermal calibration "
        "are unresolved across the fleet. We therefore retain farm-level results, with no pooled temperature "
        "effect across farms or sensor types. The archive covers 2021 through 2024 for Kelmarsh and Penmanshiel and "
        "through 2025 for Towie. [[tab:inventory]] reports the available hourly observations "
        "<<kelmarsh_data,penmanshiel_data,towie_data>>.",
        scada_table,
        "We shift start-stamped Greenbyte observations to the UTC end of each 10 min interval and retain "
        "end-stamped Towie observations on their native grid. Numeric temperature must lie within the inclusive "
        "range -10 to 180 degC. Duplicate copies with agreeing finite values collapse to one observation and "
        "conflicting fields are set missing. We require all six 10 min values for each hourly channel and "
        "calculate heating from the mean of the six squared current values. Squaring their mean would discard "
        "within-hour variation. The recorded single-phase current (L1 or U at the Greenbyte sites and R at Towie) "
        "serves as an electrical-heating proxy.",
        Equation(r"q_h=\frac{1}{6}\sum_{r=1}^{6}\bigl(I_{h,r}/1000\bigr)^2."),
        (
            f"Park et al. documented overlapping 81-segment exports and float32 temperature sentinels in the source release. "
            f"We recounted each of the {count(cleanup.turbine_files.sum())} archived turbine-year members, then matched "
            "the counts to the recorded cleaner logs. The 2023 and 2024 files each showed 80 backward time resets per "
            f"turbine. Reconciliation removed {cleanup.duplicate_rows_removed.sum():,} excess rows across "
            f"{cleanup.duplicate_timestamps.sum():,} repeated asset-time keys and recovered "
            f"valid temperature at {cleanup.repeated_timestamps_with_valid_temp_and_nulls.sum():,} repeated "
            f"stamps containing null copies. In the 2021 to 2024 evaluation inventory the cleaner rejected "
            f"{count(cleanup.below_minus10_rows.sum())} readings below -10 degC, including "
            f"{count(cleanup.float32_minus273_2_rows.sum())} at the float32 representation of -273.2 degC. "
            "[[tab:cleaning]] reports counts by year for this temperature channel <<park>>."
        ),
        cleaning_table,
        "Each forecast originates at 12 UTC and uses the archived 00 UTC GFS run. We align its valid times "
        "to the completed local observation history, interpolate issued weather to hourly times, and predict "
        "hour 24 and the largest of the 24 hourly temperature means. The common panel starts in July 2022 and requires "
        "the earlier issue-latency eligibility checks as well as a valid target. Scores evaluate nominal 12 UTC forecasts. "
        "Each training label and scenario donor matures before its fit cutoff ([[fig:figure_protocol]]) <<nwp>>.",
        Figure("figure_protocol", "The 12 UTC information flow. Future temperature enters training or calibration only after label maturity."),
    ]
    methods_model = [
        "A current service predicts time-ordered heating paths from issued wind, air and local electrical or "
        "operating history. Candidates model conditional mean or median heat, low-current conditions and short "
        "energy blocks. In the scenario system, archived errors from matured cases supply joint wind and heating "
        "perturbations. Donors are retrieved from nearby forecast contexts with a distinct prior issue date for "
        "each draw in the available library. At full support, the ensemble uses 16 draws. The deviations are "
        "recentered on forecast wind and heat, and heat is clipped to nonnegative, historically bounded values.",
        "The thermal response uses one or two resistive-capacitive modes. With one-hour constant inputs, the "
        "recursion below uses J modes. Here a is air temperature, q is squared-current heating, g is conductance "
        "relative to the static reference and tau is a mode time constant.",
        Equation(r"z_{j,h}=r_{j,h}z_{j,h-1}+(1-r_{j,h})\left[\beta_a a_h/J + (\beta_0/J+\beta_j q_h)/g_h\right],\quad r_{j,h}=\exp(-g_h/\tau_j)."),
        "We filter observed history through the modes and adjust their initial sum to the measured issue "
        "temperature. The fitted heat gains are nonnegative. Static cooling sets g to one. The wind extension "
        "allows conductance to vary with wind. The temperature forecast sums the modes. With fixed "
        "conductance and ambient, the trajectory is affine in heat. The mean scenario endpoint equals the "
        "endpoint from the mean heat path. For the maximum, Jensen's inequality gives the following direction.",
        Equation(r"\max_h\frac{1}{B}\sum_{b=1}^{B}T_h^{(b)} \ \leq\ "
                 r"\frac{1}{B}\sum_{b=1}^{B}\max_h T_h^{(b)}."),
        "The direct head predicts a correction to the issue temperature. The anchored head predicts a "
        "correction to a thermal scenario forecast. The two heads receive identical predictors within each "
        "family, including thermal-state and scenario summaries. This isolates the residual parameterization. "
        "For a given target, P is the issued blended point thermal estimate and M is the median of "
        "the scenario-specific target values. The transfer version pools thermal coefficients across source turbines.",
        Equation(r"A=(P+M)/2,\quad \widehat{Y}_{D,m}=T_0+f_{D,m}(X),\quad"
                 r"\widehat{Y}_{A,m}=A+f_{A,m}(X)."),
        "Ridge uses training-only scaling, histogram boosting uses absolute loss with early stopping disabled, "
        "and the temporal network combines dilated convolutions over 24 ordered ambient, hub-wind and heat "
        "inputs with a dense feature branch. Its two seeded fits use 14 epochs each and their forecasts are "
        "averaged. We reuse the audited LightGBM forecasts and compare a parameter-free median of the three "
        "nonlinear families. The fixed ensemble takes the median separately for each branch b after "
        "the family's prior output bounds are applied.",
        Equation(r"\widehat{Y}_{b,\mathrm{ens}}"
                 r"=\mathrm{median}\!\left(\widehat{Y}_{b,\mathrm{HGB}},"
                 r"\widehat{Y}_{b,\mathrm{CNN}},\widehat{Y}_{b,\mathrm{LGBM}}\right)."),
        "Within each farm the heads use expanding quarterly fits. In transfer, the held turbine's "
        "temperature targets are excluded from both pooled thermal fitting and annual expanding readout fits. "
        "Issue-time telemetry from that turbine and its current-service history remain available. This tests "
        "zero target-label fitting on a turbine at a known site. Its measured temperature at issue remains "
        "an input to both heads. A dense two-seed head flattens the same issued sequences on the frozen "
        "transfer endpoints and uses the same training budget. For the maximum extension, we intersect "
        "the endpoint keys with the frozen complete-maximum panel. Ridge and histogram boosting receive "
        "the same peak and endpoint summaries, with maxima computed from each static pooled thermal path.",
    ]
    methods_eval = [
        "We average losses across turbines on a date, then across available dates within each month, and "
        "weight months equally. Forecast evaluation includes MAE, the square root of mean squared loss, signed "
        "bias, and MAE above fixed pretest 90th and 95th percentile temperature thresholds. The archived hot "
        "tail is scored separately. Transfer tail thresholds use pretest observations from source turbines. "
        "We resample complete farm dates in 14-day and 28-day calendar blocks. A positive difference denotes "
        "a lower anchored error. These pointwise 95% intervals are unadjusted. We use 'supported' when both "
        "intervals exclude zero in the stated direction. An interval covering zero leaves the direction uncertain.",
        "Diebold-Mariano tests use date-level paired absolute and squared loss differences and Bartlett "
        "heteroskedasticity and autocorrelation adjustments at 14- and 28-day lags. The calendar construction "
        "retains gaps between observed dates. Holm corrections are applied within each evaluation scope, "
        "loss and lag, with the held extensions forming a separate family. Supplementary Material (Additional file 1) "
        "reports both losses and both lags. We treat these tests and the pointwise intervals as retrospective "
        "comparisons in an already studied archive <<dm,neweywest>>.",
        "As observation-only controls on the exact within-farm cases, we repeat the latest eligible temperature "
        "and, for maxima, the previous 24 hourly values. We also re-score the maximum of the scenario mean path "
        "and the mean of scenario maxima with the same calibration budget. Each gets its own median of observed "
        "minus forecast peaks. Each farm refits the offset monthly on forecasts issued in the preceding 365 days "
        "whose labels matured before the cutoff, with at least 90 distinct issue dates. Raw and corrected "
        "comparisons use the same post-warm-up cases.",
        "We compare raw 5th and 95th quantiles with risk-group conformalized quantile regression (CQR) and an "
        "asymmetric upper guard. Calibration uses matured retrospective errors from earlier forecasts "
        "and issue-time groups. For the scenario endpoint pipeline let L and U be the ordered raw quantiles. "
        "Groups cross whether U reaches the historical temperature threshold with whether issue-time wind reaches "
        "10 m/s. We compute width-scaled symmetric and upper scores on past examples.",
        Equation(r"s_i=\mathrm{clip}((U_i-L_i)/20,0.5,3),\quad "
                 r"r_i=\max(L_i-Y_i,Y_i-U_i)/s_i,\quad u_i=(Y_i-U_i)/s_i."),
        "Each month uses matured scores from the preceding 365 days, pooling groups if fewer than 35 issue "
        "dates are available and using raw quantiles until 60 dates are available across groups. Let Q be the "
        "order statistic at rank min(n, ceiling(0.90(n+1))). Set a to max(0, Q of r) and b to max(a, Q of u "
        "among historical hot outcomes), pooling the latter if local hot support is below 28 dates. An empty "
        "hot bank gives b = a.",
        Equation(r"\mathcal{I}_{\mathrm{CQR},i}=[L_i-a s_i,U_i+a s_i],\qquad"
                 r"\mathcal{I}_{\mathrm{guard},i}=[L_i-a s_i,U_i+b s_i]."),
        "Realized hot outcomes stratify evaluation and the historical upper-score bank. Risk group membership "
        "at issue is determined by available predictors. "
        "We report lower and upper pinball losses, Winkler interval score, coverage and width on paired "
        "eligible cases, stratified by season, issue-time wind and pretest temperature thresholds. The "
        "scenario interval pipeline is evaluated at hour 24. The earlier ordered-path interval pipeline "
        "also supplies window-max coverage. Serial dependence motivates empirical checks in place of nominal "
        "exchangeability guarantees <<cqr,gneiting>>.",
        "For excursion alarms, a point forecast or interval upper bound flags the case at or above the farm's "
        "frozen pretest 90th or 95th percentile (P90 or P95). We assign one cost unit per false alarm and two, "
        "five or ten per miss. Regret uses perfect classification as the zero-cost reference. Recall, precision, "
        "false-alarm rate, F1 and critical success index use unweighted case counts. We compare each calibrated "
        "upper bound with the raw upper bound on the same cases. For pointwise 95% intervals we resample "
        "nonoverlapping 14- or 28-day calendar blocks 4,000 times, keeping all turbines from each date together. "
        "In each draw we divide the summed paired cost difference by the number of resampled cases and report "
        "the result per 100 cases.",
    ]
    main_table = Table("Matched within-farm MAE reductions by model family",
                       ("Farm", "Target", "Ridge", "Histogram", "Temporal CNN", "LightGBM"),
                       tuple((LABELS[f], LABELS[t], *(f"{one(within, farm=f, target=t, family=m).gain:+.3f}"
                                                    for m in FAMILIES[:4]))
                             for f in FARMS for t in ("endpoint", "window_max")), key="within",
                       note="Gains are in degC. Positive values favor the thermal-residual model.")
    baseline_rows = []
    for farm in FARMS:
        for target in ("endpoint", "window_max"):
            baseline = "Latest temperature" if target == "endpoint" else "Previous 24 h maximum"
            d = one(persistence, farm=farm, target=target, baseline=baseline, branch="direct")
            a = one(persistence, farm=farm, target=target, baseline=baseline, branch="anchored")
            baseline_rows.append((LABELS[farm], LABELS[target], count(a.pairs), f"{a.reference:.3f}",
                                  f"{d.candidate:.3f}", f"{a.candidate:.3f}"))
    baseline_table = Table("Within-farm MAE against persistence",
                           ("Farm", "Target", "Pairs", "Persistence", "Direct LightGBM", "Anchored LightGBM"),
                           tuple(baseline_rows), key="persistence",
                           note="Errors are in degC on identical cases. Persistence repeats the latest eligible temperature for hour 24 and uses the previous 24 h maximum for the peak.")
    perf = [
        f"The within-farm comparison uses {main_n} exact case-target pairs. Among the {len(core)} farm, "
        f"target and family contrasts, {core_wins} favor the anchor at both block lengths and {core_losses} "
        f"favor the direct head at both. The {core_wins} include {peak_wins} daily-maximum contrasts and "
        f"{core_wins-peak_wins} endpoint contrasts. The remaining contrasts span zero under at least one block length. "
        "[[tab:within]] and [[fig:figure_1_model_families]] show the effects by target and readout family.",
        main_table,
        Figure("figure_1_model_families", "Matched within-farm effects on the same case keys. Points denote MAE differences and bars denote 28-day paired calendar-block 95% intervals."),
        "Both LightGBM heads improve on observation-only persistence in all six farm-target comparisons at "
        "both block lengths ([[tab:persistence]], Supplement H4). This comparison establishes absolute forecast "
        "skill against persistence. The matched head comparisons estimate the additional contribution of the anchor.",
        baseline_table,
        f"Kelmarsh histogram boosting replicates the LightGBM direction at both targets, gaining "
        f"{effect(kel_end_boost)} degC at the endpoint and {effect(kel_max_boost)} degC at the maximum. "
        f"At Penmanshiel, the LightGBM endpoint gain is {effect(pen_endpoint)} degC. The other families "
        "have endpoint intervals that span zero under at least one block length. At Towie, all four "
        f"endpoint intervals span zero, while temporal convolution gains {effect(towie_max_conv)} degC "
        "on the maximum.",
        f"Across the {count(hot_kel.pairs.iloc[0])} Kelmarsh frozen hot-maximum cases, both intervals support all "
        f"four families, with gains of {hot_kel.gain.min():.3f} to {hot_kel.gain.max():.3f} degC. "
        f"The Penmanshiel temporal CNN gain is {hot_pen_conv.gain:+.3f} degC with both intervals spanning zero. "
        "Peak underprediction persists in all farms and families on this observed hot subset ([[tab:hot_peak]]).",
        Table("Within-farm peak MAE gains on the frozen hot tail",
              ("Farm", "Ridge", "Histogram", "Temporal CNN", "LightGBM", "Median"),
              tuple((LABELS[f], *(f"{one(h, farm=f, family=m).gain:+.3f}" for m in FAMILIES)) for f in FARMS),
              key="hot_peak", note="Positive gains in degC favor anchoring. The supplement gives absolute errors and both block intervals."),
        f"Among the four primary families, {dm_within.p_holm.lt(.05).sum()} of {len(dm_within)} within-farm "
        f"contrasts and {dm_transfer.p_holm.lt(.05).sum()} of {len(dm_transfer)} held-turbine endpoint contrasts "
        "reject equal absolute loss at the 28-day lag after the scope-specific Holm adjustment (Supplement B1). "
        "The nonlinear median is a fixed combination. Its anchored forecasts improve on LightGBM under both block lengths in "
        f"{supported(ensembles.query('member == "LightGBM" and branch == "anchored"'), 1)} "
        f"of {len(ensembles.query('member == "LightGBM" and branch == "anchored"'))} scope, farm and target comparisons.",
    ]
    peak_table = Table("Standalone daily maximum estimates",
                       ("Farm", "Selected RC", "Scenario maximum", "Gain", "14-day 95% CI", "28-day 95% CI"),
                       tuple((LABELS[f], f"{raw_peak[f].reference:.3f}", f"{raw_peak[f].candidate:.3f}",
                              f"{raw_peak[f].gain:.3f}", ci(raw_peak[f], 14), ci(raw_peak[f])) for f in FARMS),
                       key="standalone", note="Errors and gains are in degC of MAE. Intervals use the paired calendar-block bootstrap.")
    mechanism = [
        "Substituting observed heating for issued heating provides a hindsight comparison within the same "
        "thermal response. We allocate the change in absolute error across substitutions for wind level, "
        "constant wind shift, remaining wind shape, observed electrical load and residual heat. "
        "The allocation averages marginal changes over substitution orders. It depends on the fitted "
        "bridge and its available predictors. Measured power and reactive load cannot isolate a separate "
        "curtailment effect.",
        f"For the window maximum, the wind-shape component is "
        f"{one(attribution, farm='kelmarsh', target='window_max', factor='Wind shape').gain:.3f} degC at Kelmarsh "
        f"and {one(attribution, farm='penmanshiel', target='window_max', factor='Wind shape').gain:.3f} degC at Penmanshiel. "
        "The same archive also shows how heat errors affect a cooling ablation. At Towie, wind-dependent "
        "cooling degrades the standalone maximum relative to static conductance with forecast forcings. "
        "The sign changes when observed heat replaces forecast heat while wind remains forecast. "
        "These substitutions quantify the sensitivity of the fitted response to each input "
        "([[fig:figure_2_mechanisms]]). The results depend on the information available at issue <<ramadani>>.",
        "Averaging the simulated maxima improves MAE relative to the selected point RC at all three sites "
        "([[tab:standalone]]).",
        peak_table,
        Figure("figure_2_mechanisms", "Heating-forcing attribution and peak aggregation. Panel a substitutes observed drivers in a fixed response. Panel b compares the mean of scenario maxima with the maximum of the mean path, with and without rolling median correction on identical cases. Bars show 28-day paired intervals."),
        f"The equal-mean aggregation control reduces maximum MAE by {same_mean['kelmarsh'].gain:.3f}, "
        f"{same_mean['penmanshiel'].gain:.3f} and {same_mean['towie'].gain:.3f} degC. All three gains "
        "are supported at both block lengths. Preserving hourly wind and heat marginals while shuffling "
        "dependence across leads gives comparable median-maximum performance at Kelmarsh and Penmanshiel "
        "and improves it at Towie. The shuffled-path result leaves the value of the fitted cross-lead dependence unresolved.",
        f"The rolling median correction reduces the aggregation gain on {bias.pairs.sum():,} matched post-warm-up "
        f"forecasts (Supplement H5). The corrected gains are {effect(adjusted['kelmarsh'])} degC at Kelmarsh, "
        f"{effect(adjusted['penmanshiel'])} degC at Penmanshiel, and {effect(adjusted['towie'])} degC at Hill of Towie. "
        "Both block lengths support the gains at Kelmarsh and Penmanshiel. At Hill of Towie, a rolling scalar correction "
        "recovers most of the unadjusted gain and both intervals include zero.",
    ]
    interval_table = Table("Prediction intervals for realized hot endpoints",
                           ("Farm", "Raw coverage", "Risk CQR coverage", "Upper guard coverage", "Guard width", "Guard Winkler"),
                           tuple((LABELS[f], *(
                               f"{100*one(interval, farm=f, target='endpoint', stratum='frozen hot tail', method=m).covered:.1f}%"
                               for m in ("Uncalibrated scenario quantiles", "Scenario risk-group CQR", "Scenario upper-tail guard")),
                               f"{one(interval, farm=f, target='endpoint', stratum='frozen hot tail', method='Scenario upper-tail guard').width:.1f}",
                               f"{one(interval, farm=f, target='endpoint', stratum='frozen hot tail', method='Scenario upper-tail guard').winkler:.2f}")
                           for f in FARMS), key="intervals",
                           note="All methods use identical cases within each farm. Widths and Winkler scores are in degC.")
    policies = ("Persistence", "Direct LightGBM", "Anchored LightGBM", "Raw quantiles", "Risk-group CQR", "Scenario upper-tail guard")
    alarm_rows = []
    for policy in policies:
        per_site = [one(endpoint_alarms, farm=f, threshold="P95", policy=policy) for f in FARMS]
        alarm_rows.append((policy, *(f"{100*r.recall:.1f}% / {r.regret_5:.2f}" for r in per_site)))
    alarm_table = Table("Fixed hour-24 alarms at the pretest P95 threshold",
                        ("Alarm policy", *[LABELS[f] for f in FARMS]), tuple(alarm_rows), key="alarm_utility",
                        note="Farm cells show recall and regret at a 5:1 miss-to-false-alarm cost ratio. Regret is in false-alarm cost units per 100 cases.")
    operations = [
        f"At Towie the six-hour temperature-change MAE is {raw_towie.reference:.3f} degC for the "
        f"uncalibrated RC trajectory, {hold_towie.reference:.3f} degC for persistence and "
        f"{raw_towie.candidate:.3f} degC for the thermal residual trajectory. The direct trajectory scores "
        f"{match_towie.reference:.3f} degC. The main gain comes from learning the trajectory and the matched "
        "comparison gives little incremental RC benefit at Towie ([[fig:figure_3_operations]]).",
        f"Scenario risk-group CQR improves the hot-endpoint Winkler score over its raw quantiles at all "
        f"{supported(raw_to_risk, 1)} farms under both block lengths. Across the {len(same_guard)} comparisons "
        f"of successive upper guards, {supported(same_guard, 1)} give a supported hot-endpoint Winkler gain. "
        "[[tab:intervals]] reports the coverage and width trade-off, and [[fig:figure_hot_episodes]] illustrates individual forecasts.",
        interval_table,
        Figure("figure_3_operations", "Six-hour ramp error and hot-endpoint interval performance. The interval panel uses realized hot outcomes for retrospective evaluation. Calibration and risk grouping use issue-time information."),
        f"At Kelmarsh, the scenario upper guard increases empirical coverage of hot endpoints from "
        f"{100*hot0.covered:.1f}% to {100*hot1.covered:.1f}% relative to the earlier upper guard. "
        f"The hot-case mean width increases from {hot0.width:.1f} to {hot1.width:.1f} degC. "
        "The paired coverage gain is uncertain under both calendar-block lengths.",
        Figure("figure_hot_episodes", "Daily hour-24 forecasts at the three farms. A vertical line marks the hottest eligible observed endpoint with active calibration in a complete 15-date window. Examples were selected retrospectively. Each forecast uses information available at the preceding 12 UTC issue."),
        f"All six forecast alarm policies share {alarm_n:,} within-farm endpoints. Supplement K1 reports both "
        "thresholds and the always-alert and never-alert controls.",
        "At P95 and a 5:1 cost ratio, the raw upper quantile has the lowest observed regret among the six forecast "
        "policies at each farm ([[tab:alarm_utility]]). At Penmanshiel, moving from the raw upper quantile to the guard "
        f"increases recall from {100*pen_raw.recall:.1f}% to {100*pen_guard.recall:.1f}% and the false-alarm rate "
        f"from {100*pen_raw.false_alarm_rate:.1f}% to {100*pen_guard.false_alarm_rate:.1f}%. "
        "[[fig:figure_excursion_utility]] shows the cost trade-off and how empirical coverage varies jointly with "
        "wind at issue and realized temperature. Some high-wind cells have few observations.",
        alarm_table,
        Figure("figure_excursion_utility", "Hour-24 excursion alarms and interval reliability. Top row shows P95 alarm regret over three miss-to-false-alarm cost ratios. Bottom row shows risk-group CQR coverage by wind at issue and realized temperature. Each cell reports the number of cases. Supplement K gives full results."),
        "At 5:1 the upper-tail guard costs more than the raw upper bound at all three farms under both block lengths. "
        "For risk-group CQR, the same comparison favors the raw bound at Kelmarsh and Penmanshiel. The CQR-minus-raw cost difference "
        f"at Hill of Towie is {towie_cqr_5.difference:+.2f} {ci(towie_cqr_5, digits=2)} per 100 cases, with both intervals "
        f"including zero. At 10:1 at Hill of Towie, the difference is {towie_cqr_10.difference:+.2f} "
        f"{ci(towie_cqr_10, digits=2)}, with both intervals favoring CQR. Brackets report the 28-day pointwise intervals "
        "(Supplement K3).",
        f"On the recorded CPU, the median fit times across the timed family, scope and branch groups range "
        f"from {runtime.median_fit_s.min():.3f} to {runtime.median_fit_s.max():.3f} s per fold. "
        f"Median batched inference per forecast ranges from {runtime.median_inference_ms.min():.4f} to "
        f"{runtime.median_inference_ms.max():.4f} ms. These single-thread timings cover the new readouts. "
        "Weather arrival, telemetry ingest and the upstream current and scenario services have separate latency budgets.",
    ]
    transfer_table = Table("Held-turbine endpoint forecasts by farm",
                           ("Farm", "Ridge", "Histogram", "Temporal CNN", "LightGBM"),
                           tuple((LABELS[f], *(effect(one(transfer, farm=f, target="endpoint", family=m))
                                                for m in FAMILIES[:4])) for f in FARMS), key="transfer",
                           note="Entries are paired MAE gains and 28-day confidence intervals in degC.")
    neural_table = Table("Held-turbine endpoint neural interventions",
                         ("Farm", "Head", "Uncentered", "Conditional offset", "Decoupled", "Bounded"),
                         tuple((LABELS[f], label, *(f"{one(neural, farm=f, family=m, reference_arm='direct', candidate_arm=a).gain:+.3f}"
                                                   for a in ("uncentered", "conditional_offset", "decoupled", "bounded")))
                               for f in FARMS[:2] for m, label in (("TemporalConvNet", "Temporal CNN"), ("Dense neural head", "Dense"))),
                         key="neural_ablation",
                         note="Positive values indicate MAE gain over the matched direct model, in degC. The pooled offset gives the same forecast as the uncentered anchor.")
    transfer_section = [
        f"Strict transfer preserved {transfer_n} endpoint cases from {verification['held_turbines']} "
        "held turbines. Under LightGBM, the Kelmarsh scenario residual improves on the matched direct "
        f"head by {effect(hold_transfer)} degC. [[tab:transfer]] reports the differences against the "
        "corresponding direct head for each farm and family.",
        f"The Penmanshiel temporal convolution anchor worsens MAE from {pen_conv_transfer.reference:.3f} "
        f"to {pen_conv_transfer.candidate:.3f} degC, with paired effect {effect(pen_conv_transfer)} degC "
        f"and 28-day Holm-adjusted absolute-loss p = {pen_conv_dm.p_holm:.4f}. "
        f"The penalty occurs on all {int(affected_units.gain.lt(0).sum())} held turbines and is "
        f"{-first_parts.gain:.3f} degC in 2023 and {-second_parts.gain:.3f} degC in 2024. "
        f"Splitting absolute error into overprediction and underprediction, anchoring adds "
        f"{overall_parts.added_over:.3f} degC to the former and removes {-overall_parts.added_under:.3f} degC from "
        f"the latter. The raw scenario-anchor bias was {overall_parts.raw_anchor_bias:+.3f} degC and the fitted "
        f"anchored bias is {overall_parts.anchor_bias:+.3f} degC. The dense head also loses "
        f"{-dense_pen.gain:.3f} degC at Penmanshiel ({ci(dense_pen)} for direct minus anchored MAE).",
        transfer_table,
        "We tested four interventions on the same held cases and expanding source folds at Kelmarsh and Penmanshiel. "
        "Each fitted arm used the same two seeds and 14 epochs. A constant source median residual cancels exactly because "
        "the learner centers its target by its training median and restores that median at inference. A conditional "
        "alternative estimates separate source medians in terciles of issued anchor minus issue temperature. The "
        "decoupled arm replaces explicit endpoint locations in the residual inputs while retaining scenario spread, "
        "thermal state and past measurements. The bounded arm maps the learned correction through a smooth cap set "
        "to the source P90 absolute raw-anchor residual at each fit. The held turbine contributes no fitted labels.",
        f"At Penmanshiel, the bounded CNN has an extra overprediction component of {pen_bounded.added_over:.3f} "
        f"degC compared with {overall_parts.added_over:.3f} degC for the standard anchor. The bounded CNN and dense heads "
        f"still lose {-pen_bounded.gain:.3f} and "
        f"{-pen_dense_bounded.gain:.3f} degC against their direct versions. The localized offsets and decoupled inputs "
        "also leave both Penmanshiel heads worse than direct. Differences among the Penmanshiel anchored arms remain "
        "uncertain after Holm adjustment of the absolute-loss tests. Kelmarsh's neural contrasts against direct span "
        "zero under the 28-day blocks. The added overprediction describes the error pattern at Penmanshiel. The "
        "interventions leave its architectural cause unresolved ([[tab:neural_ablation]], Supplement L).",
        neural_table,
        f"On the {held_n} complete held-turbine maxima, histogram boosting gains {effect(kel_hold_max)} degC "
        f"at Kelmarsh and {effect(pen_hold_max)} degC at Penmanshiel. Ridge loses {-pen_ridge_max.gain:.3f} degC "
        "at Penmanshiel and improves at Kelmarsh. At Hill of Towie the peak and endpoint transfer intervals span "
        "zero ([[fig:figure_4_held_turbine]]).",
        Figure("figure_4_held_turbine", "Endpoint and peak errors for held turbines. Thermal and readout fits exclude the held turbine's temperature labels. Bars are 28-day paired intervals. Local temperature at issue remains available."),
    ]
    cross_asset = [
        f"The Barug 40 MVA ONAN transformer has measured GaAs optical winding temperatures. In the fixed "
        f"two-state system, upgrading current improves winding MAE in {int(meps['mean'].gt(0).sum())} of "
        f"{len(meps)} MEPS cycle, clock and winding sensitivity cells. Point gains range from "
        f"{meps['mean'].min():.3f} to {meps['mean'].max():.3f} degC. The cells share cases and measure "
        "robustness to settings on one transformer ([[fig:figure_5_cross_asset]]). Parameters from the short 2023 switching experiment "
        f"give {one(switching, metric='weather').mean_C:.3f} degC MAE on the later rollout compared with "
        f"{one(switching, metric='rolling_rc2_weather').mean_C:.3f} degC using rolling calibration "
        "<<barug_data,baerug_thermal,switching,meps>>.",
        Figure("figure_5_cross_asset", "Secondary physical checks. Barug shows current-upgrade gains for optical winding temperatures under MEPS cycle and clock perturbations. EDP compares current and phase-temperature error gains on four turbines."),
        f"On the EDP phase check, all four turbines gain current accuracy on {edp.matched_dates.min()} common "
        "dates relative to the previous-day current path. Two gain phase-temperature accuracy, and two lose "
        "it. This isolates a downstream response boundary on separate telemetry <<edp_data>>.",
    ]
    discussion = [
        "The study distinguishes two contributions of thermal modeling. With identical predictors, an additive "
        "anchor changes the target the readout learns and can change its inductive bias. For the standalone "
        "forecasts, the mean-path comparison isolates how averaging interacts with the maximum. The inequality "
        "determines the direction of the peak shift. The rolling correction tests whether the shift improves "
        "accuracy beyond an offset estimated from matured cases. It did at Kelmarsh and Penmanshiel. At Hill of "
        "Towie the corrected estimators performed similarly.",
        "Endpoint, peak and ramp errors warrant separate evaluation. Peak underprediction persisted in the hottest "
        "observed cases even when the anchor lowered their MAE. At Penmanshiel, the fitted temporal convolution "
        "anchor moved the aggregate signed bias toward zero and increased absolute error. Its added "
        "overprediction outweighed the reduction in underprediction. The EDP phase-temperature check also shows "
        "that a gain in the upstream current forecast can coexist with higher temperature error.",
        "Interval scores reward both width and coverage. A fixed alarm uses only the upper bound and depends on the "
        "relative costs of missed excursions and false alarms. The percentile thresholds and cost ratios here "
        "describe a telemetry evaluation. An operating threshold would require asset-specific temperature limits, "
        "a validated sensor-to-hotspot mapping and verified intervention costs.",
        "Limitations include three sites, one archived GFS cycle per day, incomplete SCADA periods, "
        "farm-specific sensor labels and empirical rather than deployment calibration. The results reuse "
        "a retrospective archive for mechanism discovery and evaluation, including the rolling bias control. The paired intervals quantify "
        "temporal sampling uncertainty within these farms. Held-turbine independence is restricted to "
        "temperature-label fitting at known farms. The thermal models "
        "are effective responses, and the measured UK channels support no direct estimate of insulation "
        "aging, winding hotspot limits, dynamic rating, or economic returns.",
    ]
    conclusions = [
        "For day-ahead turbine-temperature peaks, averaging simulated maxima can improve accuracy after a rolling "
        "bias correction. The evidence supports that gain at Kelmarsh and Penmanshiel, with uncertainty at Hill "
        "of Towie. Under matched inputs, the value of anchoring also depends on the readout, as shown by the "
        "held-turbine neural penalties at Penmanshiel. For excursion alerts, the paired costs favor different "
        "upper bounds as the relative cost of a miss changes. These results support evaluating the peak estimator, "
        "the forecast model and the alert rule on their respective targets.",
    ]
    return abstract, (
        ("Introduction", introduction),
        ("Materials and methods", ()),
        ("Data and issue-time protocol", methods_data),
        ("Forecast architectures and transfer design", methods_model),
        ("Paired and probabilistic evaluation", methods_eval),
        ("Results", ()),
        ("Within-farm model-family results", perf),
        ("Heating uncertainty and the daily maximum", mechanism),
        ("Operational ramps and prediction intervals", operations),
        ("Held-turbine transfer", transfer_section),
        ("Optical winding and phase-temperature checks", cross_asset),
        ("Discussion and limitations", discussion),
        ("Conclusions", conclusions),
    )
