"""Run the rebuilt 12 UTC UK comparison and the matched current-path factorial."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from uk_multiyear_extract import CACHE, RESULTS
from uk_rebuilt_features import (COMMON, CURRENT_STAT, GFS_FILES, ORDERED, START_FEATURES, START_TEST,
                                 heat_columns, model, prepare_all)
from uk_scada_harmonized import END_YEAR, OUTPUT, sha256, write_csv, write_json


KEYS = ["farm", "asset", "origin", "target"]
TARGETS = ("endpoint", "window_max")
AXES = ("direct", "pure_rc", "distlag", "rc_feature", "rc_residual")
SERVICES = ("history", "weather")
LEGACY_DIRECT = "baseline_direct"
LEGACY_HYBRID = "baseline_hybrid"
NO_SERVICE = "direct_no_service"
EARLY_DIRECT = "direct_early_train"
FACTORIAL_MODELS = (NO_SERVICE, EARLY_DIRECT, *(f"{axis}_{service}" for axis in AXES for service in SERVICES))


@dataclass(frozen=True)
class Head:
    features: list[str]
    anchor: str = "T0"
    kind: str = "hgb"
    include_2021: bool = False


def heads_for(target: str, legacy: bool) -> dict[str, Head]:
    state = f"rc_frozen_{target}"
    heads = {LEGACY_DIRECT: Head(ORDERED),
             LEGACY_HYBRID: Head(COMMON + [f"iw_{stat}" for stat in CURRENT_STAT] + [state], anchor=state)}
    if legacy:
        return heads
    heads[EARLY_DIRECT] = Head(ORDERED, include_2021=True)
    for service in SERVICES:
        ordered = ORDERED + heat_columns(service)
        state = f"rc_{service}_{target}"
        heads[f"direct_{service}"] = Head(ordered)
        heads[f"distlag_{service}"] = Head(ordered, kind="ridge")
        heads[f"rc_feature_{service}"] = Head(ordered + [state])
        heads[f"rc_residual_{service}"] = Head(ordered + [state], anchor=state)
    return heads


def head_estimator(head: Head):
    if head.kind == "ridge":
        numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        features = ColumnTransformer([("asset", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [0]),
                                      ("values", numeric, list(range(1, len(head.features))))])
        return make_pipeline(features, Ridge(alpha=20.0))
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=120, max_leaf_nodes=20,
                                         learning_rate=.06, min_samples_leaf=20, l2_regularization=1.,
                                         categorical_features=[0], early_stopping=False, random_state=2026)


def eligibility(frame: pd.DataFrame, target: str):
    inputs = frame.temperature_history_complete & frame.current_history_complete & frame.weather_complete
    if target == "window_max":
        inputs &= frame.past_peak_complete
    return inputs, frame[f"{target}_label_known"]


def score_target(path: Path, farm: str, target: str, legacy: bool):
    started = perf_counter()
    data = pd.read_parquet(path)
    inputs, label = eligibility(data, target)
    data = data.loc[inputs & label].reset_index(drop=True)
    post_2021 = data.origin.ge(START_FEATURES).to_numpy()
    score = data.origin.ge(START_TEST).to_numpy()
    if not score.any():
        raise ValueError(f"No scored origins for {farm}/{target}")
    values = data[target].to_numpy(dtype=float)
    months = data.origin.dt.to_period("M")
    if not legacy:
        recent = data.loc[post_2021]
        past_only = recent.current_fit_cutoff_utc.notna() & recent.current_fit_cutoff_utc.le(recent.origin)
        if not past_only.all():
            raise ValueError(f"Missing or future current features in {farm}/{target}")

    masks, audit = [], []
    for month in months[score].unique():
        mature = data.end_time.lt(month.start_time).to_numpy()
        train = mature & post_2021
        test = months.eq(month).to_numpy()
        latest_label = data.loc[train, "end_time"].max()
        earliest_issue = data.loc[test, "origin"].min()
        if not latest_label < month.start_time <= earliest_issue:
            raise ValueError(f"Temperature fold overlap for {farm}/{target}/{month}")
        masks.append((mature, train, test))
        audit.append(dict(farm=farm, target=target, month=str(month), train_pairs=int(train.sum()),
                          train_pairs_with_2021=int(mature.sum()), scored_pairs=int(test.sum()),
                          max_train_window_end_utc=latest_label, first_scored_origin_utc=earliest_issue))

    estimate = {"actual": values[score]}
    with threadpool_limits(limits=1):
        for name, head in heads_for(target, legacy).items():
            features = data[head.features].to_numpy(dtype=float)
            anchor = data[head.anchor].to_numpy(dtype=float)
            prediction = np.full(len(data), np.nan)
            for mature, train, test in masks:
                if head.include_2021:
                    train = mature
                pred = head_estimator(head).fit(features[train], (values - anchor)[train]).predict(features[test])
                prediction[test] = anchor[test] + pred
            estimate[name] = prediction[score]
    if not legacy:
        estimate[NO_SERVICE] = estimate[LEGACY_DIRECT]
        for service in SERVICES:
            estimate[f"pure_rc_{service}"] = data.loc[score, f"rc_{service}_{target}"].to_numpy()
    if not np.isfinite(np.column_stack(list(estimate.values()))).all():
        raise ValueError(f"Nonfinite model predictions for {farm}/{target}")
    out = data.loc[score, ["farm", "asset", "origin", "end_time", "nwp_init_utc", "T0",
                           "current_fit_cutoff_utc"]].reset_index(drop=True)
    out["target"] = target
    print(f"Scored {farm}/{target}: {len(out):,} pairs in {perf_counter() - started:.1f} s", flush=True)
    return pd.concat([out, pd.DataFrame(estimate)], axis=1), audit


def legacy_scores() -> pd.DataFrame:
    direct = pd.read_csv(RESULTS / "uk_ordered_direct_daily.csv.gz", parse_dates=["origin"])
    hybrid = pd.read_csv(RESULTS / "uk_matched_current_daily.csv.gz", parse_dates=["origin"])
    paired = direct[KEYS + ["actual", "pred"]].merge(hybrid[KEYS + ["actual", "hybrid_weather"]], on=KEYS,
                                                   how="outer", indicator=True, validate="one_to_one")
    if not paired._merge.eq("both").all():
        raise ValueError("Legacy point forecasts differ in case membership")
    np.testing.assert_array_equal(paired.actual_x, paired.actual_y)
    return paired.rename(columns={"actual_x": "actual", "pred": LEGACY_DIRECT,
                                  "hybrid_weather": LEGACY_HYBRID})[KEYS + ["actual", LEGACY_DIRECT, LEGACY_HYBRID]]


def verify_legacy(modelled: pd.DataFrame, reference: pd.DataFrame, output: Path, elapsed: float) -> None:
    joined = modelled.merge(reference, on=KEYS, how="outer", validate="one_to_one", indicator=True,
                            suffixes=("_rerun", "_saved"))
    if not joined._merge.eq("both").all():
        raise ValueError(f"Legacy replay key mismatch: {joined._merge.value_counts().to_dict()}")
    differences = {}
    for name in ("actual", LEGACY_DIRECT, LEGACY_HYBRID):
        rerun, saved = joined[f"{name}_rerun"], joined[f"{name}_saved"]
        np.testing.assert_allclose(rerun, saved, atol=1e-9, rtol=0, err_msg=f"Legacy replay {name}")
        differences[name] = float((rerun - saved).abs().max())
    write_json(dict(pairs=len(joined), max_absolute_difference_C=differences, elapsed_seconds=round(elapsed, 3)),
               output / "legacy_replay_verified.json")
    print(f"Legacy replay verified on {len(joined):,} scored forecast pairs", flush=True)


def loss_by_day(data: pd.DataFrame, values: pd.DataFrame) -> pd.DataFrame:
    combined = values.assign(origin=data.origin.to_numpy())
    by_day = combined.groupby("origin", as_index=False).mean()
    by_day["month"] = by_day.origin.dt.strftime("%Y-%m")
    return by_day


def paired_stats(data: pd.DataFrame, day: pd.DataFrame, contrast: str) -> dict:
    lo, hi = model.block_interval(day, contrast, 7)
    return dict(pairs=len(data), days=len(day), months=int(day.month.nunique()),
                gain_C=day.groupby("month")[contrast].mean().mean(), lo95_C=lo, hi95_C=hi)


def baseline_results(rebuilt: pd.DataFrame, legacy: pd.DataFrame, output: Path):
    keys = KEYS + ["actual"]
    pairs = rebuilt[keys + [LEGACY_DIRECT, LEGACY_HYBRID]].merge(
        legacy, on=KEYS, how="outer", validate="one_to_one", indicator="cohort", suffixes=("_rebuilt", "_legacy"))
    paired = pairs[pairs.cohort.eq("both")].copy()
    coverage = pairs.groupby(["farm", "target"], as_index=False).cohort.value_counts().rename(columns={"count": "pairs"})
    coverage["cohort"] = coverage.cohort.cat.rename_categories({"both": "common", "left_only": "rebuilt_only",
                                                               "right_only": "legacy_only"})
    coverage = coverage.sort_values(["farm", "target", "cohort"])
    label_diff = (paired.actual_rebuilt - paired.actual_legacy).abs()
    key = [paired.farm, paired.target]
    labels = label_diff.groupby(key).agg(common_pairs="size", mean_abs_label_change_C="mean",
                                          max_abs_label_change_C="max")
    labels["labels_changed_gt_0p01_C"] = label_diff.gt(.01).groupby(key).sum()

    def common(version: str, truth: str) -> pd.DataFrame:
        return paired[KEYS].assign(actual=paired[f"actual_{truth}"],
                                   baseline_direct=paired[f"{LEGACY_DIRECT}_{version}"],
                                   baseline_hybrid=paired[f"{LEGACY_HYBRID}_{version}"])

    cohorts = {"legacy_full": legacy, "legacy_common_legacy_labels": common("legacy", "legacy"),
               "legacy_common_rebuilt_labels": common("legacy", "rebuilt"),
               "rebuilt_common": common("rebuilt", "rebuilt"), "rebuilt_full": rebuilt}
    summaries = []
    for name, cohort in cohorts.items():
        for (farm, target), site in cohort.groupby(["farm", "target"]):
            periods = [("all", site), *((str(y), rows) for y, rows in site.groupby(site.origin.dt.year))]
            for period, data in periods:
                err = data[[LEGACY_DIRECT, LEGACY_HYBRID]].sub(data.actual, axis=0).abs()
                err["gain"] = err[LEGACY_DIRECT] - err[LEGACY_HYBRID]
                day = loss_by_day(data, err)
                mae = day.groupby("month")[[LEGACY_DIRECT, LEGACY_HYBRID]].mean().mean()
                summaries.append(dict(farm=farm, target=target, cohort=name, period=period,
                                      direct_mae_C=mae[LEGACY_DIRECT], hybrid_mae_C=mae[LEGACY_HYBRID],
                                      **paired_stats(data, day, "gain")))
    scope = paired[KEYS].assign(in_legacy_cohort=True)
    rebuilt = rebuilt.merge(scope, on=KEYS, how="left", validate="one_to_one")
    rebuilt["in_legacy_cohort"] = rebuilt.in_legacy_cohort.eq(True)
    write_csv(pairs.sort_values(KEYS), output / "baseline_paired_daily.csv.gz")
    write_csv(coverage, output / "baseline_cohort_sizes.csv")
    write_csv(labels.reset_index(), output / "baseline_label_changes.csv")
    write_csv(pd.DataFrame(summaries), output / "baseline_comparison.csv")
    return rebuilt


def factorial_results(rebuilt: pd.DataFrame, output: Path) -> None:
    mae_rows, contrast_rows = [], []
    alternatives = [(NO_SERVICE, EARLY_DIRECT, "early_training", "")]
    for axis in AXES:
        alternatives.append((f"{axis}_history", f"{axis}_weather", "weather_current_upgrade", axis))
    for service in SERVICES:
        alternatives.extend((f"{base}_{service}", f"{new}_{service}", "architecture", service) for base, new in (
            ("direct", "rc_feature"), ("rc_feature", "rc_residual"), ("direct", "rc_residual"),
            ("distlag", "rc_residual"), ("pure_rc", "rc_residual")))
    for name, cohort in [("rebuilt_full", rebuilt), ("rebuilt_common", rebuilt[rebuilt.in_legacy_cohort])]:
        for (farm, target), data in cohort.groupby(["farm", "target"]):
            signed = data[list(FACTORIAL_MODELS)].sub(data.actual, axis=0)
            errors = signed.abs()
            deltas = {tag: errors[NO_SERVICE] - errors[tag] for tag in FACTORIAL_MODELS}
            inter = {axis: ((errors[f"{axis}_history"] - errors[f"{axis}_weather"]) -
                            (errors.direct_history - errors.direct_weather)) for axis in ("rc_feature", "rc_residual")}
            diffs = {f"{base}__{new}": errors[base] - errors[new] for base, new, _, _ in alternatives}
            day = loss_by_day(data, pd.DataFrame({**deltas, **inter, **diffs}))
            maes = loss_by_day(data, errors).groupby("month").mean(numeric_only=True).mean()
            biases = loss_by_day(data, signed).groupby("month").mean(numeric_only=True).mean()
            common = dict(farm=farm, target=target, cohort=name)
            for tag in FACTORIAL_MODELS:
                mae_rows.append(dict(**common, model=tag, mae_C=maes[tag], bias_C=biases[tag],
                                     **paired_stats(data, day, tag)))
            for base, new, category, detail in alternatives:
                contrast_rows.append(dict(**common, category=category, detail=detail, reference=base, treatment=new,
                                          **paired_stats(data, day, f"{base}__{new}")))
            for axis in inter:
                contrast_rows.append(dict(**common, category="current_upgrade_interaction", detail=axis,
                                          reference="direct_weather_minus_history_upgrade",
                                          treatment=f"{axis}_weather_minus_history_upgrade",
                                          **paired_stats(data, day, axis)))
    write_csv(pd.DataFrame(mae_rows), output / "factorial_model_scores.csv")
    write_csv(pd.DataFrame(contrast_rows), output / "factorial_contrasts.csv")
    write_csv(rebuilt[KEYS + ["end_time", "nwp_init_utc", "current_fit_cutoff_utc", "T0", "actual", "in_legacy_cohort",
                              LEGACY_HYBRID, *FACTORIAL_MODELS]].sort_values(KEYS), output / "factorial_daily.csv.gz")


def write_availability_and_paths(stage: Path, final: Path, rebuilt: pd.DataFrame) -> None:
    scada = pd.read_csv(final / "scada_asset_month_availability.csv", dtype={"month": str})
    current, rows = [], []
    for farm in END_YEAR:
        frame = pd.read_parquet(stage / f"{farm}.parquet")
        forecasts = frame.loc[frame.current_fit_cutoff_utc.notna()]
        columns = ["farm", "asset", "origin", "end_time", "nwp_init_utc", "current_fit_cutoff_utc"]
        current.append(forecasts[columns + [c for tag in (*SERVICES, "observed") for c in heat_columns(tag)]])
        frame = frame.loc[frame.origin.ge(START_TEST)].copy()
        frame["month"] = frame.origin.dt.strftime("%Y-%m")
        for target in TARGETS:
            inputs, labels = eligibility(frame, target)
            counts = frame.assign(expected_origins=1, issue_inputs_available=inputs, target_available=labels,
                                  eligible_for_scoring=inputs & labels).groupby(["farm", "asset", "month"], as_index=False)[
                ["expected_origins", "origin_T_known", "temperature_history_complete", "current_history_complete",
                 "past_peak_complete", "weather_complete", "issue_inputs_available", "target_available",
                 "eligible_for_scoring"]].sum()
            rows.append(counts.assign(target=target))
    counts = pd.concat(rows, ignore_index=True)
    scored = rebuilt.assign(month=rebuilt.origin.dt.strftime("%Y-%m")).groupby(["farm", "asset", "month", "target"],
                      as_index=False).agg(scored_origins=("actual", "size"), common_origins=("in_legacy_cohort", "sum"))
    counts = counts.merge(scored, on=["farm", "asset", "month", "target"], how="left", validate="one_to_one")
    for col in ["scored_origins", "common_origins"]:
        counts[col] = counts[col].fillna(0).astype(int)
    np.testing.assert_array_equal(counts.eligible_for_scoring, counts.scored_origins)
    counts = counts.merge(scada, on=["farm", "asset", "month"], how="left", validate="many_to_one")
    if counts.expected_hours.isna().any():
        raise ValueError("Missing SCADA month in scored availability audit")
    write_csv(counts, final / "forecast_asset_month_availability.csv")
    pending = final / "current_paths.pending"
    pd.concat(current, ignore_index=True).to_parquet(pending, index=False, compression="zstd")
    pending.replace(final / "current_paths.parquet")


def run(cache: Path, output: Path, workers: int, legacy: bool):
    started = perf_counter()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix="_uk_models_") as directory:
        stage = Path(directory).resolve()
        if stage.parent != output:
            raise ValueError(f"Scratch path outside output: {stage}")
        jobs, models, audit = {}, [], []
        with ProcessPoolExecutor(max_workers=workers) as pool:
            prepare_all(cache, output, stage, pool, legacy)
            for farm in END_YEAR:
                for target in TARGETS:
                    future = pool.submit(score_target, stage / f"{farm}.parquet", farm, target, legacy)
                    jobs[future] = (farm, target)
            for future in as_completed(jobs):
                score, folds = future.result()
                models.append(score)
                audit.extend(folds)
        all_scores = pd.concat(models, ignore_index=True).sort_values(KEYS)
        original = legacy_scores()
        if legacy:
            verify_legacy(all_scores, original, output, perf_counter() - started)
            return
        rebuilt = baseline_results(all_scores, original, output)
        factorial_results(rebuilt, output)
        write_availability_and_paths(stage, output, rebuilt)
        write_csv(pd.DataFrame(audit).sort_values(["farm", "target", "month"]), output / "temperature_folds.csv")
    products = ("baseline_paired_daily.csv.gz", "baseline_cohort_sizes.csv", "baseline_label_changes.csv",
                "baseline_comparison.csv", "factorial_model_scores.csv", "factorial_contrasts.csv", "factorial_daily.csv.gz",
                "forecast_asset_month_availability.csv", "current_oof_folds.csv", "current_paths.parquet",
                "temperature_folds.csv", "rc_2021_coefficients.csv")
    write_json(dict(version=1, python=sys.version.split()[0],
                    packages={pkg: version(pkg) for pkg in ["numpy", "pandas", "scikit-learn", "scipy", "pyarrow"]},
                    scada_manifest_sha256=sha256(output / "scada_manifest.json"),
                    gfs_files={name: sha256(cache / name) for name in GFS_FILES},
                    legacy_forecasts={name: sha256(RESULTS / name) for name in
                                      ("uk_ordered_direct_daily.csv.gz", "uk_matched_current_daily.csv.gz")},
                    issue_hour_utc=12, nwp_cycle_hour_utc=0, nwp_forecast_hour_range=[13, 36],
                    nwp_publication_latency="00 UTC files assumed published by 12 UTC; valid hours retained per issue",
                    scada_availability="Last completed hourly observations assumed available at their UTC end labels",
                    horizons=[24], first_test_day=str(START_TEST.date()),
                    downstream_training="Monthly expanding; window end strictly before fold start. Early direct adds 2021.",
                    upstream_factorial_training="Quarterly expanding per asset, matched lead rows; dated OOF forecasts.",
                    upstream_baseline_training="Per asset, fit once using 2021; same settings as the saved comparison.",
                    ridge_alpha=20.0, rc_fit_end_exclusive_utc=str(START_FEATURES),
                    model_score_gain="Positive is lower MAE compared with direct_no_service; equal months and days.",
                    baseline_gain="Positive is lower MAE for the compact hybrid versus the ordered 74-feature direct HGB.",
                    bootstrap="2,500 seven-day calendar-block draws within each month, paired at the farm-date level.",
                    outputs_sha256={name: sha256(output / name) for name in products},
                    code_sha256={name: sha256(Path(__file__).with_name(name)) for name in
                                 (Path(__file__).name, "uk_rebuilt_features.py", "uk_scada_harmonized.py")},
                    elapsed_seconds=round(perf_counter() - started, 3)), output / "experiment_manifest.json")
    print(f"Saved harmonized comparison and factorial in {perf_counter() - started:.1f} s to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--legacy-replay", action="store_true", help="Refit legacy inputs and verify saved pairs")
    args = parser.parse_args()
    run(args.cache, args.output, args.workers, args.legacy_replay)
