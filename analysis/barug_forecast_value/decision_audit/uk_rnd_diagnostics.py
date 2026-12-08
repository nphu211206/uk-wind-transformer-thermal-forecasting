"""Diagnose signed driver errors, readout corrections, and year and asset effects."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from uk_multiyear_eval import build_gfs_hourly_for_site, model
from uk_rebuilt_factorial import KEYS
from uk_rebuilt_features import GFS_FILES, LEADS, at_offsets, heat_columns, load_weather
from uk_scada_harmonized import CACHE, END_YEAR, OUTPUT as REBUILT, sha256, write_csv, write_json


OUTPUT = REBUILT.parent / "uk_rnd"
KEY = ["farm", "asset", "origin"]
ORACLES = ("forecast", "observed_heat", "observed_air", "both_observed")


def paired_interval(days, block=14, reps=4000):
    """Bootstrap disjoint calendar blocks, with full farm dates kept together."""
    dates = pd.DatetimeIndex(days.index)
    month = dates.to_period("M")
    w = 1 / pd.Series(1, index=dates).groupby(month).transform("sum").to_numpy()
    gain = float(np.average(days, weights=w))
    block_id = (dates.normalize() - pd.Timestamp("2020-12-28")).days // block
    sums = pd.DataFrame({"weight": w, "total": days.to_numpy() * w}).groupby(block_id).sum()
    if len(sums) < 2:
        return gain, np.nan, np.nan
    rng = np.random.default_rng(1623 + block)
    draws = rng.integers(len(sums), size=(reps, len(sums)))
    samples = sums.total.to_numpy()[draws].sum(axis=1) / sums.weight.to_numpy()[draws].sum(axis=1)
    return gain, *np.quantile(samples, [.025, .975])


def thermal_path(params, t0, air, heat):
    rho, intercept, beta_air, beta_heat = params
    out = np.empty(air.shape)
    t = t0.copy()
    for i in range(air.shape[1]):
        t = rho * t + intercept + beta_air * air[:, i] + beta_heat * heat[:, i] / 1000
        out[:, i] = t
    return out


def day_mean(data, value):
    return data.assign(stat=value).groupby("origin").stat.mean()


def monthly_mean(days):
    return float(days.groupby(days.index.to_period("M")).mean().mean())


def oracle_cases(rebuilt, gfs, previous):
    current = pd.read_parquet(rebuilt / "current_paths.parquet")
    params = pd.read_csv(rebuilt / "rc_2021_coefficients.csv").set_index(["farm", "asset"])
    pairs = previous.merge(current, on=KEY, validate="many_to_one", suffixes=("", "_curr"))
    if len(pairs) != len(previous):
        raise ValueError("Reference forecasts lost their ordered current paths")
    rows = []
    for farm, year in END_YEAR.items():
        weather = build_gfs_hourly_for_site(farm, "wind_10m_ms", gfs)
        hourly = pd.read_parquet(rebuilt / "hourly" / f"{farm}.parquet")
        full_index = pd.date_range("2021-01-01", f"{year + 1}-01-01", freq="h", inclusive="left")
        air = weather.air.reindex(full_index)
        for asset, raw in hourly.groupby("asset"):
            h = raw.set_index("time").reindex(full_index)
            coeff = params.loc[(farm, asset), ["rho", "intercept", "ambient", "heat_per_1000_A2"]].to_numpy(float)
            for target in ("endpoint", "window_max"):
                d = pairs.loc[pairs.farm.eq(farm) & pairs.asset.eq(asset) & pairs.target.eq(target)].copy()
                if d.empty:
                    continue
                positions = full_index.get_indexer(d.origin)
                if (positions < 0).any():
                    raise ValueError("Unaligned origin")
                a_fc, a_obs = (at_offsets(a, positions, LEADS) for a in (air, h.A))
                q_fc, q_obs = (d[heat_columns(c)].to_numpy() for c in ("weather", "observed"))
                obs = at_offsets(h["T"], positions, LEADS)
                readout = (lambda x: x[:, -1]) if target == "endpoint" else (lambda x: x.max(axis=1))
                t0 = h["T"].to_numpy()[positions]
                np.testing.assert_allclose(d.actual, readout(obs), atol=1e-10, rtol=0)
                np.testing.assert_allclose(d.T0, t0, atol=1e-10, rtol=0)
                result = d[KEYS + ["actual", "T0", "direct_early_train", "pure_rc_history", "pure_rc_weather",
                                   "rc_residual_history", "rc_residual_weather", "baseline_hybrid"]].copy()
                match = np.isfinite(a_obs).all(axis=1) & np.isfinite(q_obs).all(axis=1)
                for label, oa, oq in [("forecast", a_fc, q_fc), ("observed_heat", a_fc, q_obs),
                                      ("observed_air", a_obs, q_fc), ("both_observed", a_obs, q_obs)]:
                    result[label] = readout(thermal_path(coeff, t0, oa, oq))
                np.testing.assert_allclose(result.forecast, result.pure_rc_weather, atol=1e-9, rtol=0)
                result["complete_drivers"] = match
                result["issue_air_C"] = h.A.to_numpy()[positions]
                result["issue_wind_ms"] = h.wind.to_numpy()[positions]
                result["future_current_rms_A"] = np.sqrt(q_obs.mean(axis=1))
                result["forecast_air_bias_C"] = (a_fc - a_obs).mean(axis=1)
                result["heat_proxy_bias_A2"] = (q_fc - q_obs).mean(axis=1)
                rows.append(result)
    return pd.concat(rows, ignore_index=True).sort_values(KEYS)


def summarize_oracles(cases):
    rows = []
    for (farm, target), d in cases[cases.complete_drivers].groupby(["farm", "target"]):
        for period, group in [("all", d), *[(str(y), ydata) for y, ydata in d.groupby(d.origin.dt.year)]]:
            for field in ORACLES:
                raw = group.forecast - group.actual
                error = group[field] - group.actual
                day = day_mean(group, raw.abs() - error.abs())
                mean, lo, hi = paired_interval(day)
                rows.append(dict(farm=farm, target=target, year=period, variant=field, pairs=len(group),
                                 bias_C=monthly_mean(day_mean(group, error)),
                                 mae_C=monthly_mean(day_mean(group, error.abs())), gain_C=mean, lo95_C=lo, hi95_C=hi))
    return pd.DataFrame(rows)


def coupling(cases):
    rows = []
    for (farm, target), group in cases.groupby(["farm", "target"]):
        raw = group.pure_rc_weather - group.pure_rc_history
        combined = group.rc_residual_weather - group.rc_residual_history
        slope = np.cov(raw, combined, ddof=1)[0, 1] / raw.var()
        rows.append(dict(farm=farm, target=target, pairs=len(group), mean_absolute_RC_change_C=raw.abs().mean(),
                         mean_absolute_hybrid_change_C=combined.abs().mean(), hybrid_on_RC_change_slope=slope,
                         residual_correction_on_RC_change_slope=slope - 1))
    return pd.DataFrame(rows)


def stratified(cases, baseline):
    left = cases.merge(baseline[KEYS + ["baseline_direct_rebuilt"]], on=KEYS, validate="one_to_one")
    left["legacy_gain"] = (left.baseline_direct_rebuilt - left.actual).abs() - (
        left.baseline_hybrid - left.actual).abs()
    left["factorial_gain"] = (left.direct_early_train - left.actual).abs() - (
        left.rc_residual_weather - left.actual).abs()
    rows = []
    for (farm, target), frame in left.groupby(["farm", "target"]):
        fixed = frame
        if farm == "penmanshiel":
            fixed = fixed[fixed.asset.isin([f"PEN_{i}" for i in range(11, 16)])]
        juldec = fixed[fixed.origin.dt.month.ge(7)]
        subsets = [
            ("year", frame.origin.dt.year, frame),
            ("season", (frame.origin.dt.month % 12 // 3), frame),
            ("turbine", frame.asset, frame),
            ("fixed_JulDec_panel_year", juldec.origin.dt.year, juldec),
            ("air_le_8", frame.issue_air_C.le(8), frame),
            ("wind_ge_12", frame.issue_wind_ms.ge(12), frame),
        ]
        for name, strata, source in subsets:
            for level, group in source.groupby(strata):
                for contrast in ("legacy_gain", "factorial_gain"):
                    day = day_mean(group, group[contrast])
                    mean, lo, hi = paired_interval(day)
                    rows.append(dict(farm=farm, target=target, stratum=name, group=str(level), contrast=contrast,
                                     pairs=len(group), days=len(day), assets=group.asset.nunique(),
                                     mean_C=mean, lo95_C=lo, hi95_C=hi))
    return pd.DataFrame(rows)


def run(rebuilt: Path, cache: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(rebuilt / "factorial_daily.csv.gz", parse_dates=["origin"])
    baseline = pd.read_csv(rebuilt / "baseline_paired_daily.csv.gz", parse_dates=["origin"])
    data = oracle_cases(rebuilt, load_weather(cache), previous)
    data.to_parquet(output / "oracle_diagnostics_daily.parquet", index=False, compression="zstd")
    write_csv(summarize_oracles(data), output / "oracle_driver_diagnostics.csv")
    write_csv(coupling(data), output / "residual_coupling.csv")
    write_csv(stratified(data, baseline[baseline.cohort.eq("both")]), output / "step2_stratified.csv")
    outputs = ("oracle_diagnostics_daily.parquet", "oracle_driver_diagnostics.csv",
               "residual_coupling.csv", "step2_stratified.csv")
    write_json(dict(version=1, reference_experiment_sha256=sha256(rebuilt / "experiment_manifest.json"),
                    code_sha256=sha256(Path(__file__)), nwp={p: sha256(cache / p) for p in GFS_FILES},
                    observed_drivers="For diagnostic swaps only; all fitted coefficients and temperature labels fixed.",
                    interval="Paired 95% disjoint 14-day calendar block bootstrap, equal months and days.",
                    outputs_sha256={p: sha256(output / p) for p in outputs}), output / "diagnostics_manifest.json")
    print(f"Verified and dissected {len(data):,} Step 2 forecasts", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuilt", type=Path, default=REBUILT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--output", type=Path, default=OUTPUT)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        run(args.rebuilt, args.cache, args.output)
