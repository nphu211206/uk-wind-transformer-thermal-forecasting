"""Propagate coherent forcing and assimilated thermal states on the v2 cases."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

from uk_rebuilt_features import at_offsets
from uk_rnd_physics import AIR, reindex_asset
from uk_rnd_v2_common import HOLDOUT, model, point_summary, predict
from uk_rnd_v2_thermal import CONFIGS, cooling, target_values
from uk_rnd_v3_common import (CASE, KEY, LEADS, OUTPUT, TARGETS, THERMAL_PARAMS, V1, V2,
                              ThermalReplay, array, common_panel, exact_match, hcols, record_stage, save_table)
from uk_rnd_v3_forcing import HEAT_METHODS, shuffled
from uk_scada_harmonized import END_YEAR


KNOTS = (3, 6, 12, 18, 24)
STATES = ("static_state", "wind_state")
DISTRIBUTION = ("coherent", "shuffled", "wind_coherent", "wind_shuffled")
DISTRIBUTION_FIELDS = ("p10", "p50", "p90", "mean")
PROJECTION = ("projection_median", "projection_mean")
ISSUED_FITS = (("forecast_static", (4., 16., 0., 2)), ("forecast_wind", (4., 16., .15, 2)))


def load_forecasts(output, farm, d):
    paths = pd.read_parquet(output / f"forcing_paths_{farm}.parquet")
    joined = d[KEY].merge(paths, on=KEY, how="left", validate="one_to_one")
    if joined.ensemble_row.isna().any() or not joined[KEY].equals(d[KEY]):
        raise ValueError("Forcing and temperature issues differ")
    with np.load(output / f"forcing_draws_{farm}.npz", allow_pickle=False) as store:
        rows = joined.ensemble_row.to_numpy(dtype=int)
        wind, heat = (store[tag][rows].astype(float) for tag in ("wind", "heat"))
    return joined, wind, heat


def history_inputs(d, farm):
    """The last 24 telemetry intervals end no later than the issue timestamp."""
    raw = pd.read_parquet(V1 / f"scada_{farm}_delay0.parquet", columns=["asset", "time", "Q1", "A", "wind"])
    values = np.empty((len(d), len(LEADS), 3))
    for asset, group in raw.groupby("asset", sort=False):
        use = d.asset.eq(asset).to_numpy()
        h = reindex_asset(group, pd.Timestamp(END_YEAR[farm] + 1, 1, 1))
        at = h.index.get_indexer(d.loc[use, "origin"])
        if (at < 0).any():
            raise ValueError("Thermal issue outside telemetry grid")
        for i, (field, scale) in enumerate((("Q1", 1e6), ("A", 1.), ("wind", 1.))):
            values[use, :, i] = at_offsets(h[field], at, range(-23, 1)) / scale
    now = d[["I0_sq", "A0", "W0"]].to_numpy() / np.array([1e6, 1., 1.])
    out = np.empty_like(values)
    out[:, 0] = np.where(np.isfinite(values[:, 0]), values[:, 0], now)
    for n in range(1, len(LEADS)):
        out[:, n] = np.where(np.isfinite(values[:, n]), values[:, n], out[:, n - 1])
    return out


def init_modes(config, params, observed, history):
    """Filter prior forcing, then assimilate the issue temperature exactly."""
    tau_f, tau_s, gamma, modes = CONFIGS[config]
    heat, air, wind = history.transpose(2, 0, 1)
    g = cooling(wind, gamma)
    offset, ambient, *heat_gains = params
    z = np.empty((len(observed), modes))
    for j, tau in enumerate((tau_f, tau_s)[:modes]):
        equilibrium = (offset / modes + heat_gains[j] * heat) / g + ambient * air / modes
        value = equilibrium[:, 0].copy()
        rate = np.exp(-g / tau)
        for k in range(1, len(LEADS)):
            value = rate[:, k] * value + (1 - rate[:, k]) * equilibrium[:, k]
        z[:, j] = value
    return z + (observed - z.sum(axis=1))[:, None] / modes


def state_path(config, params, initial, air, wind, heat):
    """Forecast with mode-specific initial states and exact one-hour integration."""
    tau_f, tau_s, gamma, modes = CONFIGS[config]
    offset, ambient, *gain = params
    width = heat.ndim - 2
    g = cooling(wind, gamma)
    if width and g.ndim == 2:
        g = g[:, None, :]
    a = air if air.ndim == heat.ndim else air[:, None, :]
    states = np.empty((*heat.shape, modes))
    for j, tau in enumerate((tau_f, tau_s)[:modes]):
        z = initial[:, j].copy()
        if width:
            z = z[:, None]
        rate = np.exp(-g / tau)
        steady = (offset / modes + gain[j] * heat) / g + ambient * a / modes
        for hour in range(heat.shape[-1]):
            z = rate[..., hour] * z + (1 - rate[..., hour]) * steady[..., hour]
            states[..., hour, j] = z
    return states


def endpoint_delta(config, params, difference):
    """Exact endpoint response to heat perturbations for fixed conductance."""
    tau_f, tau_s, gamma, modes = CONFIGS[config]
    if gamma:
        raise ValueError("The fixed-conductance response requires gamma = 0")
    keep = np.asarray([np.exp(-1 / tau) for tau in (tau_f, tau_s)[:modes]])
    kernel = (params[2:2 + modes, None] * (1 - keep[:, None]) * keep[:, None] ** (len(LEADS) - LEADS)).sum(axis=0)
    return difference @ kernel


def target_distribution(result, tag, path, target, at):
    values = path[..., -1] if target == "endpoint" else path.max(axis=-1)
    for suffix, level in zip(DISTRIBUTION_FIELDS[:3], (.1, .5, .9)):
        result[f"{tag}_{suffix}_{target}"][at] = np.quantile(values, level, axis=1)
    result[f"{tag}_mean_{target}"][at] = values.mean(axis=1)


def recentered_draws(wind, heat, point_w, point_q, cap):
    """Use the moment blend for location and keep the joint donor deviations."""
    w = (point_w[:, None, :] + wind - wind.mean(axis=1, keepdims=True)).clip(0, 40)
    q = np.maximum(0, np.minimum(point_q[:, None, :] + heat - heat.mean(axis=1, keepdims=True), cap[:, None, None]))
    return w, q


def state_features(data, history, paths, wind, heat, thermal):
    n = len(data)
    q = array(paths, "q_moment_blend")
    w = array(paths, "wind_issued")
    w_shuffled, q_shuffled = shuffled(wind, heat)
    result = {f"{name}_{target}": np.empty(n) for name in (*STATES, *(f"{dist}_{field}"
                                  for dist in DISTRIBUTION for field in DISTRIBUTION_FIELDS)) for target in TARGETS}
    diag = ["mode_fast_initial", "ambient_gain", "fast_tau", "slow_tau", "wind_gamma"]
    result.update({name: np.empty(n) for name in diag})
    for hour in KNOTS:
        for tag in ("static", "wind", "heated", "slow"):
            result[f"{tag}_at{hour:02d}"] = np.empty(n)
    for (asset, period, _), at in thermal.jobs("endpoint", "free_two").items():
        air, heat_now, wind_now = thermal.local_air[at], q[at], w[at]
        init_temp = thermal.initial[at]
        for tag, kind in zip(STATES, ("free_two", "wind_two")):
            fit = thermal.fits.loc[(asset, period.start_time, kind)]
            config = int(fit.config)
            params = fit[THERMAL_PARAMS].to_numpy(dtype=float)
            start = init_modes(config, params, init_temp, history[at])
            temp = state_path(config, params, start, air, wind_now, heat_now)
            total = temp.sum(axis=-1)
            for target in TARGETS:
                result[f"{tag}_{target}"][at] = target_values(total, target)
            if kind == "free_two":
                scenario_paths = [("coherent", wind[at], heat[at]), ("shuffled", w_shuffled[at], q_shuffled[at])]
                no_heat = state_path(config, params, start, air, wind_now, np.zeros_like(heat_now)).sum(axis=-1)
                for hour in KNOTS:
                    result[f"static_at{hour:02d}"][at] = total[:, hour - 1]
                    result[f"heated_at{hour:02d}"][at] = total[:, hour - 1] - no_heat[:, hour - 1]
                    result[f"slow_at{hour:02d}"][at] = temp[:, hour - 1, -1]
                result["mode_fast_initial"][at] = start[:, 0] - init_temp / 2
                result["ambient_gain"][at] = params[1]
                result["fast_tau"][at], result["slow_tau"][at] = CONFIGS[config][:2]
            else:
                scenario_paths = [("wind_coherent", wind[at], heat[at]),
                                  ("wind_shuffled", w_shuffled[at], q_shuffled[at])]
                result["wind_gamma"][at] = CONFIGS[config][2]
                for hour in KNOTS:
                    result[f"wind_at{hour:02d}"][at] = total[:, hour - 1]
            for name, wind_paths, heat_paths in scenario_paths:
                fan = state_path(config, params, start, air, wind_paths, heat_paths).sum(axis=-1)
                for target in TARGETS:
                    target_distribution(result, name, fan, target, at)
    return result


def heat_projection(data, thermal, cap, target, observed, geometry, issued):
    """Apply the target-specific loss directly to the RC response to heat."""
    zero = target_values(thermal.path(target, heat=np.zeros_like(observed)), target)
    oracle = target_values(thermal.path(target, heat=observed), target)
    maxheat = target_values(thermal.path(target, heat=np.broadcast_to(cap[:, None], observed.shape)), target)
    cols = ["asset_idx", "T0", "A0", "W0", "I0_sq", "I_roll6", "doy_sin", "doy_cos", "dT_6h", "setpoint_issue"]
    structures = np.column_stack([geometry[f"{kind}_at{hour:02d}"] for kind in ("static", "wind", "heated", "slow")
                                  for hour in KNOTS])
    summary = np.column_stack([geometry[f"{tag}_block_{h}"] for tag in ("energy", "moment", "wind") for h in range(1, 5)])
    x = np.column_stack([data[cols].to_numpy(), structures, summary, zero, maxheat, issued]).astype("float32")
    label = np.maximum(0, oracle - zero)
    paths = {k: issued.copy() for k in PROJECTION}
    timeline = data.origin.dt.to_period("Q")
    audit = []
    for q in sorted(timeline.unique()):
        cut = q.start_time
        past = data.end_time.lt(cut).to_numpy() & np.isfinite(label)
        use = timeline.eq(q).to_numpy()
        if past.sum() < 75:
            continue
        for tag, objective in zip(PROJECTION, ("regression_l1", "regression")):
            learner = model((105, 23, 50, .065, 12.), objective=objective).fit(
                x[past], label[past], categorical_feature=[0])
            new = zero[use] + predict(learner, x[use])
            paths[tag][use] = np.clip(new, zero[use], maxheat[use])
        audit.append(dict(farm=data.farm.iloc[0], target=target, fit_cutoff_utc=cut,
                          max_train_end_utc=data.loc[past, "end_time"].max(), first_issue_utc=data.loc[use, "origin"].min(),
                          fit_cases=int(past.sum()), forecast_cases=int(use.sum())))
    return paths, audit


def calibrate_on_issued_paths(data, thermal, history, wind, heat, state):
    """Fit the same positive thermal model on the kind of inputs used at issue."""
    clock = data.origin.dt.to_period("Q")
    truth = np.column_stack([data.T0 + data.ramp6, data.endpoint])
    fit_hours = np.array([5, 23])
    trace = []
    for name, shape in ISSUED_FITS:
        config = CONFIGS.index(shape)
        basis = np.vstack([np.zeros((1, 4)), np.eye(4)])
        response = np.stack([
            state_path(config, p, init_modes(config, p, thermal.initial, history),
                       thermal.local_air, wind, heat).sum(axis=-1)
            for p in basis
        ], axis=-1)
        offset = response[:, :, 0]
        design = response[:, :, 1:] - offset[:, :, None]
        observed = truth - offset[:, fit_hours]
        for target in TARGETS:
            state[f"{name}_{target}"] = state[f"static_state_{target}"].copy()
        for quarter in sorted(clock.unique()):
            cut = quarter.start_time
            learn = data.end_time.lt(cut).to_numpy()[:, None] & np.isfinite(observed)
            use = clock.eq(quarter).to_numpy()
            if learn.sum() < 180:
                continue
            age = (cut - data.end_time).dt.days.to_numpy().clip(0)
            scale = np.sqrt(.35 + .65 * np.exp2(-age / 365.))
            matrix = (design[:, fit_hours] * scale[:, None, None])[learn]
            labels = (observed * scale[:, None])[learn]
            # The bounded solve is small even when daily histories expand.
            gram, cross = matrix.T @ matrix, matrix.T @ labels
            values, vectors = np.linalg.eigh(gram)
            ok = values > 1e-10
            rotation = vectors[:, ok].T
            root = np.sqrt(values[ok])
            p = lsq_linear(rotation * root[:, None], (rotation @ cross) / root,
                           bounds=([-80, 0, 0, 0], [120, 1.6, 200, 200]), method="bvls").x
            path = offset[use] + design[use] @ p
            for target in TARGETS:
                state[f"{name}_{target}"][use] = target_values(path, target)
            trace.append(dict(farm=thermal.farm, fit_cutoff_utc=cut,
                              max_train_end_utc=data.loc[learn.any(axis=1), "end_time"].max(),
                              first_issue_utc=data.loc[use, "origin"].min(), model=name,
                              cal_pairs=int(learn.sum()), ambient_gain=p[1], heat_fast=p[2], heat_slow=p[3]))
    return trace


def build_farm(output, farm, panel, oracle):
    start = perf_counter()
    data = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet").sort_values(["origin", "asset"]).reset_index(drop=True)
    joined, wind, heat = load_forecasts(output, farm, data)
    caps = pd.read_csv(output / "forcing_folds.csv", parse_dates=["fit_cutoff_utc"])
    cap = caps.loc[caps.farm.eq(farm)].set_index("fit_cutoff_utc").forecast_cap_A2_per_million
    cap = cap.reindex(data.origin.dt.to_period("Q").dt.start_time).to_numpy()
    w, q = (array(joined, tag) for tag in ("wind_issued", "q_moment_blend"))
    wind, heat = recentered_draws(wind, heat, w, q, cap)
    thermal = ThermalReplay(data, farm)
    history = history_inputs(data, farm)
    state = state_features(data, history, joined, wind, heat, thermal)
    issued_folds = calibrate_on_issued_paths(data, thermal, history, w, q, state)
    results = data[KEY].copy()
    measured = pd.read_parquet(output / f"realized_drivers_{farm}.parquet", columns=[*KEY, *hcols("heat")])
    realized = data[KEY].merge(measured, on=KEY, how="left", validate="one_to_one")
    observed = array(realized, "heat")
    columns, projection_folds = {}, []
    for tag, field in (("energy", "q_energy"), ("moment", "q_moment_blend"), ("wind", "wind_issued")):
        x = array(joined, field)
        for i, block in enumerate(x.reshape(-1, 4, 6).mean(axis=2).T):
            state[f"{tag}_block_{i + 1}"] = block
    for target in TARGETS:
        pure = target_values(thermal.path(target), target)
        np.testing.assert_allclose(pure, data[f"physics_new_{target}"], atol=1e-8, rtol=0)
        columns[f"v2_point_{target}"] = pure
        for name in HEAT_METHODS:
            columns[f"{name}_{target}"] = target_values(
                thermal.path(target, heat=array(joined, "q_" + name)), target)
        columns[f"v3_wind_only_{target}"] = target_values(thermal.path(target, wind=w), target)
        columns[f"v3_joint_{target}"] = target_values(thermal.path(target, wind=w, heat=q), target)
        projection, folds = heat_projection(data, thermal, cap, target, observed, state, columns[f"moment_blend_{target}"])
        columns.update({f"{tag}_{target}": p for tag, p in projection.items()})
        projection_folds.extend(folds)
        state[f"joint_anchor_{target}"] = .5 * (columns[f"v3_joint_{target}"] + state[f"coherent_p50_{target}"])
        state[f"shuffled_anchor_{target}"] = .5 * (columns[f"v3_joint_{target}"] + state[f"shuffled_p50_{target}"])
    results = pd.concat([results, pd.DataFrame(columns | state)], axis=1)
    cases = []
    for target in TARGETS:
        ref = panel.loc[panel.target.eq(target), [*CASE, "actual", "hot_threshold_C"]]
        renamed = {name: name.removesuffix(f"_{target}") for name in columns | state if name.endswith(f"_{target}")}
        current = results[[*KEY, *renamed]].rename(columns=renamed)
        frame = ref.merge(current, on=KEY, validate="one_to_one")
        exact_match(ref, frame, CASE)
        o = oracle.loc[oracle.target.eq(target), [*CASE, "actual_heat"]]
        cases.append(frame.merge(o, on=CASE, how="left", validate="one_to_one"))
    path = save_table(results, output / f"state_features_{farm}.parquet")
    print(f"V3 thermal states {farm}: {len(results):,} rolling issues in {perf_counter()-start:.1f}s", flush=True)
    return path, pd.concat(cases, ignore_index=True), projection_folds, issued_folds


def score_cases(data):
    comparisons = [("v2_point", tag) for tag in (*HEAT_METHODS, "v3_wind_only", "v3_joint", *STATES,
                                                *PROJECTION, "coherent_p50", "shuffled_p50", "wind_coherent_p50",
                                                "joint_anchor", "forecast_static", "forecast_wind")]
    comparisons += [("static_state", "wind_state"), ("coherent_p50", "wind_coherent_p50"),
                    ("shuffled_p50", "coherent_p50"), ("context_mean", "energy"), ("context_median", "context_mean"),
                    ("local_mean", "context_mean"), ("forecast_static", "forecast_wind"),
                    ("static_state", "forecast_static"), ("wind_state", "forecast_wind")]
    rows = []
    for (farm, target), group in data.groupby(["farm", "target"]):
        for label, d in [("all", group), ("forcing_complete", group[group.actual_heat.notna()]),
                         ("2022H2", group[group.origin.lt("2023-01-01")]),
                         ("2024_onward", group[group.origin.ge(HOLDOUT)]),
                         ("hot_tail", group[group.actual.ge(group.hot_threshold_C)])]:
            for a, b in comparisons:
                rows.append(dict(farm=farm, target=target, cohort=label, reference_model=a, candidate_model=b,
                                 **point_summary(d, d.actual, d[a], d[b])))
    return pd.DataFrame(rows)


def worker(output, farm, panel, oracle):
    with threadpool_limits(limits=1):
        return build_farm(output, farm, panel, oracle)


def run(output, workers):
    panel = common_panel()
    oracle = pd.read_parquet(V2 / "oracle_daily.parquet", columns=[*CASE, "actual_heat"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(worker, output, farm, panel[panel.farm.eq(farm)], oracle[oracle.farm.eq(farm)])
                 for farm in END_YEAR]
        result = [task.result() for task in tasks]
    files = [p[0] for p in result]
    cases = pd.concat([p[1] for p in result], ignore_index=True)
    exact_match(panel, cases, CASE)
    files += [save_table(cases.sort_values(CASE), output / "thermal_daily.parquet"),
              save_table(score_cases(cases), output / "state_scores.csv"),
              save_table(pd.DataFrame(row for p in result for row in p[2]), output / "projection_folds.csv"),
              save_table(pd.DataFrame(row for p in result for row in p[3]), output / "issued_thermal_folds.csv")]
    record_stage(output, "states", files, [__file__, "uk_rnd_v3_forcing.py", "uk_rnd_v2_thermal.py",
                                           "uk_rnd_diagnostics.py"], ("forcing",),
                 dict(thermal_parameters="Frozen v2 prior-only coefficients. Every replay retains the v2 issue temperature.",
                      assimilation="Use 24 hours of issue-lagged ambient, wind and heat to estimate the fast/slow split. "
                                   "Nudge both modes so their sum equals the observed issue temperature.",
                      coherent="Recenter wind and heat scenario draws on the v3 issued forecasts. Preserve paired innovations.",
                      shuffled="Identical per-hour heat and wind pairs with destroyed inter-hour dependence.",
                      projection="Forecast the thermal response to heat using the historical observed-current RC response as the "
                                 "supervisory signal. Compare conditional median and mean of the target-specific response.",
                      forecast_calibration="Fit equal bounded two-mode structures on historical issued paths at hours 6 and 24, "
                                           "comparing static and wind-dependent conductance on the same inputs.",
                      scope="Full common panel. Comparisons to observed forcing use the unchanged oracle panel."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.output, a.workers)
