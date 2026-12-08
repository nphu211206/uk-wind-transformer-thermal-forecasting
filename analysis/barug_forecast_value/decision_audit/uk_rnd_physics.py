"""Fit chronological current moments and constrained multi-horizon heat responses."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from scipy.signal import lfilter
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from uk_multiyear_eval import build_gfs_hourly_for_site, model
from uk_rebuilt_features import LEADS, ORDERED, at_offsets, daily_histories, load_weather
from uk_rnd_diagnostics import OUTPUT, thermal_path
from uk_scada_harmonized import ASSETS, CACHE, END_YEAR, sha256, write_csv, write_json


START = pd.Timestamp("2021-07-01")
TUNE = pd.Timestamp("2022-04-01")
TEST = pd.Timestamp("2022-07-01")
FUTURE_CHECK = pd.Timestamp("2024-01-01")
DELAYS = (0, 10, 60)
HEAT = ("Q1", "Q3", "Qvar")
AIR = [f"air_h{k}" for k in LEADS]
W80 = [f"wind80_h{k}" for k in LEADS]
EXTRAS = ["Q3", "Qvar", "Ipeak", "imbalance", "P", "R", "setpoint", "yaw_sin", "yaw_cos", "Tpeak"]
EXTRA_FEATURES = [f"{q}_issue" for q in EXTRAS] + [f"{q}_roll6" for q in ("Q3", "Qvar", "P", "R")]
RICH = ORDERED + W80 + EXTRA_FEATURES
QFORECAST = [f"qhat_h{k:02d}" for k in LEADS]
Q1FORECAST = [f"q1hat_h{k:02d}" for k in LEADS]
ANCHORS = ("frozen_mean", "frozen_moment", "adaptive_moment", "one_scale_q1", "one_scale_q3",
           "one_scale_qvar", "two_scale_qvar", "two_scale_local_air")
SCALES = (1., 2., 4., 8., 16., 32.)
DUAL_SCALES = ((2., 8.), (2., 16.), (4., 16.))
TEMP_FIT_HORIZONS = (1, 6, 24)


def reindex_asset(raw, stop):
    grid = pd.date_range("2021-01-01", stop, freq="h", inclusive="left")
    return raw.set_index("time").reindex(grid)


def moment_forecast(x, truth, fit, use, seed=561):
    # Shared leaves use the same nonnegative weights for every target moment.
    response = np.stack([np.sqrt(truth[:, :, 0]), *np.moveaxis(truth / 1000, -1, 0)], axis=-1) / 1000
    matched = fit[:, None] & np.isfinite(x).all(axis=2) & np.isfinite(response).all(axis=2)
    if matched.sum() < 1000:
        raise ValueError(f"Only {matched.sum()} available lead labels")
    estimator = ExtraTreesRegressor(n_estimators=10, max_depth=9, min_samples_leaf=40, max_features=.85,
                                    random_state=seed, n_jobs=1)
    estimator.fit(x[matched], response[matched])
    point = estimator.predict(x[use].reshape(-1, x.shape[-1])).reshape(-1, len(LEADS), 4)
    mean = point[:, :, 0] * 1000
    result = np.stack([mean ** 2, *np.moveaxis(point[:, :, 1:] * 1e6, -1, 0)], axis=-1)
    if np.min(result[:, :, 1] - result[:, :, 0]) < -1e-6:
        raise ValueError("Shared-leaf Jensen identity violated")
    return result, matched


def fit_multihorizon(hour, cutoff, first, heat):
    """Fit stable passive modes with unit ambient gain and nonnegative heat gains."""
    start = np.flatnonzero(hour.index >= first)
    temp, air, q = (hour[c].to_numpy() for c in ("T", "A", heat))
    y, bases, offsets, qs, initial_heat, decay_horizon = [], [], [], [], [], []
    air_bad = np.r_[0, np.cumsum(~np.isfinite(air))]
    heat_bad = np.r_[0, np.cumsum(~np.isfinite(q))]
    decay = np.exp(-1 / np.array(SCALES))
    filters_a = np.array([lfilter([1 - r], [1, -r], np.nan_to_num(air)) for r in decay])
    filters_q = np.array([lfilter([1 - r], [1, -r], np.nan_to_num(q) / 1e6) for r in decay])
    for h in TEMP_FIT_HORIZONS:
        indices = start[start + h < len(hour)]
        ends = indices + h
        mask = ((hour.index[ends] < cutoff) & np.isfinite(temp[indices]) & np.isfinite(temp[ends]) &
                np.isfinite(q[indices]) &
                (air_bad[ends + 1] == air_bad[indices + 1]) & (heat_bad[ends + 1] == heat_bad[indices + 1]))
        i, e = indices[mask], ends[mask]
        if len(i) < 200:
            raise ValueError(f"Only {len(i)} valid observations for {heat}/{h}")
        power = decay[:, None] ** h
        y.append(temp[e])
        bases.append(power * temp[i] + filters_a[:, e] - power * filters_a[:, i])
        offsets.append(np.broadcast_to(1 - power, (len(SCALES), len(i))))
        qs.append(filters_q[:, e] - power * filters_q[:, i])
        initial_heat.append(q[i] / 1e6)
        decay_horizon.append(np.broadcast_to(power, (len(SCALES), len(i))))
    yy = np.concatenate(y)
    base, constant, qweighted = (np.concatenate(f, axis=1) for f in (bases, offsets, qs))
    initial = np.concatenate(initial_heat)
    decays = np.concatenate(decay_horizon, axis=1)
    # Equal total loss weight at each calibration horizon.
    weight = np.repeat([1 / np.sqrt(len(v)) for v in y], [len(v) for v in y])
    best = {}
    for taus in [*((tau,) for tau in SCALES), *DUAL_SCALES]:
        indices = [SCALES.index(tau) for tau in taus]
        ix = len(taus)
        remainder = yy - base[indices].mean(axis=0)
        selected_decays = decays[indices]
        allocated = (selected_decays - selected_decays.mean(axis=0)) * initial
        x = np.column_stack([constant[indices].mean(axis=0), (qweighted[indices] + allocated).T])
        weighted = x * weight[:, None]
        target = remainder * weight
        offset, drivers = weighted[:, 0], weighted[:, 1:]
        constant_norm = offset @ offset
        projection = offset @ drivers / constant_norm
        target_projection = offset @ target / constant_norm
        slope, _ = nnls(drivers - offset[:, None] * projection, target - offset * target_projection)
        coefficients = np.r_[target_projection - projection @ slope, slope]
        loss = float(np.sum((target - weighted @ coefficients) ** 2))
        if ix not in best or loss < best[ix][0]:
            best[ix] = loss, taus, coefficients
    return {n: (taus, coefficients, loss) for n, (loss, taus, coefficients) in best.items()}


def passive_path(fit, t, a0, q0, air, power, delay):
    taus, p, _ = fit
    offsets = np.zeros(air.shape)
    for j, tau in enumerate(taus):
        w = 1 / len(taus)
        rho = float(np.exp(-1 / tau))
        equilibrium = w * (a0 + p[0]) + p[j + 1] * q0 / 1e6
        # Distribute only the departure from equilibrium equally across modes.
        initial = w * t + (p[j + 1] - w * p[1:].sum()) * q0 / 1e6
        fractional = rho ** (delay / 60)
        start_state = fractional * initial + (1 - fractional) * equilibrium
        coeff = [rho, (1 - rho) * w * p[0], (1 - rho) * w, (1 - rho) * p[j + 1] / 1000]
        offsets += thermal_path(coeff, start_state, air, power)
    return offsets


def arx_path(params, t, a0, q0, air, q, delay):
    rho, c, ba, bq = params
    partial = rho ** (delay / 60)
    bridge = partial * t + (1 - partial) / (1 - rho) * (c + ba * a0 + bq * q0 / 1000)
    return thermal_path(params, bridge, air, q)


def label_paths(h, positions):
    return np.stack([at_offsets(h[q], positions, LEADS) for q in HEAT], axis=-1)


def features(farm, asset, nominal, telemetry, delay, wx, wx80, latest_air):
    stop = pd.Timestamp(END_YEAR[farm] + 1, 1, 1)
    h = reindex_asset(nominal, stop)
    local = reindex_asset(telemetry, stop)
    if delay == 60:
        local = local.shift(1)
    local["I"] = np.sqrt(local.Q1)
    frame, base, air, _, _ = daily_histories(local, wx, asset, stop)
    positions = h.index.get_indexer(frame.origin)
    true_temperature = at_offsets(h["T"], positions, LEADS)
    truth = label_paths(h, positions)
    air_true = at_offsets(h.A, positions, LEADS)
    wind80 = at_offsets(wx80.wind.reindex(h.index), positions, LEADS)
    cols = {}
    for name in EXTRAS:
        cols[f"{name}_issue"] = local[name].to_numpy()[positions]
    for name in ("Q3", "Qvar", "P", "R"):
        cols[f"{name}_roll6"] = local[name].rolling(6).mean().to_numpy()[positions]
    cols.update(zip(W80, wind80.T))
    frame = pd.concat([frame, pd.DataFrame(cols)], axis=1)
    frame["farm"] = farm
    frame["asset_idx"] = ASSETS[farm].index(asset)
    frame["delay_min"] = delay
    frame["last_observation_end_utc"] = frame.origin - pd.Timedelta(minutes=delay)
    frame["endpoint"] = true_temperature[:, -1]
    frame["window_max"] = true_temperature.max(axis=1)
    frame["peak_h"] = np.where(np.isfinite(true_temperature).all(axis=1),
                                np.nan_to_num(true_temperature, nan=-1000).argmax(axis=1) + 1, np.nan)
    frame["ramp6"] = true_temperature[:, 5] - h["T"].to_numpy()[positions]
    prior_day = at_offsets(local["T"], positions, np.arange(-23, 1))
    frame["prior_peak_h"] = np.where(np.isfinite(prior_day).all(axis=1),
                                      np.nan_to_num(prior_day, nan=-1000).argmax(axis=1) + 1, np.nan)
    frame["calendar_complete"] = frame.temperature_history_complete & frame.current_history_complete & frame.weather_complete
    frame["realized_mean_power"] = at_offsets(h.P, positions, LEADS).mean(axis=1)
    frame["realized_curtailment_kWh"] = at_offsets(h.curtail, positions, LEADS).sum(axis=1)
    frame["true_T24"] = true_temperature[:, -1]
    frame["true_air_at_issue"] = h.A.to_numpy()[positions]
    frame["true_Irms"] = np.sqrt(truth[:, :, 0].mean(axis=1))
    frame["true_Q3_average"] = truth[:, :, 1].mean(axis=1)
    frame["true_Qvar_average"] = truth[:, :, 2].mean(axis=1)
    a_origin = latest_air.reindex(frame.origin.dt.normalize()).to_numpy()
    aux = frame[["Qvar_issue", "P_issue", "R_issue", "setpoint_issue"]].to_numpy()
    # Missing optional operating covariates have an explicit indicator at each lead.
    history = np.column_stack([base, np.nan_to_num(aux, nan=0), ~np.isfinite(aux)])
    leads = np.broadcast_to(LEADS, air.shape)
    x = np.dstack([np.broadcast_to(history[:, None, :], (*air.shape, history.shape[1])), leads, air, wind80])
    return h, frame, truth, air_true, air, a_origin, x, true_temperature


def prepare_unit(farm, asset, nominal, other, wx, wx80, issue_air):
    outputs, audit, params = [], [], []
    stop = pd.Timestamp(END_YEAR[farm] + 1, 1, 1)
    h = reindex_asset(nominal, stop)
    h["I"] = np.sqrt(h.Q1)
    quarterly, frozen = {}, {}
    with threadpool_limits(limits=1):
        active = h.index[h["T"].notna() & (h.index >= START)].to_period("Q").unique()
        for fold in active:
            cutoff = fold.start_time
            older = min(cutoff, pd.Timestamp("2022-01-01"))
            if older not in frozen:
                frozen[older] = model.physical_fit(h, "T", older)
            first = max(pd.Timestamp("2021-01-01"), cutoff - pd.Timedelta(days=365))
            recent = h.loc[first:]
            adaptive = model.physical_fit(recent, "T", cutoff)
            passive1 = fit_multihorizon(h, cutoff, first, "Q1")
            passive3 = fit_multihorizon(h, cutoff, first, "Q3")
            passivevar = fit_multihorizon(h, cutoff, first, "Qvar")
            quarterly[fold] = (frozen[older], adaptive, passive1[1], passive3[1], passivevar[1], passivevar[2])
            for tag, entry in zip(("one_scale_q1", "one_scale_q3", "one_scale_qvar", "two_scale_qvar"),
                                  quarterly[fold][2:]):
                tau, coefficients, loss = entry
                params.append(dict(farm=farm, asset=asset, cutoff_utc=cutoff, training_start_utc=first, model=tag,
                                   tau_fast_h=tau[0], tau_slow_h=tau[-1], offset_C=coefficients[0],
                                   heat_fast_C=coefficients[1], heat_slow_C=coefficients[-1] if len(tau) == 2 else 0,
                                   three_horizon_training_loss=loss))
        for delay in DELAYS:
            _, frame, truth, a_true, air, at_issue, x, temp = features(
                farm, asset, nominal, other if delay == 10 else nominal, delay, wx, wx80, issue_air)
            grouped = frame.origin.dt.to_period("Q")
            for fold in grouped[frame.origin.ge(START)].unique():
                cutoff = fold.start_time
                use = (frame.calendar_complete & grouped.eq(fold)).to_numpy()
                if not use.any():
                    continue
                fit = (frame.current_history_complete & frame.end_time.lt(cutoff)).to_numpy()
                q, used = moment_forecast(x, truth, fit, use)
                mature = frame.loc[used.any(axis=1), "end_time"].max()
                if not mature < cutoff <= frame.loc[use, "origin"].min():
                    raise ValueError("Current labels were not mature")
                d = frame.loc[use].copy()
                d["current_cutoff_utc"] = cutoff
                d["max_current_label_end_utc"] = mature
                d["true_temperature_complete"] = np.isfinite(temp[use]).all(axis=1)
                d["observed_forcing_complete"] = (np.isfinite(truth[use]).all(axis=(1, 2)) &
                                                   np.isfinite(a_true[use]).all(axis=1))
                d["moment_correction_A2"] = (q[:, :, 1] - q[:, :, 0]).mean(axis=1)
                d["mean_square_current_error_A2"] = np.abs(q[:, :, 0] - truth[use, :, 0]).mean(axis=1)
                d["moment_current_error_A2"] = np.abs(q[:, :, 1] - truth[use, :, 0]).mean(axis=1)
                d["var_current_error_A2"] = np.abs(q[:, :, 3] - truth[use, :, 2]).mean(axis=1)
                (fixed, updated, one, one3, onevar, two) = quarterly[fold]
                t, a0 = d.T0.to_numpy(), d.A0.to_numpy()
                q0 = d.I0_sq.to_numpy()
                q30 = d.Q3_issue.fillna(d.I0_sq).to_numpy()
                qv0 = d.Qvar_issue.fillna(d.Q3_issue).fillna(d.I0_sq).to_numpy()
                aa = air[use]
                correction = np.clip(a0 - at_issue[use], -6, 6)[:, None] * .5
                rich_paths = [
                    arx_path(fixed, t, a0, q0, aa, q[:, :, 0], delay),
                    arx_path(fixed, t, a0, q0, aa, q[:, :, 1], delay),
                    arx_path(updated, t, a0, q0, aa, q[:, :, 1], delay),
                    passive_path(one, t, a0, q0, aa, q[:, :, 1], delay),
                    passive_path(one3, t, a0, q30, aa, q[:, :, 2], delay),
                    passive_path(onevar, t, a0, qv0, aa, q[:, :, 3], delay),
                    passive_path(two, t, a0, qv0, aa, q[:, :, 3], delay),
                    passive_path(two, t, a0, qv0, aa + correction, q[:, :, 3], delay),
                ]
                if delay == 0:
                    obs = (a_true[use], *np.moveaxis(truth[use], -1, 0))
                    ta, oq1, oq3, oqv = obs
                    for name, oracle in [
                        ("frozen_observed", arx_path(fixed, t, a0, q0, ta, oq1, delay)),
                        ("adaptive_observed", arx_path(updated, t, a0, q0, ta, oq1, delay)),
                        ("one_q1_observed", passive_path(one, t, a0, q0, ta, oq1, delay)),
                        ("one_q3_observed", passive_path(one3, t, a0, q30, ta, oq3, delay)),
                        ("one_qvar_observed", passive_path(onevar, t, a0, qv0, ta, oqv, delay)),
                        ("two_observed", passive_path(two, t, a0, qv0, ta, oqv, delay)),
                    ]:
                        d[f"{name}_endpoint"] = oracle[:, -1]
                predictors = {}
                for k, name in enumerate(QFORECAST):
                    predictors[name] = q[:, k, 3] / 1e6
                    predictors[Q1FORECAST[k]] = q[:, k, 1] / 1e6
                for name, path in zip(ANCHORS, rich_paths):
                    predictors[f"{name}_endpoint"] = path[:, -1]
                    predictors[f"{name}_window_max"] = path.max(axis=1)
                    predictors[f"{name}_peak_h"] = path.argmax(axis=1) + 1
                    predictors[f"{name}_ramp6"] = path[:, 5] - t
                predictors.update({f"observed_T_h{i:02d}": temp[use, i - 1] for i in LEADS})
                outputs.append(pd.concat([d.reset_index(drop=True), pd.DataFrame(predictors)], axis=1))
                audit.append(dict(farm=farm, asset=asset, delay_min=delay, fit_cutoff_utc=cutoff,
                                  latest_label_end_utc=mature, first_issue_utc=d.origin.min(),
                                  train_lead_rows=int(used.sum()), forecast_origins=len(d)))
    return pd.concat(outputs, ignore_index=True), audit, params


def run(output, cache, workers):
    start = perf_counter()
    gfs = load_weather(cache)
    futures, audits, params, frames, files = {}, [], [], {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for farm in END_YEAR:
            wx = build_gfs_hourly_for_site(farm, "wind_10m_ms", gfs)
            wx80 = build_gfs_hourly_for_site(farm, "wind_80m_ms", gfs)
            origin_a = gfs.loc[gfs.site.eq(farm) & gfs.lead_h.eq(12)].set_index("issue_date").air_2m_C
            origin_a.index = pd.to_datetime(origin_a.index)
            raw = pd.read_parquet(output / f"scada_{farm}_delay0.parquet")
            late = pd.read_parquet(output / f"scada_{farm}_delay10.parquet")
            for asset, data in raw.groupby("asset"):
                slab = late.loc[late.asset.eq(asset), data.columns]
                task = pool.submit(prepare_unit, farm, asset, data, slab, wx, wx80, origin_a)
                futures[task] = farm
            frames[farm] = []
        for task in as_completed(futures):
            farm = futures[task]
            frame, folds, coefficients = task.result()
            frames[farm].append(frame)
            audits.extend(folds)
            params.extend(coefficients)
            if len(frames[farm]) == len(ASSETS[farm]):
                d = pd.concat(frames.pop(farm), ignore_index=True).sort_values(["delay_min", "origin", "asset"])
                path = output / f"physics_features_{farm}.parquet"
                d.to_parquet(path, index=False, compression="zstd")
                files.append(path)
                print(f"Prepared {farm} {len(d):,} origin-delay cases", flush=True)
    for name, data in [("physics_current_folds.csv", pd.DataFrame(audits)),
                       ("physics_parameter_folds.csv", pd.DataFrame(params))]:
        dest = output / name
        write_csv(data.sort_values(["farm", "asset", data.columns[2], data.columns[3]]), dest)
        files.append(dest)
    write_json(dict(version=1, raw_manifest_sha256=sha256(output / "raw_signal_manifest.json"),
                    code_sha256=sha256(Path(__file__)), delays_min=DELAYS,
                    first_out_of_fold_origin=str(START.date()), physical_fit_horizons_h=TEMP_FIT_HORIZONS,
                    pure_models=ANCHORS, temperature_truth="Fixed 12 UTC +1..24 hourly means under all delays.",
                    current_moments="Per-asset quarterly shared-leaf ExtraTrees, common eligible lead rows.",
                    temperature_params="Quarterly past 365 days. Frozen ARX uses only as much of 2021 as had matured.",
                    passive_models="Unit steady ambient gain, nonnegative heat gains, one or two effective response scales.",
                    local_air_correction="Adds half the observed-minus-f012 air difference, clipped to +/-6 C before shrinkage.",
                    elapsed_seconds=round(perf_counter() - start, 3),
                    outputs_sha256={p.name: sha256(p) for p in files}), output / "physics_manifest.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--workers", type=int, default=7)
    args = p.parse_args()
    run(args.output, args.cache, args.workers)
