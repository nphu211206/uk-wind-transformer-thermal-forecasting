"""Prior-only thermal calibration and matched current/physics interventions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits

from uk_multiyear_eval import model as old_model
from uk_rebuilt_features import at_offsets, load_weather
from uk_rnd_diagnostics import thermal_path
from uk_rnd_physics import AIR, Q1FORECAST, reindex_asset
from uk_rnd_v2_common import (KEY, LEADS, OUTPUT, REBUILT, START, TARGETS, TEST, V1, hcols, maturity,
                              point_summary, put_parquet, record, season_robust_cost, snapshot, write_csv)
from uk_scada_harmonized import CACHE, END_YEAR


HORIZONS = (1, 6, 24)
SCALES = (2., 4., 8., 16., 32.)
DUAL = ((2., 8.), (2., 16.), (4., 16.), (4., 32.))
COOLING = (0., .15, .45)
CONFIGS = tuple([(tau, tau, 0., 1) for tau in SCALES] +
                [(fast, slow, gamma, 2) for fast, slow in DUAL for gamma in COOLING])
STRUCTURES = ("legacy", "free_one", "free_two", "wind_two")


def cooling(wind, gamma):
    return 1 + gamma * np.sqrt(np.clip(wind, 0, 30) / 12)


@njit(cache=False)
def filter_inputs(rate, conductance, air, heat):
    states = np.zeros((len(air), 3))
    for i in range(1, len(air)):
        states[i, 0] = rate[i] * states[i - 1, 0] + (1 - rate[i]) / conductance[i]
        states[i, 1] = rate[i] * states[i - 1, 1] + (1 - rate[i]) * air[i]
        states[i, 2] = rate[i] * states[i - 1, 2] + (1 - rate[i]) * heat[i] / conductance[i]
    return states


def build_stats(h, quarter_strings):
    temp, air, q, w = (h[c].to_numpy(dtype=float) for c in ("T", "A", "Q1", "wind"))
    q = q / 1e6
    missing = np.r_[0, np.cumsum(~(np.isfinite(air) & np.isfinite(q) & np.isfinite(w)))]
    grouped = h.index.to_period("Q").astype(str)
    groups = pd.Index(quarter_strings).get_indexer(grouped)
    filters, spans = {}, {}
    for distance in HORIZONS:
        i = np.arange(len(h) - distance)
        e = i + distance
        keep = np.isfinite(temp[i]) & np.isfinite(temp[e]) & (missing[e + 1] == missing[i]) & (groups[e] >= 0)
        spans[distance] = i[keep], e[keep]
    for gamma in COOLING:
        g = cooling(np.nan_to_num(w), gamma)
        accumulated = np.cumsum(g)
        for tau in SCALES:
            r = np.exp(-g / tau)
            filtered = filter_inputs(r, g, np.nan_to_num(air), np.nan_to_num(q))
            for distance, (i, e) in spans.items():
                power = np.exp(-(accumulated[e] - accumulated[i]) / tau)
                kernel = filtered[e] - power[:, None] * filtered[i]
                filters[gamma, tau, distance] = power, kernel
    gram = np.zeros((len(CONFIGS), len(quarter_strings), len(HORIZONS), 5, 5))
    count = np.zeros(gram.shape[:3], dtype="int64")
    for k, (fast, slow, gamma, modes) in enumerate(CONFIGS):
        g = cooling(np.nan_to_num(w), gamma)
        for j, distance in enumerate(HORIZONS):
            i, e = spans[distance]
            power_f, kernel_f = filters[gamma, fast, distance]
            power_s, kernel_s = filters[gamma, slow, distance]
            power = (power_f + power_s) / 2
            initial = q[i] / g[i]
            kick = (power_f - power_s) * initial / 2
            kernel = (kernel_f + kernel_s) / 2
            ys = temp[e] - power * temp[i]
            block = np.column_stack([kernel[:, :2], kernel_f[:, 2] + kick,
                                     kernel_s[:, 2] - kick if modes == 2 else np.zeros(len(i)), ys])
            for group in np.unique(groups[e]):
                rows = block[groups[e] == group]
                count[k, group, j] = len(rows)
                gram[k, group, j] = rows.T @ rows
    return gram, count


def stats_one(farm, asset, group, quarter_strings):
    h = reindex_asset(group, pd.Timestamp(END_YEAR[farm] + 1, 1, 1))
    with threadpool_limits(limits=1):
        return asset, *build_stats(h, quarter_strings)


def save_stats(output, workers):
    began = perf_counter()
    collected, files = {}, []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {}
        for farm, year in END_YEAR.items():
            data = pd.read_parquet(V1 / f"scada_{farm}_delay0.parquet", columns=["asset", "time", "T", "A", "Q1", "wind"])
            quarters = np.asarray(pd.period_range("2021-01-01", f"{year}-12-31", freq="Q").astype(str), dtype="U6")
            collected[farm] = quarters, data.asset.nunique(), []
            for asset, group in data.groupby("asset"):
                jobs[pool.submit(stats_one, farm, asset, group, quarters)] = farm
        for task in as_completed(jobs):
            farm = jobs[task]
            quarters, size, completed = collected[farm]
            completed.append(task.result())
            if len(completed) == size:
                completed.sort(key=lambda row: row[0])
                assets, gram, count = map(np.asarray, zip(*completed))
                path = output / f"thermal_stats_{farm}.npz"
                np.savez_compressed(path, assets=assets, quarter=quarters, gram=gram, count=count)
                files.append(path)
                print(f"Thermal statistics {farm}: {len(assets)} units", flush=True)
    record(output, "thermal_stats", __file__, files,
           dict(configs=CONFIGS, train_horizons=HORIZONS,
                chronology="Statistics partitioned by quarter of measured endpoint label, including hour of maturity.",
                elapsed_s=round(perf_counter()-began, 3)))


def choose_coefficients(gram, count, variant):
    eligible = {
        "free_one": [k for k, m in enumerate(CONFIGS) if m[3] == 1],
        "free_two": [k for k, m in enumerate(CONFIGS) if m[3] == 2 and m[2] == 0],
        "wind_two": [k for k, m in enumerate(CONFIGS) if m[3] == 2 and m[2] > 0],
    }[variant]
    best = None
    for k in eligible:
        if (count[k] < 200).any():
            continue
        dimension = 2 + CONFIGS[k][3]
        normal = (gram[k] / count[k, :, None, None]).sum(axis=0)
        xx = normal[:dimension, :dimension]
        xy = normal[:dimension, 4]
        y2 = normal[4, 4]
        val, vec = np.linalg.eigh(xx)
        ok = val > 1e-12
        rotate = vec[:, ok].T
        sqrt = np.sqrt(val[ok])
        small_x = sqrt[:, None] * rotate
        small_y = (rotate @ xy) / sqrt
        lo, hi = [-80., 0.] + [0.] * (dimension - 2), [120., 1.6] + [200.] * (dimension - 2)
        fitted = np.linalg.lstsq(small_x, small_y, rcond=None)[0]
        if (fitted < lo).any() or (fitted > hi).any():
            fitted = lsq_linear(small_x, small_y, bounds=(lo, hi), method="bvls").x
        error = y2 - 2 * fitted @ xy + fitted @ xx @ fitted
        if best is None or error < best[2]:
            best = k, np.r_[fitted, np.zeros(4 - dimension)], float(error)
    if best is None:
        raise ValueError(f"Insufficient mature labels for {variant}")
    return best


def from_stats(store, before, variant, asset=None, exclude=None, last_quarters=None):
    quarter = store["quarter"]
    members = store["assets"]
    pool = np.ones(len(members), dtype=bool)
    if asset is not None:
        pool &= members == asset
    if exclude is not None:
        pool &= members != exclude
    past = quarter < str(before)
    if last_quarters is not None:
        past &= quarter >= str(before - last_quarters)
    data = store["gram"][pool][:, :, past].sum(axis=(0, 2))
    counts = store["count"][pool][:, :, past].sum(axis=(0, 2))
    return choose_coefficients(data, counts, variant)


def forecast_path(config, params, initial, heat_now, wind_now, air, wind, heat):
    offset, ambient, *heat_gain = params
    tau_f, tau_s, gamma, modes = CONFIGS[config]
    g0 = cooling(wind_now, gamma)
    g = cooling(wind, gamma)
    total = np.zeros_like(air, dtype=float)
    for j, tau in enumerate((tau_f, tau_s)[:modes]):
        share = 1 / modes
        state = share * initial + (heat_gain[j] - share * sum(heat_gain)) * heat_now / g0
        for k in range(air.shape[1]):
            rate = np.exp(-g[:, k] / tau)
            equilibrium = share * ambient * air[:, k] + (share * offset + heat_gain[j] * heat[:, k]) / g[:, k]
            state = rate * state + (1 - rate) * equilibrium
            total[:, k] += state
    return total


def target_values(path, target):
    return path[:, -1] if target == "endpoint" else path.max(axis=1)


def anchor_choice(frame, paths, target):
    """Choose among prior OOF candidates on complete, matured calendar quarters."""
    y = frame[target].to_numpy()
    season = frame.origin.dt.to_period("Q")
    selected = np.full(len(frame), "legacy", dtype=object)
    audits = []
    losses = {tag: np.abs(target_values(matrix, target) - y) for tag, matrix in paths.items()}
    for q in sorted(season.unique()):
        cutoff = q.start_time
        keep = (maturity(frame, cutoff) & frame.origin.ge(cutoff - pd.Timedelta(days=730))).to_numpy() & np.isfinite(y)
        costs = {tag: season_robust_cost(frame.loc[keep], loss[keep], losses["legacy"][keep])
                 if keep.any() else (np.inf, 0) for tag, loss in losses.items()}
        choice = min(costs, key=lambda k: costs[k][0]) if costs["legacy"][1] >= 4 else "legacy"
        if costs["legacy"][0] - costs[choice][0] < .02:
            choice = "legacy"
        selected[season.eq(q)] = choice
        for tag, (cost, samples) in costs.items():
            audits.append(dict(farm=frame.farm.iloc[0], target=target, fit_cutoff_utc=cutoff,
                               latest_pretest_end_utc=frame.loc[keep, "end_time"].max(), matured_quarters=samples,
                               cost=cost if np.isfinite(cost) else np.nan, candidate=tag, selected=tag == choice))
    return selected, audits


def apply_choice(choices, paths):
    given = np.empty_like(next(iter(paths.values())))
    for tag, path in paths.items():
        match = choices == tag
        given[match] = path[match]
    return given


def finish_farm(farm, output, issue_air, legacy_parameters):
    start = perf_counter()
    store = dict(np.load(output / f"thermal_stats_{farm}.npz", allow_pickle=False))
    features = pd.read_parquet(V1 / f"physics_features_{farm}.parquet", filters=[("delay_min", "=", 0)])
    current = pd.read_parquet(output / f"current_paths_{farm}.parquet")
    retained = [*KEY, "current_choice", "fit_cutoff_utc", *hcols("q_selected"), *hcols("q_true"), *hcols("w_cal"),
                *hcols("w_true")]
    data = features.merge(current[retained], on=KEY, validate="one_to_one")
    if len(data) != len(features) or len(data) != len(current):
        raise ValueError("Current and thermal origins differ")
    data = data.sort_values(["origin", "asset"]).reset_index(drop=True)
    raw = pd.read_parquet(V1 / f"scada_{farm}_delay0.parquet", columns=["asset", "time", "T", "A", "Q1", "wind"])
    rows = []
    raw_air = data[AIR].to_numpy()
    anchor_air = issue_air.reindex(data.origin.dt.normalize()).to_numpy()
    corrected_air = raw_air + .5 * np.clip(data.A0.to_numpy() - anchor_air, -6, 6)[:, None]
    wind = data[hcols("w_cal")].to_numpy()
    measured_wind = data[hcols("w_true")].to_numpy()
    heat = data[hcols("q_selected")].to_numpy()
    heat_old = data[Q1FORECAST].to_numpy()
    heat_true = data[hcols("q_true")].to_numpy()
    measured_air = np.full_like(raw_air, np.nan)
    state = data.T0.to_numpy()
    start_q = data.I0_sq.to_numpy() / 1e6
    start_w = data.W0.to_numpy()
    current_quarter = data.origin.dt.to_period("Q")
    new = {s: np.full_like(raw_air, np.nan) for s in STRUCTURES}
    old = {s: np.full_like(raw_air, np.nan) for s in STRUCTURES}
    oracle = {s: np.full_like(raw_air, np.nan) for s in STRUCTURES}
    for asset, group in raw.groupby("asset"):
        h = reindex_asset(group, pd.Timestamp(END_YEAR[farm] + 1, 1, 1))
        h["I"] = np.sqrt(h.Q1)
        mask = data.asset.eq(asset).to_numpy()
        positions = h.index.get_indexer(data.loc[mask, "origin"])
        measured_air[mask] = at_offsets(h.A, positions, LEADS)
        for q in sorted(current_quarter[mask].unique()):
            test = mask & current_quarter.eq(q).to_numpy()
            if q.start_time >= pd.Timestamp("2022-01-01"):
                params = legacy_parameters.loc[(farm, asset)].to_numpy(dtype=float)
            else:
                params = old_model.physical_fit(h, "T", q.start_time)
            for frames, a, qpath in [(new, raw_air, heat), (old, raw_air, heat_old), (oracle, measured_air, heat_true)]:
                frames["legacy"][test] = thermal_path(params, state[test], a[test], qpath[test] * 1e6)
            for tag in STRUCTURES[1:]:
                config, params, loss = from_stats(store, q, tag, asset=asset, last_quarters=6)
                for frames, a, w, qpath in [(new, corrected_air, wind, heat), (old, corrected_air, wind, heat_old),
                                             (oracle, measured_air, measured_wind, heat_true)]:
                    frames[tag][test] = forecast_path(config, params, state[test], start_q[test], start_w[test],
                                                      a[test], w[test], qpath[test])
                rows.append(dict(farm=farm, asset=asset, fit_cutoff_utc=q.start_time, parameter_type=tag, config=config,
                                 b0=params[0], ambient_gain=params[1], heat_fast=params[2], heat_slow=params[3],
                                 tau_fast=CONFIGS[config][0], tau_slow=CONFIGS[config][1], gamma=CONFIGS[config][2], loss=loss))
    choose_audit, columns = [], {}
    for tag in STRUCTURES:
        for target in TARGETS:
            for stream, variants in [("v2q", new), ("v1q", old), ("oracle", oracle)]:
                columns[f"{tag}_{stream}_{target}"] = target_values(variants[tag], target)
    for target in TARGETS:
        chosen, audit = anchor_choice(data, new, target)
        choose_audit.extend(audit)
        qnew = apply_choice(chosen, new)
        qold = apply_choice(chosen, old)
        columns[f"anchor_choice_{target}"] = chosen
        columns[f"physics_new_{target}"] = target_values(qnew, target)
        columns[f"physics_old_{target}"] = target_values(qold, target)
        columns[f"physics_oldlegacy_{target}"] = target_values(old["legacy"], target)
        if target == "endpoint":
            columns.update(zip(hcols("anchor_ep"), qnew.T))
    columns.update(zip(hcols("air_local"), corrected_air.T))
    result = pd.concat([data, pd.DataFrame(columns)], axis=1)
    path = output / f"thermal_paths_{farm}.parquet"
    put_parquet(result, path)
    print(f"Physical paths {farm}: {len(result):,} origins in {perf_counter()-start:.1f}s", flush=True)
    return path, rows, choose_audit


def physics_scores(files):
    result = []
    for file in files:
        data = pd.read_parquet(file)
        data = data.loc[data.origin.ge(TEST)]
        farm = data.farm.iloc[0]
        for target in TARGETS:
            actual = data[target]
            full = data[actual.notna() & (data.past_peak_complete if target == "window_max" else True)]
            for label, frame in [("all", full), ("2022H2", full[full.origin.lt("2023-01-01")]),
                                 ("pre2024", full[full.origin.lt("2024-01-01")]), ("2024_onward", full[full.origin.ge("2024-01-01")])]:
                pairs = [(f"{s}_v1q", f"{s}_v2q") for s in STRUCTURES] + [
                    ("legacy_v2q", "free_one_v2q"), ("free_one_v2q", "free_two_v2q"),
                    ("free_two_v2q", "wind_two_v2q"), ("legacy_oracle", "free_one_oracle"),
                    ("free_one_oracle", "free_two_oracle"), ("free_two_oracle", "wind_two_oracle"),
                    ("physics_old", "physics_new"), ("legacy_v1q", "physics_new")]
                for ref, candidate in pairs:
                    result.append(dict(farm=farm, target=target, cohort=label, reference_model=ref, candidate_model=candidate,
                                       **point_summary(frame, frame[target], frame[f"{ref}_{target}"], frame[f"{candidate}_{target}"])))
    return pd.DataFrame(result)


def run_paths(output, cache, workers):
    started = perf_counter()
    prior = pd.read_csv(REBUILT / "rc_2021_coefficients.csv").set_index(["farm", "asset"])
    prior = prior[["rho", "intercept", "ambient", "heat_per_1000_A2"]]
    gfs = load_weather(cache)
    paths, params, select = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = []
        for farm in END_YEAR:
            issue = gfs.loc[gfs.site.eq(farm) & gfs.lead_h.eq(12)].set_index("issue_date").air_2m_C
            issue.index = pd.to_datetime(issue.index)
            jobs.append(pool.submit(finish_farm, farm, output, issue, prior))
        for job in as_completed(jobs):
            path, fits, choices = job.result()
            paths.append(path)
            params.extend(fits)
            select.extend(choices)
    files = paths.copy()
    for name, data in [("physics_scores.csv", physics_scores(paths)), ("physics_fits.csv", pd.DataFrame(params)),
                       ("physics_selection.csv", pd.DataFrame(select))]:
        dest = output / name
        write_csv(data.sort_values(list(data.columns[:3])), dest)
        files.append(dest)
    record(output, "thermal", __file__, files, dict(
        configs=CONFIGS, heat_units="A squared / 1000000", training_horizons=HORIZONS,
        calibration="Six prior quarters of measured labels; free ambient gain, nonnegative heat gains.",
        forecast_cooling="Positive conductance increases as sqrt of archived, calibrated local wind. Its fitted effect is an empirical sensitivity.",
        selection="At least four matured OOF quarters with equal quarterly weights and worst-quarter regret penalty.",
        matched_current="Choose the same RC structure for both current streams within each target.",
        elapsed_s=round(perf_counter()-started, 3)), dependencies=("thermal_stats_manifest.json", "current_manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("stats", "paths"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    snapshot(a.output)
    with threadpool_limits(limits=1):
        if a.stage == "stats":
            save_stats(a.output, a.workers)
        else:
            run_paths(a.output, a.cache, a.workers)
