"""Fetch real 2024 00 UTC MEPS cycles across all 8 SE Norway sites and evaluate
strictly causal monthly out-of-sample site selection & inverse-MSE ensemble
across all 3 clocks (Europe/Oslo, UTC, Etc/GMT-1) and horizons (6h, 24h).

Caches compact per-day 8-site CSVs under:
  decision_audit/results/meps_8sites_cache/YYYYMMDD.csv
Outputs:
  decision_audit/results/meps_8sites_grid_audit.csv
  decision_audit/results/meps_8sites_daily.csv.gz
  decision_audit/results/meps_8sites_monthly_choices.csv
  decision_audit/results/meps_8sites_causal_selection.csv
  decision_audit/results/meps_8sites_dual_pathway_errors.csv.gz
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd
import requests
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HOME = Path(__file__).resolve().parent
STUDY = HOME.parent
sys.path.insert(0, str(STUDY / "external_validation"))
sys.path.insert(0, str(HOME))
import validate_nwp_on_barug as model  # noqa: E402


BASE = "https://thredds.met.no/thredds/dodsC/meps25epsarchive"

# Exact MEPS 2.5 km grid indices mapped from lat/lon coordinates in nwp_archive_manifest.json
SITES_8 = [
    ("Oslo",         59.9139, 10.7522, 385, 329),
    ("Halden",       59.1248, 11.3875, 349, 341),
    ("Fredrikstad",  59.2181, 10.9298, 354, 331),
    ("Askim",        59.5833, 11.1629, 370, 338),
    ("Drammen",      59.7440, 10.2045, 379, 316),
    ("Skien",        59.2096,  9.6089, 356, 301),
    ("Arendal",      58.4615,  8.7725, 325, 279),
    ("Kristiansand", 58.1599,  8.0182, 313, 260),
]

Y_MIN = min(s[3] for s in SITES_8)  # 313
Y_MAX = max(s[3] for s in SITES_8)  # 385
X_MIN = min(s[4] for s in SITES_8)  # 260
X_MAX = max(s[4] for s in SITES_8)  # 341


def _parse_2d_grid(text: str, var_name: str, ny: int, nx: int) -> np.ndarray:
    m = re.search(rf"{var_name}\.{var_name}\[{ny}\]\[{nx}\]\s*\n(.*?)(?:\n\n|\Z)", text, re.S)
    if not m:
        raise ValueError(f"Could not find 2D grid block for {var_name}")
    arr = np.full((ny, nx), np.nan, dtype=np.float64)
    for line in m.group(1).strip().splitlines():
        idx_part, vals_part = line.split("], ", 1)
        iy = int(idx_part.strip("["))
        arr[iy] = np.fromstring(vals_part, sep=",")
    return arr


def _parse_4d_slice(text: str, var_name: str, nt: int, ny: int, nx: int) -> np.ndarray:
    m = re.search(
        rf"{var_name}\.{var_name}\[{nt}\]\[1\]\[{ny}\]\[{nx}\]\s*\n(.*?)(?:\n\n|\Z)",
        text,
        re.S,
    )
    if not m:
        raise ValueError(f"Could not find 4D slice block for {var_name}")
    arr = np.full((nt, ny, nx), np.nan, dtype=np.float64)
    for line in m.group(1).strip().splitlines():
        idx_part, vals_part = line.split("], ", 1)
        # e.g. [t][0][y]
        parts = [int(p) for p in re.findall(r"\d+", idx_part)]
        it, iy = parts[0], parts[2]
        arr[it, iy] = np.fromstring(vals_part, sep=",")
    return arr


def fetch_day_box(day: pd.Timestamp, cache_dir: Path) -> tuple[pd.DataFrame | None, dict | None]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{day:%Y%m%d}.csv"
    if cache_path.exists() and cache_path.stat().st_size > 100:
        try:
            df = pd.read_csv(cache_path, parse_dates=["reference_utc", "origin_utc", "valid_utc"])
            if len(df) == 24 * len(SITES_8):
                return df, None
        except Exception:
            pass

    stem = f"meps_det_sfc_{day:%Y%m%d}T00Z.ncml"
    url = f"{BASE}/{day:%Y/%m/%d}/{stem}.ascii"
    y_slice = f"[{Y_MIN}:1:{Y_MAX}]"
    x_slice = f"[{X_MIN}:1:{X_MAX}]"
    ny = Y_MAX - Y_MIN + 1
    nx = X_MAX - X_MIN + 1

    q_full = (
        f"forecast_reference_time,latitude{y_slice}{x_slice},longitude{y_slice}{x_slice},"
        f"air_temperature_2m[13:1:36][0]{y_slice}{x_slice},"
        f"wind_speed[13:1:36][0]{y_slice}{x_slice},"
        f"relative_humidity_2m[13:1:36][0]{y_slice}{x_slice},"
        f"surface_downwelling_shortwave_flux_in_air[13:1:36][0]{y_slice}{x_slice}"
    )
    q_min = (
        f"forecast_reference_time,latitude{y_slice}{x_slice},longitude{y_slice}{x_slice},"
        f"air_temperature_2m[13:1:36][0]{y_slice}{x_slice}"
    )

    failure = "unknown"
    for attempt in range(4):
        q = q_full if attempt < 2 else q_min
        try:
            reply = requests.get(
                url + "?" + q,
                timeout=(10, 60),
                headers={
                    "User-Agent": "transformer-thermal-research/2.0 (public MEPS 8-site causal audit)",
                    "Accept-Encoding": "gzip",
                },
            )
            reply.raise_for_status()
            if "---------------------------------------------" not in reply.text:
                raise ValueError("Missing OPeNDAP ASCII separator")
            values = reply.text.split("---------------------------------------------", 1)[1]
            issued = pd.to_datetime(
                float(re.search(r"forecast_reference_time, ([\d.E+]+)", values)[1]),
                unit="s",
                utc=True,
            )
            times_str = re.search(r"air_temperature_2m\.time\[24\]\s*\n([^\n]+)", values)[1]
            stamps = pd.to_datetime(np.fromstring(times_str, sep=","), unit="s", utc=True)
            assert issued == day and stamps.equals(
                pd.date_range(day + pd.Timedelta(hours=13), periods=24, freq="h")
            )

            lats = _parse_2d_grid(values, "latitude", ny, nx)
            lons = _parse_2d_grid(values, "longitude", ny, nx)
            temps = _parse_4d_slice(values, "air_temperature_2m", 24, ny, nx) - 273.15

            has_multi = "wind_speed.wind_speed" in values
            if has_multi:
                ws = _parse_4d_slice(values, "wind_speed", 24, ny, nx)
                rh = _parse_4d_slice(values, "relative_humidity_2m", 24, ny, nx)
                sw = _parse_4d_slice(values, "surface_downwelling_shortwave_flux_in_air", 24, ny, nx)
            else:
                ws = np.full_like(temps, np.nan)
                rh = np.full_like(temps, np.nan)
                sw = np.full_like(temps, np.nan)

            site_frames = []
            origin_utc = day + pd.Timedelta(hours=12)
            leads = np.arange(1, 25)
            for sname, req_lat, req_lon, gy, gx in SITES_8:
                ry, rx = gy - Y_MIN, gx - X_MIN
                glat = float(lats[ry, rx])
                glon = float(lons[ry, rx])
                assert abs(glat - req_lat) < 0.04 and abs(glon - req_lon) < 0.04, (
                    f"{sname} coord mismatch: ({glat},{glon}) vs ({req_lat},{req_lon})"
                )
                t_arr = temps[:, ry, rx]
                assert len(t_arr) == 24 and np.all(np.isfinite(t_arr)) and np.all(np.abs(t_arr) < 75.0)
                ws_arr = np.where(np.abs(ws[:, ry, rx]) < 150.0, ws[:, ry, rx], np.nan)
                rh_arr = np.where((rh[:, ry, rx] >= -0.05) & (rh[:, ry, rx] <= 1.5), rh[:, ry, rx], np.nan)
                sw_arr = np.where((sw[:, ry, rx] >= -5.0) & (sw[:, ry, rx] < 1600.0), np.maximum(0.0, sw[:, ry, rx]), np.nan)
                site_frames.append(
                    pd.DataFrame(
                        {
                            "site": sname,
                            "reference_utc": issued,
                            "origin_utc": origin_utc,
                            "valid_utc": stamps,
                            "lead_from_origin": leads,
                            "temp_c": t_arr,
                            "wind_speed_ms": ws_arr,
                            "rel_humidity": rh_arr,
                            "sw_flux_wm2": sw_arr,
                            "lat": glat,
                            "lon": glon,
                            "grid_y": gy,
                            "grid_x": gx,
                        }
                    )
                )
            day_df = pd.concat(site_frames, ignore_index=True)
            day_df.to_csv(cache_path, index=False)
            return day_df, None
        except Exception as exc:
            failure = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))

    return None, {"day": day.isoformat(), "error": failure}


def fetch_or_load_8sites(dest: Path, workers: int = 8) -> pd.DataFrame:
    cache_dir = dest / "meps_8sites_cache"
    days = pd.date_range("2024-01-01", "2024-12-31", freq="D", tz="UTC")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda d: fetch_day_box(d, cache_dir), days))

    frames = [f for f, _ in results if f is not None]
    errs = [e for _, e in results if e is not None]
    if errs:
        pd.DataFrame(errs).to_csv(dest / "meps_8sites_unavailable.csv", index=False)
        print(f"[WARN] {len(errs)}/366 MEPS days failed; see meps_8sites_unavailable.csv")
    else:
        pd.DataFrame(columns=["day", "error"]).to_csv(dest / "meps_8sites_unavailable.csv", index=False)

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(dest / "meps_8sites_daily.csv.gz", index=False, compression="gzip")

    # Grid audit table
    audit_rows = []
    for sname, rlat, rlon, gy, gx in SITES_8:
        sub = all_df[all_df["site"] == sname]
        glat = float(sub["lat"].iloc[0])
        glon = float(sub["lon"].iloc[0])
        dist_km = 111.32 * np.hypot(glat - rlat, (glon - rlon) * np.cos(np.radians(rlat)))
        audit_rows.append(
            {
                "site": sname,
                "req_lat": rlat,
                "req_lon": rlon,
                "grid_y": gy,
                "grid_x": gx,
                "grid_lat": glat,
                "grid_lon": glon,
                "dist_km": round(float(dist_km), 3),
                "cycles": int(sub["origin_utc"].nunique()),
                "rows": int(len(sub)),
                "ws_valid_frac": float(sub["wind_speed_ms"].notna().mean()),
                "sw_valid_frac": float(sub["sw_flux_wm2"].notna().mean()),
            }
        )
    pd.DataFrame(audit_rows).to_csv(dest / "meps_8sites_grid_audit.csv", index=False)

    # Cross-check Oslo and Fredrikstad temperatures against existing caches
    for sname, fname in (("Oslo", "meps_oslo_daily.csv.gz"), ("Fredrikstad", "meps_fredrikstad_daily.csv.gz")):
        old_path = dest / fname
        if old_path.exists():
            old_df = pd.read_csv(old_path, parse_dates=["origin_utc", "valid_utc"])
            new_sub = all_df[all_df["site"] == sname].merge(
                old_df[["origin_utc", "lead_from_origin", "temp_c"]],
                on=["origin_utc", "lead_from_origin"],
                suffixes=("_new", "_old"),
            )
            max_diff = float(np.abs(new_sub["temp_c_new"] - new_sub["temp_c_old"]).max())
            assert max_diff < 1e-4, f"{sname} mismatch vs {fname}: max_diff={max_diff}"
            print(f"[Verified] {sname} matches {fname} exactly (n={len(new_sub)}, max_diff={max_diff:.2e} C)")

    return all_df


def read_sensors() -> pd.DataFrame:
    s = pd.read_csv(STUDY.parents[1] / "Barug2025_sensordata.csv", parse_dates=["Timestamp"]).set_index("Timestamp")
    return s[list(model.CHANNELS.values())].rename(columns={v: k for k, v in model.CHANNELS.items()}).asfreq("h")


def extract_paths_for_site(site_df: pd.DataFrame, clock: str, sensors: pd.DataFrame, h: int):
    records = []
    for utc, group in site_df.groupby("origin_utc"):
        origin = utc.tz_convert(clock).tz_localize(None)
        ordered = group.sort_values("lead_from_origin").iloc[:h]
        valid = pd.DatetimeIndex(ordered.valid_utc).tz_convert(clock).tz_localize(None)
        expected = pd.date_range(origin + pd.Timedelta(hours=1), periods=h, freq="h")
        if expected[-1] > sensors.index[-1] or not valid.equals(expected):
            continue
        records.append((origin, ordered.temp_c.to_numpy()))
    times = pd.DatetimeIndex([r[0] for r in records])
    return times, np.stack([r[1] for r in records])


def fit_predict_hgb_load(
    times: pd.DatetimeIndex,
    pos: np.ndarray,
    sensors: pd.DataFrame,
    h: int,
    air_paths: dict[str, np.ndarray],
    *,
    training_weather: dict[str, str] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """Produce strictly causal monthly rolling HGB load forecasts for:
    - 'history' (no NWP air)
    - each candidate air_paths[key] (weather-informed HGB trained strictly < month_start)
    """
    lead = np.arange(1, h + 1)
    day, week, real = [model.shifted(sensors.I, lead - offset)[pos] for offset in (24, 168, 0)]
    valid = times.to_numpy()[:, None] + lead.astype("timedelta64[h]")
    hours = pd.DatetimeIndex(valid.ravel()).hour.to_numpy().reshape(day.shape)
    weekdays = pd.DatetimeIndex(valid.ravel()).dayofweek.to_numpy().reshape(day.shape)

    def expand(a):
        return np.broadcast_to(a, day.shape)

    base_feats = [
        day,
        week,
        expand(sensors.I.to_numpy()[pos, None]),
        expand(sensors.A.to_numpy()[pos, None]),
        np.sin(hours * 2 * np.pi / 24),
        np.cos(hours * 2 * np.pi / 24),
        weekdays,
        expand(lead),
    ]
    x_hist = np.stack(base_feats, axis=-1)
    a_day_lag = model.shifted(sensors.A, lead - 24)[pos]

    designs = {"history": x_hist}
    for k, air in air_paths.items():
        designs[k] = np.stack(base_feats + [air, air - a_day_lag], axis=-1)

    # Pre-allocate prediction arrays per month >= 2024-04
    preds = {k: np.full_like(real, np.nan) for k in designs}
    for month, part, start in model.partitions(times):
        if month < "2024-04":
            continue
        for k, design in designs.items():
            training_design = designs[training_weather.get(k, k)] if training_weather else design
            ok = model.finite(training_design, real)
            train = ok & (times + pd.Timedelta(hours=h) < start)
            test = part & model.finite(design)
            if train.sum() < 30 or not test.any():
                continue
            n_feat = design.shape[-1]
            X_tr = training_design[train].reshape(-1, n_feat)
            y_tr = (real[train] - day[train]).ravel()
            X_te = design[test].reshape(-1, n_feat)
            tree = HistGradientBoostingRegressor(
                max_iter=60,
                max_leaf_nodes=7,
                min_samples_leaf=40,
                early_stopping=False,
                random_state=2026,
            ).fit(X_tr, y_tr)
            preds[k][test] = np.maximum(0.0, day[test] + tree.predict(X_te).reshape(-1, h))
    return preds


def run_causal_8site_selection(meps_df: pd.DataFrame, sensors: pd.DataFrame, dest: Path):
    old_all = pd.read_csv(dest / "daily_matched_forecasts.csv.gz", parse_dates=["origin"])
    site_names = [s[0] for s in SITES_8]
    common_origins = set.intersection(*(set(meps_df[meps_df["site"] == sn]["origin_utc"]) for sn in site_names))

    choice_rows = []
    contrast_rows = []
    error_dump = []

    for h in (24, 6):
        truth, drivers = model.build_stat_drivers(sensors, h)
        ambient_full = truth["A"]
        stat_a_full = drivers["A"]["learned"]
        w_anchor = np.maximum(1.0 - np.arange(1, h + 1) / 6.0, 0.0)

        for clock in ("Europe/Oslo", "Etc/GMT-1", "UTC"):
            # Extract aligned 8-site MEPS paths for this (clock, h)
            site_air = {}
            times_ref = None
            for sn in site_names:
                sub = meps_df[(meps_df["site"] == sn) & (meps_df["origin_utc"].isin(common_origins))]
                t_s, arr_s = extract_paths_for_site(sub, clock, sensors, h)
                if times_ref is None:
                    times_ref = t_s
                else:
                    assert times_ref.equals(t_s), f"Origin mismatch for {sn}/{clock}/h={h}"
                site_air[sn] = arr_s

            times = times_ref
            pos = sensors.index.get_indexer(times)
            assert (pos >= 0).all()

            ref_hv = old_all[(old_all["h"] == h) & (old_all["target"] == "HV") & (old_all["clock"] == clock)].set_index("origin")
            common_mask = times.isin(ref_hv.index) & model.finite(ambient_full[pos], sensors.oil.to_numpy()[pos + h])

            # Build strictly causal monthly selection paths over ALL available origins (Jan-Dec)
            # so training history for month m only uses causal choices from completed months < m.
            a_obs = ambient_full[pos]
            causal_best_air = np.full((len(times), h), np.nan)
            causal_ens_air = np.full((len(times), h), np.nan)
            equal_ens_air = np.mean(np.stack([site_air[sn] for sn in site_names], axis=0), axis=0)

            months_all = times.to_period("M")
            for m_per in months_all.unique():
                m_str = str(m_per)
                m_mask = np.asarray(months_all == m_per)
                past = (times + pd.Timedelta(hours=h) < m_per.start_time) & model.finite(a_obs)
                if past.sum() >= 14:
                    maes = {sn: float(np.mean(np.abs(site_air[sn][past] - a_obs[past]))) for sn in site_names}
                    mses = {sn: float(np.mean(np.square(site_air[sn][past] - a_obs[past]))) for sn in site_names}
                    best_site = min(site_names, key=lambda sn: maes[sn])
                    inv_mse = {sn: 1.0 / max(mses[sn], 1e-6) for sn in site_names}
                    inv_sum = sum(inv_mse.values())
                    weights = {sn: inv_mse[sn] / inv_sum for sn in site_names}
                else:
                    # Initial Jan warmup before first completed month: equal-weight fallback (no peeking!)
                    maes = {sn: np.nan for sn in site_names}
                    best_site = "equal_warmup"
                    weights = {sn: 1.0 / len(site_names) for sn in site_names}

                if best_site == "equal_warmup":
                    causal_best_air[m_mask] = equal_ens_air[m_mask]
                else:
                    causal_best_air[m_mask] = site_air[best_site][m_mask]
                causal_ens_air[m_mask] = sum(weights[sn] * site_air[sn][m_mask] for sn in site_names)

                if m_str >= "2024-04":
                    best_mae_val = maes.get(best_site, np.nan)
                    choice_rows.append(
                        {
                            "clock": clock,
                            "h": h,
                            "month": m_str,
                            "past_origins": int(past.sum()),
                            "chosen_single_site": best_site,
                            "chosen_past_air_mae": best_mae_val,
                            "fredrikstad_past_air_mae": maes["Fredrikstad"],
                            "halden_past_air_mae": maes["Halden"],
                            "oslo_past_air_mae": maes["Oslo"],
                            **{f"w_{sn}": round(weights[sn], 4) for sn in site_names},
                        }
                    )

            # Candidate air selectors & individual sites
            candidates = {
                "causal_best_site": causal_best_air,
                "causal_inv_mse_ens": causal_ens_air,
                "equal_8site_ens": equal_ens_air,
                **{f"site_{sn}": site_air[sn] for sn in site_names},
            }
            # Train causal HGB load predictors once for all candidate air pathways
            hgb_preds = fit_predict_hgb_load(times, pos, sensors, h, candidates)

            # Evaluate 2x2 dual-pathway factorial on strictly paired common origins (m >= 2024-04)
            stat_air = stat_a_full[pos]
            sensor_a0 = sensors.A.to_numpy()[pos, None]
            oil_all = sensors.oil.to_numpy()

            # Precompute fitted physical RC2 params per (month, target)
            phys_cache = {}
            for month, part, start in model.partitions(times):
                if month < "2024-04":
                    continue
                for target in ("HV", "LV"):
                    phys_cache[(month, target)] = model.physical_fit_2state(sensors, target, start)
                phys_cache[(month, "oil")] = model.physical_fit(sensors, "oil", start)

            eval_mask_global = (
                common_mask
                & (times >= pd.Timestamp("2024-04-01"))
                & model.finite(stat_air, hgb_preds["history"], *(hgb_preds[k] for k in candidates))
            )
            for cname, air_c in candidates.items():
                # Keep full error trajectories for main comparators for Part A2 / C
                keep_detail = cname in ("causal_best_site", "causal_inv_mse_ens", "site_Oslo", "site_Fredrikstad")
                cell_rows = []
                for month, part, _ in model.partitions(times):
                    if month < "2024-04":
                        continue
                    te = eval_mask_global & part
                    if not te.any():
                        continue
                    p_te = pos[te]
                    t_te = times[te]
                    air_raw = air_c[te]
                    air_anc = w_anchor * sensor_a0[te] + (1.0 - w_anchor) * air_raw
                    air_loc = stat_air[te]
                    cur_hist = hgb_preds["history"][te]
                    cur_wx = hgb_preds[cname][te]

                    for target in ("HV", "LV"):
                        po, pg = phys_cache[(month, target)]
                        y_hs = sensors[target].to_numpy()[p_te + h]
                        y_oil = oil_all[p_te + h]
                        hs0 = sensors[target].to_numpy()[p_te]
                        oil0 = oil_all[p_te]
                        for sky_label, air_mat in (("raw", air_raw), ("anchor", air_anc)):
                            # 4 cells: off_off (local, hist), on_off (local, wx), off_on (nwp, hist), on_on (nwp, wx)
                            for cell_name, a_use, i_use in (
                                ("off_off", air_loc, cur_hist),
                                ("on_off", air_loc, cur_wx),
                                ("off_on", air_mat, cur_hist),
                                ("on_on", air_mat, cur_wx),
                            ):
                                o_hat = model.propagate(po, oil0, a_use, i_use)
                                h_hat = model.propagate_2state(po, pg, oil0, hs0, a_use, i_use)
                                e_oil = o_hat - y_oil
                                e_hs = h_hat - y_hs
                                e_grad = (h_hat - o_hat) - (y_hs - y_oil)
                                df_cell = pd.DataFrame(
                                    {
                                        "origin": t_te,
                                        "month": month,
                                        "selector": cname,
                                        "clock": clock,
                                        "h": h,
                                        "target": target,
                                        "sky": sky_label,
                                        "cell": cell_name,
                                        "actual_hs": y_hs,
                                        "actual_oil": y_oil,
                                        "pred_hs": h_hat,
                                        "pred_oil": o_hat,
                                        "e_hs": e_hs,
                                        "e_oil": e_oil,
                                        "e_grad": e_grad,
                                        "abs_hs": np.abs(e_hs),
                                        "abs_oil": np.abs(e_oil),
                                        "abs_grad": np.abs(e_grad),
                                    }
                                )
                                cell_rows.append(df_cell)

                df_sel = pd.concat(cell_rows, ignore_index=True)
                if keep_detail:
                    error_dump.append(df_sel)

                for (target, sky_label), g in df_sel.groupby(["target", "sky"]):
                    ref_old = old_all[(old_all["h"] == h) & (old_all["clock"] == clock) & (old_all["target"] == target)].set_index("origin")
                    for metric in ("abs_hs", "abs_oil", "abs_grad"):
                        piv = g.pivot(index=["origin", "month"], columns="cell", values=metric).dropna()
                        a, b, c, d = [piv[k] for k in ("off_off", "on_off", "off_on", "on_on")]
                        rec = {
                            "selector": cname,
                            "clock": clock,
                            "h": h,
                            "target": target,
                            "sky": sky_label,
                            "metric": metric.replace("abs_", ""),
                            "n": int(len(piv)),
                        }
                        # Also compare vs old_local (local_learned from daily_matched_forecasts) on hs
                        old_err = np.abs(ref_old["local_learned"] - ref_old["actual"]).reindex(piv.index.get_level_values("origin")).to_numpy()
                        contrasts = {
                            "off_off": a,
                            "on_off": b,
                            "off_on": c,
                            "on_on": d,
                            "net": a - d,
                            "load_only": a - b,
                            "air_only": a - c,
                            "interaction": (a - b) - (c - d),
                            "old_local_mae": pd.Series(old_err, index=piv.index),
                            "vs_old_local": pd.Series(old_err, index=piv.index) - d,
                        }
                        for k_name, ser in contrasts.items():
                            rec[k_name] = float(ser.groupby("month").mean().mean())
                            if k_name in ("net", "load_only", "air_only", "interaction", "vs_old_local"):
                                lo, hi = model.block_interval(ser.rename("gain").reset_index(), "gain", 7)
                                rec[k_name + "_lo"] = float(lo)
                                rec[k_name + "_hi"] = float(hi)
                        contrast_rows.append(rec)

    choices_df = pd.DataFrame(choice_rows)
    choices_df.to_csv(dest / "meps_8sites_monthly_choices.csv", index=False)
    contrasts_df = pd.DataFrame(contrast_rows)
    contrasts_df.to_csv(dest / "meps_8sites_causal_selection.csv", index=False)
    pd.concat(error_dump, ignore_index=True).to_csv(
        dest / "meps_8sites_dual_pathway_errors.csv.gz", index=False, compression="gzip", float_format="%.7g"
    )

    print("\n=== Strictly Causal 8-Site MEPS Selection Summary (HV, anchor sky, Europe/Oslo) ===")
    sub = contrasts_df[
        (contrasts_df["clock"] == "Europe/Oslo")
        & (contrasts_df["target"] == "HV")
        & (contrasts_df["sky"] == "anchor")
        & (contrasts_df["metric"] == "hs")
    ][["h", "selector", "n", "off_off", "on_off", "off_on", "on_on", "net", "net_lo", "net_hi", "vs_old_local"]]
    print(sub.round(4).to_string(index=False))

    print("\n=== Monthly Causal Best-Site Discovery (Europe/Oslo, h=24) ===")
    m_oslo = choices_df[(choices_df["clock"] == "Europe/Oslo") & (choices_df["h"] == 24)]
    print(m_oslo[["month", "past_origins", "chosen_single_site", "chosen_past_air_mae", "fredrikstad_past_air_mae", "oslo_past_air_mae"]].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=HOME / "results")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-fetch", action="store_true")
    args = parser.parse_args()

    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.skip_fetch and (dest / "meps_8sites_daily.csv.gz").exists():
            meps_df = pd.read_csv(dest / "meps_8sites_daily.csv.gz", parse_dates=["reference_utc", "origin_utc", "valid_utc"])
        else:
            meps_df = fetch_or_load_8sites(dest, workers=args.workers)
        sensors = read_sensors()
        run_causal_8site_selection(meps_df, sensors, dest)


if __name__ == "__main__":
    main()
