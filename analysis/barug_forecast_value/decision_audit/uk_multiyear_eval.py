"""Multi-year (2021-2025) and Penmanshiel 2024 causal NWP + thermal tail evaluation across 41 UK turbines.

Implements:
  --mode pen2024   : Evaluate Penmanshiel 2024 (WT11-15) with Open-Meteo ICON-EU day2 under matched Kelmarsh H2 split.
  --mode multiyear : Evaluate all available farms/years (Kelmarsh 2021-2024, Penmanshiel 2021-2024, Towie 2021-2025)
                     using causal 00Z NCAR GFS interpolated from f012..f036 to 12 UTC +1..24h, plus 80m vs 10m wind,
                     GFS vs ICON-EU agreement on 2024-2025, seasonal cold-regime decoupling, and high-temp alerts.
"""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from direct_load_service_check import RESULTS, model
from uk_multiyear_extract import CACHE, HOURLY_DIR, REPO_DATA, extract_kelmarsh, extract_penmanshiel, extract_towie
from uk_tail_conformal_upgrade import prepare_asset_frame, select_causal_prob_threshold

GFS_CSV = CACHE / "ncar_gfs_uk_2021_2025.csv"
S3_GFS_CSV = CACHE / "s3_gfs_extra.csv"
LEADS_3H = np.array([12, 15, 18, 21, 24, 27, 30, 33, 36], dtype=float)
LEADS_1H = np.arange(13, 37, dtype=float)


def load_combined_gfs() -> pd.DataFrame:
    """Merge NCAR and AWS S3 GFS caches cleanly without duplicate (issue_date, lead_h, site) rows."""
    parts = [pd.read_csv(p) for p in (GFS_CSV, S3_GFS_CSV) if p.exists() and p.stat().st_size > 0]
    if not parts:
        raise FileNotFoundError(f"No GFS caches found at {GFS_CSV} or {S3_GFS_CSV}")
    df = pd.concat(parts, ignore_index=True)
    df["issue_date"] = df["issue_date"].astype(str)
    df = df.drop_duplicates(subset=["issue_date", "lead_h", "site"], keep="first")
    return df


def build_gfs_hourly_for_site(site: str, wind_col: str = "wind_10m_ms", gfs_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Linearly interpolate 00Z 3-hourly GFS forecasts (f012..f036) onto exact target valid hours for 12Z origins."""
    df = gfs_df if gfs_df is not None else load_combined_gfs()
    sub = df[df["site"] == site].copy()
    sub["issue_date"] = sub["issue_date"].astype(str)
    # Only keep complete days with all 9 3-hourly leads
    piv_t = sub.pivot_table(index="issue_date", columns="lead_h", values="air_2m_C")
    piv_w = sub.pivot_table(index="issue_date", columns="lead_h", values=wind_col)
    ok = piv_t.dropna(subset=LEADS_3H).index.intersection(piv_w.dropna(subset=LEADS_3H).index)

    rows = []
    for day in sorted(ok):
        t_vals = np.interp(LEADS_1H, LEADS_3H, piv_t.loc[day, LEADS_3H].to_numpy(dtype=float))
        w_vals = np.interp(LEADS_1H, LEADS_3H, piv_w.loc[day, LEADS_3H].to_numpy(dtype=float))
        base = pd.Timestamp(day)  # 00:00 UTC of issue_date
        for h_idx, lead00 in enumerate(LEADS_1H):
            rows.append((base + pd.Timedelta(hours=int(lead00)), float(t_vals[h_idx]), float(w_vals[h_idx])))
    wx = pd.DataFrame(rows, columns=["time", "air", "wind"]).drop_duplicates("time").set_index("time").sort_index()
    return wx


def run_symmetric_suite(farm_name: str, hour: pd.DataFrame, wx: pd.DataFrame,
                        lc: str, tc: str, te: str, thresholds: list[int],
                        window_max: bool, nwp_tag: str = "gfs_10m") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run fair symmetric baseline + HGB + q85 + classifier evaluation across endpoint or 24h window_max."""
    assets = sorted(hour["asset"].unique())
    frames = []
    for idx_a, a in enumerate(assets):
        part = hour[hour["asset"] == a].copy()
        if len(part) < 500:
            continue
        # Guard assets missing pre-lc or pre-tc windows cleanly inside try/check
        end_lt_lc = part["time"] < (pd.Timestamp(lc) - pd.Timedelta(hours=24))
        between_lc_tc = (part["time"] >= pd.Timestamp(lc)) & (part["time"] < pd.Timestamp(tc))
        if end_lt_lc.sum() < 200 or between_lc_tc.sum() < 200:
            continue
        try:
            df_a = prepare_asset_frame(part, wx, idx_a, lc, tc, te, window_max)
        except Exception as e:
            print(f"  skip {farm_name}/{a}: {e}", flush=True)
            continue
        if not df_a.empty:
            frames.append(df_a)

    if not frames:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).sort_values(["origin", "asset"]).reset_index(drop=True)
    df["month"] = df["origin"].dt.to_period("M")

    common_feats = [
        "asset_idx", "T0", "dT_1h", "dT_6h", "T_past_peak24",
        "I0", "I0_sq", "I_roll6", "A0", "W0",
        "air_mean", "air_max", "air_min", "air_end",
        "wind_mean", "wind_max", "wind_min", "wind_end", "wind_gt15_cnt", "wind_gt20_cnt",
        "doy_sin", "doy_cos",
    ]
    ih_feats = common_feats + ["ih_mean", "ih_max", "ih_end", "ih_sq_mean", "rc_history"]
    iw_feats = common_feats + ["iw_mean", "iw_max", "iw_end", "iw_sq_mean", "rc_weather"]
    dw_feats = common_feats + ["iw_mean", "iw_max", "iw_end", "iw_sq_mean"]

    tc_ts = pd.Timestamp(tc)
    test_months = sorted(df.loc[df["origin"] >= tc_ts, "month"].unique())

    preds = {k: np.full(len(df), np.nan) for k in [
        "rc_hgb_history", "rc_hgb_weather", "direct_hgb_no_service", "direct_hgb_weather",
        "rc_q85_weather", "direct_q85_no_service", "direct_q85_weather",
    ]}
    for th in thresholds:
        for ck in ("clf_rc_weather", "clf_direct_no_service", "clf_direct_weather"):
            preds[f"{ck}_{th}"] = np.zeros(len(df), dtype=int)

    for m in test_months:
        tr = (df["end_time"] < m.start_time) & np.isfinite(df["actual"]) & np.isfinite(df["rc_weather"])
        te_m = (df["month"] == m) & np.isfinite(df["actual"]) & np.isfinite(df["rc_weather"])
        if tr.sum() < 200 or not te_m.any():
            continue

        # 1. Symmetrical HGB L1 point models
        for key, cols, base_col in [
            ("rc_hgb_history", ih_feats, "rc_history"),
            ("rc_hgb_weather", iw_feats, "rc_weather"),
            ("direct_hgb_no_service", common_feats, "T0"),
            ("direct_hgb_weather", dw_feats, "T0"),
        ]:
            fit = HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=120, max_leaf_nodes=20,
                learning_rate=0.06, min_samples_leaf=20, l2_regularization=1.0,
                categorical_features=[0], random_state=2026,
            ).fit(df.loc[tr, cols], df.loc[tr, "actual"] - df.loc[tr, base_col])
            preds[key][te_m] = df.loc[te_m, base_col] + fit.predict(df.loc[te_m, cols])

        # 2. Symmetric q85 quantile upper-tail estimators
        for key, cols, base_col in [
            ("rc_q85_weather", iw_feats, "rc_weather"),
            ("direct_q85_no_service", common_feats, "T0"),
            ("direct_q85_weather", dw_feats, "T0"),
        ]:
            fit_q = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.85, max_iter=120, max_leaf_nodes=20,
                learning_rate=0.06, min_samples_leaf=20, l2_regularization=1.0,
                categorical_features=[0], random_state=2026,
            ).fit(df.loc[tr, cols], df.loc[tr, "actual"] - df.loc[tr, base_col])
            preds[key][te_m] = df.loc[te_m, base_col] + fit_q.predict(df.loc[te_m, cols])

        # 3. Symmetrical causal calibrated threshold classifiers
        for th in thresholds:
            y_bin_tr = (df.loc[tr, "actual"].to_numpy() >= th)
            if y_bin_tr.sum() < 10:
                continue
            for ck, cols in [
                ("clf_rc_weather", iw_feats),
                ("clf_direct_no_service", common_feats),
                ("clf_direct_weather", dw_feats),
            ]:
                tr_idx = np.where(tr)[0]
                cut = int(len(tr_idx) * 0.65)
                in_tr = tr_idx[:cut]
                in_val = tr_idx[cut:]
                p_star = 0.35
                if df.loc[in_tr, "actual"].ge(th).sum() >= 5 and df.loc[in_val, "actual"].ge(th).sum() >= 3:
                    val_start = df.loc[in_val[0], "origin"]
                    in_tr = [i for i in in_tr if df.loc[i, "end_time"] < val_start]
                    if len(in_tr) >= 100 and df.loc[in_tr, "actual"].ge(th).sum() >= 5:
                        c_in = HistGradientBoostingClassifier(
                            max_iter=100, max_leaf_nodes=15, learning_rate=0.06,
                            min_samples_leaf=20, categorical_features=[0], random_state=2026,
                        ).fit(df.loc[in_tr, cols], df.loc[in_tr, "actual"] >= th)
                        p_val = c_in.predict_proba(df.loc[in_val, cols])[:, 1]
                        p_star = select_causal_prob_threshold(df.loc[in_val, "actual"].to_numpy() >= th, p_val)
                c_full = HistGradientBoostingClassifier(
                    max_iter=100, max_leaf_nodes=15, learning_rate=0.06,
                    min_samples_leaf=20, categorical_features=[0], random_state=2026,
                ).fit(df.loc[tr, cols], y_bin_tr)
                p_test = c_full.predict_proba(df.loc[te_m, cols])[:, 1]
                preds[f"{ck}_{th}"][te_m] = (p_test >= p_star).astype(int)

    for k, v in preds.items():
        df[k] = v

    sub = df[df["origin"] >= tc_ts].dropna(subset=["rc_weather", "rc_hgb_weather", "direct_hgb_no_service", "direct_hgb_weather"]).copy()
    sub["farm"] = farm_name
    sub["mode"] = "window_max" if window_max else "endpoint"
    sub["nwp"] = nwp_tag
    sub["yr_month"] = sub["origin"].dt.strftime("%Y-%m")

    # Compute pairwise contrasts with 7-day block bootstrap intervals on daily farm means
    sub["rc_th_gain"] = (sub["rc_history"] - sub["actual"]).abs() - (sub["rc_weather"] - sub["actual"]).abs()
    sub["rc_hgb_gain"] = (sub["rc_hgb_history"] - sub["actual"]).abs() - (sub["rc_hgb_weather"] - sub["actual"]).abs()
    sub["dir_hgb_gain"] = (sub["direct_hgb_no_service"] - sub["actual"]).abs() - (sub["direct_hgb_weather"] - sub["actual"]).abs()
    sub["hgb_inter"] = sub["rc_hgb_gain"] - sub["dir_hgb_gain"]
    sub["hgb_sys_gain"] = (sub["direct_hgb_no_service"] - sub["actual"]).abs() - (sub["rc_hgb_weather"] - sub["actual"]).abs()
    sub["ridge_sys_gain"] = (sub["ridge_no_service"] - sub["actual"]).abs() - (sub["rc_weather"] - sub["actual"]).abs()
    sub["direct_ridge_gain"] = (sub["ridge_no_service"] - sub["actual"]).abs() - (sub["ridge_weather"] - sub["actual"]).abs()

    daily = sub.groupby(["origin", "yr_month"], as_index=False)[
        ["rc_th_gain", "direct_ridge_gain", "ridge_sys_gain",
         "rc_hgb_gain", "dir_hgb_gain", "hgb_inter", "hgb_sys_gain"]
    ].mean().rename(columns={"yr_month": "month"})

    sum_rows = []
    for metric in ["rc_th_gain", "direct_ridge_gain", "ridge_sys_gain",
                   "rc_hgb_gain", "dir_hgb_gain", "hgb_inter", "hgb_sys_gain"]:
        d_fin = daily.dropna(subset=[metric])
        lo, hi = model.block_interval(d_fin, metric, 7) if len(d_fin) >= 14 else (np.nan, np.nan)
        sum_rows.append(dict(
            farm=farm_name, mode=sub["mode"].iloc[0], nwp=nwp_tag, n_assets=sub["asset"].nunique(),
            days=len(d_fin), rows=len(sub), metric=metric,
            mean=float(d_fin.groupby("month")[metric].mean().mean()) if len(d_fin) else np.nan,
            lo=lo, hi=hi,
        ))
    # Raw MAEs per model
    for mcol in ["rc_history", "rc_weather", "ridge_no_service", "ridge_weather",
                 "rc_hgb_history", "rc_hgb_weather", "direct_hgb_no_service", "direct_hgb_weather"]:
        d_m = sub.assign(err=(sub[mcol] - sub["actual"]).abs()).dropna(subset=["err"])
        daily_m = d_m.groupby(["origin", "yr_month"], as_index=False)["err"].mean().rename(columns={"yr_month": "month"})
        lo, hi = model.block_interval(daily_m, "err", 7) if len(daily_m) >= 14 else (np.nan, np.nan)
        sum_rows.append(dict(
            farm=farm_name, mode=sub["mode"].iloc[0], nwp=nwp_tag, n_assets=sub["asset"].nunique(),
            days=len(daily_m), rows=len(d_m), metric=f"mae_{mcol}",
            mean=float(daily_m.groupby("month")["err"].mean().mean()) if len(daily_m) else np.nan,
            lo=lo, hi=hi,
        ))

    # Alert metrics
    alert_rows = []
    alert_models = [
        ("rc_weather", lambda g, th: g["rc_weather"] >= th),
        ("ridge_no_service", lambda g, th: g["ridge_no_service"] >= th),
        ("ridge_weather", lambda g, th: g["ridge_weather"] >= th),
        ("rc_hgb_weather", lambda g, th: g["rc_hgb_weather"] >= th),
        ("direct_hgb_no_service", lambda g, th: g["direct_hgb_no_service"] >= th),
        ("direct_hgb_weather", lambda g, th: g["direct_hgb_weather"] >= th),
        ("rc_q85_weather", lambda g, th: g["rc_q85_weather"] >= th),
        ("direct_q85_no_service", lambda g, th: g["direct_q85_no_service"] >= th),
        ("direct_q85_weather", lambda g, th: g["direct_q85_weather"] >= th),
        ("clf_rc_weather", lambda g, th: g[f"clf_rc_weather_{th}"] == 1),
        ("clf_direct_no_service", lambda g, th: g[f"clf_direct_no_service_{th}"] == 1),
        ("clf_direct_weather", lambda g, th: g[f"clf_direct_weather_{th}"] == 1),
    ]
    for th in thresholds:
        act = sub["actual"] >= th
        for mname, fn in alert_models:
            al = fn(sub, th)
            tp = int((act & al).sum())
            fp = int((~act & al).sum())
            fn_cnt = int((act & ~al).sum())
            prec = tp / (tp + fp) if (tp + fp) else np.nan
            rec = tp / (tp + fn_cnt) if (tp + fn_cnt) else np.nan
            f1 = 2 * tp / (2 * tp + fp + fn_cnt) if (2 * tp + fp + fn_cnt) else 0.0
            alert_rows.append(dict(
                farm=farm_name, mode=sub["mode"].iloc[0], nwp=nwp_tag, threshold=th, model=mname,
                n=len(sub), positives=int(act.sum()), tp=tp, fp=fp, fn=fn_cnt,
                precision=prec, recall=rec, f1=f1,
            ))

    return sub, pd.DataFrame(sum_rows), pd.DataFrame(alert_rows)


def run_pen2024():
    pen_hr_path = HOURLY_DIR / "penmanshiel_2024_wt11_15.csv.gz"
    if not pen_hr_path.exists():
        hour, audit = extract_penmanshiel(years=(2024,))
    else:
        hour = pd.read_csv(pen_hr_path, parse_dates=["time"])
    print(f"Penmanshiel 2024 WT11-15 summary: {len(hour)} hourly rows, T max={hour['T'].max():.2f} C, >=80C hrs={(hour['T']>=80).sum()}", flush=True)
    wx_df = pd.read_csv(CACHE / "penmanshiel_icon_eu_2024.csv.gz", parse_dates=["time"]).set_index("time")
    wx_df = wx_df.rename(columns={"temperature_2m_previous_day2": "air", "wind_speed_10m_previous_day2": "wind"})[["air", "wind"]]

    all_d, all_s, all_a = [], [], []
    for wmax in (False, True):
        d, s, a = run_symmetric_suite("penmanshiel_2024", hour, wx_df, "2024-04-01", "2024-07-01", "2025-01-01", [70, 80, 90], wmax, "icon_eu_day2")
        all_d.append(d); all_s.append(s); all_a.append(a)
        print(f"\n=== PENMANSHIEL 2024 ({'window_max' if wmax else 'endpoint'}) ===")
        print(s[s["metric"].str.endswith("gain") | (s["metric"] == "hgb_inter")][["metric", "days", "mean", "lo", "hi"]].to_string(index=False))
        print(a[a["threshold"].isin([80, 90])][["threshold", "model", "positives", "tp", "fp", "precision", "recall", "f1"]].to_string(index=False))

    pd.concat(all_d, ignore_index=True).to_csv(RESULTS / "penmanshiel_2024_daily.csv.gz", index=False)
    pd.concat(all_s, ignore_index=True).to_csv(RESULTS / "penmanshiel_2024_summary.csv", index=False)
    pd.concat(all_a, ignore_index=True).to_csv(RESULTS / "penmanshiel_2024_alerts.csv", index=False)


def check_gfs_vs_iconeu(gfs_df: pd.DataFrame | None = None):
    """Compare overlapping 2024-2025 GFS causal forecasts vs Open-Meteo ICON-EU day2."""
    gfs_df = gfs_df if gfs_df is not None else load_combined_gfs()
    rows = []
    specs = [
        ("kelmarsh", REPO_DATA / "kelmarsh_2024" / "icon_eu_previous_day2.json", "json", "2024-01-01", "2024-12-31"),
        ("penmanshiel", CACHE / "penmanshiel_icon_eu_2024.csv.gz", "csv", "2024-01-01", "2024-12-31"),
        ("towie", REPO_DATA / "uk_forecast_archive" / "towie_icon_eu_2021_2025.csv.gz", "csv", "2024-01-01", "2025-12-31"),
    ]
    for site, path, kind, d0, d1 in specs:
        if not path.exists():
            continue
        if kind == "json":
            ic = pd.DataFrame(json.loads(path.read_bytes())["hourly"])
            ic["time"] = pd.to_datetime(ic["time"])
        else:
            ic = pd.read_csv(path, parse_dates=["time"])
        ic = ic.set_index("time")[["temperature_2m_previous_day2", "wind_speed_10m_previous_day2"]].loc[d0:d1]
        g10 = build_gfs_hourly_for_site(site, "wind_10m_ms", gfs_df=gfs_df)
        g80 = build_gfs_hourly_for_site(site, "wind_80m_ms", gfs_df=gfs_df)
        m = ic.join(g10.rename(columns={"air": "g_air", "wind": "g_w10"}), how="inner").join(g80[["wind"]].rename(columns={"wind": "g_w80"}), how="inner").dropna()
        if len(m) < 100:
            continue
        rows.append(dict(
            site=site, overlap_hours=len(m),
            air_corr=float(m["temperature_2m_previous_day2"].corr(m["g_air"])),
            air_mae=float((m["temperature_2m_previous_day2"] - m["g_air"]).abs().mean()),
            w10_corr=float(m["wind_speed_10m_previous_day2"].corr(m["g_w10"])),
            w10_mae=float((m["wind_speed_10m_previous_day2"] - m["g_w10"]).abs().mean()),
            w80_vs_ic10_corr=float(m["wind_speed_10m_previous_day2"].corr(m["g_w80"])),
        ))
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "uk_multiyear_nwp_agreement.csv", index=False)
    print("\n=== GFS vs ICON-EU OVERLAP ===", flush=True)
    print(res.to_string(index=False))


def run_multiyear():
    audits = []
    kel_p = HOURLY_DIR / "kelmarsh_2021_2024.csv.gz"
    pen_p = HOURLY_DIR / "penmanshiel_2021_2024.csv.gz"
    tow_p = HOURLY_DIR / "towie_2021_2025.csv.gz"

    kel_hr, a1 = (pd.read_csv(kel_p, parse_dates=["time"]), []) if kel_p.exists() else extract_kelmarsh()
    pen_hr, a2 = (pd.read_csv(pen_p, parse_dates=["time"]), []) if pen_p.exists() else extract_penmanshiel()
    tow_hr, a3 = (pd.read_csv(tow_p, parse_dates=["time"]), []) if tow_p.exists() else extract_towie()
    audits = a1 + a2 + a3
    if audits:
        pd.DataFrame(audits).to_csv(RESULTS / "uk_multiyear_scada_audit.csv", index=False)

    gfs_all = load_combined_gfs()
    check_gfs_vs_iconeu(gfs_all)

    configs = [
        ("kelmarsh_my", "kelmarsh", kel_hr, "2022-01-01", "2022-07-01", "2025-01-01", [70, 80]),
        ("penmanshiel_my", "penmanshiel", pen_hr, "2022-01-01", "2022-07-01", "2025-01-01", [70, 80, 90]),
        ("towie_my", "towie", tow_hr, "2022-01-01", "2022-07-01", "2026-01-01", [60, 70]),
    ]

    all_d, all_s, all_a = [], [], []
    # Run primary 10m wind across both endpoint & window_max, plus 80m hub-height ablation on window_max
    for label, site, hr, lc, tc, te, thrs in configs:
        print(f"Running {label} gfs_10m ...", flush=True)
        wx10 = build_gfs_hourly_for_site(site, "wind_10m_ms", gfs_df=gfs_all)
        for wmax in (False, True):
            d, s, a = run_symmetric_suite(label, hr, wx10, lc, tc, te, thrs, wmax, "gfs_10m")
            print(f"  done {label} {'window_max' if wmax else 'endpoint'} rows={len(d)}", flush=True)
            if not d.empty:
                all_d.append(d); all_s.append(s); all_a.append(a)
        print(f"Running {label} gfs_80m (window_max) ...", flush=True)
        wx80 = build_gfs_hourly_for_site(site, "wind_80m_ms", gfs_df=gfs_all)
        d80, s80, a80 = run_symmetric_suite(label, hr, wx80, lc, tc, te, thrs, True, "gfs_80m")
        print(f"  done {label} gfs_80m rows={len(d80)}", flush=True)
        if not d80.empty:
            all_d.append(d80); all_s.append(s80); all_a.append(a80)

    daily_all = pd.concat(all_d, ignore_index=True)
    sum_all = pd.concat(all_s, ignore_index=True)
    alert_all = pd.concat(all_a, ignore_index=True)

    # Seasonal cold-regime decoupling analysis across both endpoint and window_max (A0 <= 8 C in Jan-Apr vs Nov-Dec vs warm > 8 C)
    reg_rows = []
    for mode_lbl in ("endpoint", "window_max"):
        g10_sub = daily_all[(daily_all["nwp"] == "gfs_10m") & (daily_all["mode"] == mode_lbl)].copy()
        g10_sub["cal_month"] = g10_sub["origin"].dt.month
        g10_sub["regime"] = np.where(
            g10_sub["A0"] > 8.0, "warm_gt8",
            np.where(g10_sub["cal_month"].isin([11, 12]), "cold_nov_dec",
                     np.where(g10_sub["cal_month"].isin([1, 2, 3, 4]), "cold_jan_apr", "cold_other"))
        )
        for (farm, reg), rg in g10_sub.groupby(["farm", "regime"]):
            d_rg = rg.groupby(["origin", "yr_month"], as_index=False)[["rc_th_gain", "rc_hgb_gain", "dir_hgb_gain", "hgb_sys_gain", "hgb_inter"]].mean().rename(columns={"yr_month": "month"})
            for mcol in ["rc_th_gain", "rc_hgb_gain", "dir_hgb_gain", "hgb_sys_gain", "hgb_inter"]:
                lo, hi = model.block_interval(d_rg, mcol, 7) if len(d_rg) >= 14 else (np.nan, np.nan)
                reg_rows.append(dict(farm=farm, mode=mode_lbl, regime=reg, days=len(d_rg), asset_days=len(rg),
                                     metric=mcol, mean=float(d_rg[mcol].mean()), lo=lo, hi=hi))

        # Within-month demeaned test of cold regime effect (is A0 <= 8 still associated with higher gain inside fixed calendar months?)
        for farm, fg in g10_sub.groupby("farm"):
            fg = fg.copy()
            fg["cold"] = (fg["A0"] <= 8.0).astype(float)
            both_m = fg.groupby("cal_month")["cold"].agg(lambda s: 0.0 < s.mean() < 1.0)
            mix = fg[fg["cal_month"].isin(both_m.index[both_m])].copy()
            if len(mix) >= 100:
                for mcol in ["rc_th_gain", "rc_hgb_gain", "dir_hgb_gain", "hgb_sys_gain"]:
                    c_dm = mix["cold"] - mix.groupby("cal_month")["cold"].transform("mean")
                    y_dm = mix[mcol] - mix.groupby("cal_month")[mcol].transform("mean")
                    beta = float((c_dm * y_dm).sum() / max((c_dm ** 2).sum(), 1e-9))
                    reg_rows.append(dict(farm=farm, mode=mode_lbl, regime="within_month_cold_diff", days=mix["origin"].nunique(),
                                         asset_days=len(mix), metric=mcol, mean=beta, lo=np.nan, hi=np.nan))

    reg_df = pd.DataFrame(reg_rows)
    daily_all.to_csv(RESULTS / "uk_multiyear_daily.csv.gz", index=False)
    sum_all.to_csv(RESULTS / "uk_multiyear_summary.csv", index=False)
    alert_all.to_csv(RESULTS / "uk_multiyear_alerts.csv", index=False)
    reg_df.to_csv(RESULTS / "uk_multiyear_regimes.csv", index=False)

    print("\n=== MULTI-YEAR CONTRASTS SUMMARY ===")
    print(sum_all[~sum_all["metric"].str.startswith("mae_")][["farm", "mode", "nwp", "n_assets", "days", "metric", "mean", "lo", "hi"]].round(4).to_string(index=False))
    print("\n=== SEASONAL COLD-REGIME DECOUPLING (WINDOW_MAX, GFS 10M) ===")
    print(reg_df.round(4).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["pen2024", "multiyear"], required=True)
    args = parser.parse_args()
    if args.mode == "pen2024":
        with threadpool_limits(limits=1):
            run_pen2024()
    else:
        run_multiyear()
