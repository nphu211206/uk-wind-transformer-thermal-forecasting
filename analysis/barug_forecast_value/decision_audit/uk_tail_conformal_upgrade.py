"""Fair nonlinear HGB, quantile, and causal threshold alert upgrades on UK wind-farm transformers.

Runs identically across Kelmarsh (2024, 6 turbines) and Hill of Towie (2025, 21 turbines)
for both +24h endpoint and 24h window-max targets, upgrading both the physical RC + load-service
architecture and the direct no-service architecture symmetrically.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from direct_load_service_check import RESULTS, model

DATA_ROOT = Path(__file__).resolve().parents[3] / "data" / "discovered"


def load_kelmarsh():
    hour = pd.read_csv(DATA_ROOT / "kelmarsh_2024" / "kelmarsh_hourly_verified.csv.gz", parse_dates=["time"])
    data = json.loads((DATA_ROOT / "kelmarsh_2024" / "icon_eu_previous_day2.json").read_bytes())
    wx = pd.DataFrame(data["hourly"]).set_index("time")
    wx.index = pd.to_datetime(wx.index)
    wx = wx.rename(columns={"temperature_2m_previous_day2": "air", "wind_speed_10m_previous_day2": "wind"})
    return hour, wx, "2024-04-01", "2024-07-01", "2025-01-01", [70, 80]


def load_towie():
    hour = pd.read_csv(DATA_ROOT / "hill_of_towie" / "towie_hourly_2024_2025.csv.gz", parse_dates=["time"])
    hour = hour.rename(columns={"StationId": "asset"})
    wx = pd.read_csv(DATA_ROOT / "uk_forecast_archive" / "towie_icon_eu_2021_2025.csv.gz", parse_dates=["time"])
    wx = wx.set_index("time").rename(columns={"temperature_2m_previous_day2": "air", "wind_speed_10m_previous_day2": "wind"})[["air", "wind"]]
    return hour, wx, "2024-07-01", "2025-01-01", "2026-01-01", [60, 70]


def prepare_asset_frame(frame: pd.DataFrame, wx: pd.DataFrame, asset_idx: int,
                        load_cutoff: str, thermal_cutoff: str, test_end: str, window_max: bool,
                        *, noon_training=False, physical_fit_end=None):
    hour = frame.set_index("time").sort_index().asfreq("h")
    wx_a = wx.reindex(hour.index)
    leads = np.arange(1, 25)
    times = hour.index
    end = times + pd.Timedelta(hours=24)
    lc, tc, te = pd.Timestamp(load_cutoff), pd.Timestamp(thermal_cutoff), pd.Timestamp(test_end)

    current = model.shifted(hour.I, leads)
    air = model.shifted(wx_a.air, leads)
    wind = model.shifted(wx_a.wind, leads)

    feat_base = np.column_stack([
        model.shifted(hour.I, [0, -1, -6, -24]),
        hour.wind, hour.A,
        hour.I.rolling(6).mean(), hour.wind.rolling(6).mean(),
    ])
    x_hist = np.column_stack([np.repeat(feat_base, 24, axis=0), np.tile(leads, len(times))])
    x_wx = np.column_stack([x_hist, air.ravel(), wind.ravel()])
    matched = model.finite(x_wx, current.ravel()) & np.repeat(end < lc, 24)
    if noon_training:
        matched &= np.repeat(times.hour == 12, 24)

    paths = {}
    for name, des in [("history", x_hist), ("weather", x_wx)]:
        fit = HistGradientBoostingRegressor(
            max_iter=80, max_leaf_nodes=12, learning_rate=0.07,
            l2_regularization=2.0, random_state=2026, early_stopping=False
        ).fit(des[matched], current.ravel()[matched])
        if noon_training:
            issue = (times.hour == 12) & (times >= lc) & (end < te)
            paths[name] = np.full((len(times), 24), np.nan)
            if issue.any():
                paths[name][issue] = fit.predict(des[np.repeat(issue, 24)]).reshape(-1, 24)
        else:
            paths[name] = fit.predict(des).reshape(-1, 24)

    # Physical RC fit strictly prior to thermal_cutoff (use >= load_cutoff when pre-lc is huge/noisy or standard)
    coeff = model.physical_fit(hour, "T", pd.Timestamp(physical_fit_end) if physical_fit_end else tc)
    t = hour["T"].to_numpy()
    past_peak = hour["T"].rolling(24).max().to_numpy()
    if window_max:
        y = model.shifted(hour["T"], leads).max(axis=1)
    else:
        y = hour["T"].shift(-24).to_numpy()

    lin_base = np.column_stack([feat_base, model.shifted(hour["T"], [0, -1, -6, -24]), air, wind])
    if window_max:
        lin_base = np.column_stack([lin_base, past_peak])

    valid = model.finite(lin_base, y)
    mask_eval = valid & (times >= lc) & (end < te) & (times.hour == 12)
    idx_eval = np.where(mask_eval)[0]
    if len(idx_eval) == 0:
        return pd.DataFrame()

    # Compute RC endpoint or 24-step window max on eval origins
    rc_pred = {}
    for name in ("history", "weather"):
        p_arr = paths[name]
        if window_max:
            state = t[idx_eval].copy()
            pk = np.full_like(state, -np.inf)
            for h in range(24):
                state = model.propagate(coeff, state, air[idx_eval, h:h+1], p_arr[idx_eval, h:h+1])
                pk = np.maximum(pk, state)
            rc_pred[name] = pk
        else:
            rc_pred[name] = model.propagate(coeff, t[idx_eval], air[idx_eval], p_arr[idx_eval])

    # Baseline per-asset Ridge (fixed train lc..tc)
    tr_fixed = valid & (times >= lc) & (end < tc)
    if noon_training:
        tr_fixed &= times.hour == 12
    te_mask = mask_eval & (times >= tc)
    ridge_no_srv = np.full(len(times), np.nan)
    ridge_wx = np.full(len(times), np.nan)
    if tr_fixed.sum() > 100 and te_mask.any():
        r0 = model.ridge(lin_base[tr_fixed], (y - t)[tr_fixed], 20.0)
        ridge_no_srv[idx_eval] = t[idx_eval] + r0(lin_base[idx_eval])
        des_w = np.column_stack([lin_base, paths["weather"]])
        rw = model.ridge(des_w[tr_fixed], (y - t)[tr_fixed], 20.0)
        ridge_wx[idx_eval] = t[idx_eval] + rw(des_w[idx_eval])

    # Build clean compact features for HGB tail/regime learners
    t_lags = model.shifted(hour["T"], [0, -1, -3, -6, -12, -24])[idx_eval]
    i_lags = model.shifted(hour.I, [0, -1, -3, -6, -24])[idx_eval]
    w_lags = model.shifted(hour.wind, [0, -1, -6])[idx_eval]
    a_eval = air[idx_eval]
    w_eval = wind[idx_eval]
    ih = paths["history"][idx_eval]
    iw = paths["weather"][idx_eval]

    orig_times = times[idx_eval]
    out = pd.DataFrame({
        "origin": orig_times,
        "end_time": orig_times + pd.Timedelta(hours=24),
        "asset": frame["asset"].iloc[0],
        "asset_idx": asset_idx,
        "actual": y[idx_eval],
        "T0": t[idx_eval],
        "dT_1h": t[idx_eval] - t_lags[:, 1],
        "dT_6h": t[idx_eval] - t_lags[:, 3],
        "T_past_peak24": past_peak[idx_eval],
        "I0": i_lags[:, 0],
        "I0_sq": i_lags[:, 0] ** 2,
        "I_roll6": hour.I.rolling(6).mean().to_numpy()[idx_eval],
        "A0": hour.A.to_numpy()[idx_eval],
        "W0": w_lags[:, 0],
        "air_mean": a_eval.mean(axis=1),
        "air_max": a_eval.max(axis=1),
        "air_min": a_eval.min(axis=1),
        "air_end": a_eval[:, -1],
        "wind_mean": w_eval.mean(axis=1),
        "wind_max": w_eval.max(axis=1),
        "wind_min": w_eval.min(axis=1),
        "wind_end": w_eval[:, -1],
        "wind_gt15_cnt": (w_eval >= 15.0).sum(axis=1),
        "wind_gt20_cnt": (w_eval >= 20.0).sum(axis=1),
        "doy_sin": np.sin(2 * np.pi * orig_times.dayofyear.to_numpy() / 365.25),
        "doy_cos": np.cos(2 * np.pi * orig_times.dayofyear.to_numpy() / 365.25),
        "ih_mean": ih.mean(axis=1),
        "ih_max": ih.max(axis=1),
        "ih_end": ih[:, -1],
        "ih_sq_mean": (ih ** 2).mean(axis=1),
        "iw_mean": iw.mean(axis=1),
        "iw_max": iw.max(axis=1),
        "iw_end": iw[:, -1],
        "iw_sq_mean": (iw ** 2).mean(axis=1),
        "rc_history": rc_pred["history"],
        "rc_weather": rc_pred["weather"],
        "ridge_no_service": ridge_no_srv[idx_eval],
        "ridge_weather": ridge_wx[idx_eval],
    })
    return out


def select_causal_prob_threshold(y_bin: np.ndarray, probs: np.ndarray) -> float:
    grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
    best_t, best_f1 = 0.50, -1.0
    for th in grid:
        pred = probs >= th
        tp = int((pred & y_bin).sum())
        fp = int((pred & ~y_bin).sum())
        fn = int((~pred & y_bin).sum())
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_t = th
    return best_t


def evaluate_farm(farm_name: str, loader_fn, window_max: bool):
    hour, wx, lc, tc, te, thresholds = loader_fn()
    assets = sorted(hour["asset"].unique())
    frames = []
    for idx_a, a in enumerate(assets):
        df_a = prepare_asset_frame(hour[hour["asset"] == a], wx, idx_a, lc, tc, te, window_max)
        if not df_a.empty:
            frames.append(df_a)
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
        "rc_q85_weather", "direct_q85_no_service",
    ]}
    for th in thresholds:
        preds[f"clf_rc_weather_{th}"] = np.full(len(df), 0, dtype=int)
        preds[f"clf_direct_no_service_{th}"] = np.full(len(df), 0, dtype=int)

    for m in test_months:
        tr = (df["end_time"] < m.start_time) & np.isfinite(df["actual"])
        te_m = (df["month"] == m) & np.isfinite(df["actual"])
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
                categorical_features=[0], random_state=2026
            ).fit(df.loc[tr, cols], df.loc[tr, "actual"] - df.loc[tr, base_col])
            preds[key][te_m] = df.loc[te_m, base_col] + fit.predict(df.loc[te_m, cols])

        # 2. Quantile q85 upper-tail estimators (for high-temp exceedance recall without linear collapse)
        for key, cols, base_col in [
            ("rc_q85_weather", iw_feats, "rc_weather"),
            ("direct_q85_no_service", common_feats, "T0"),
        ]:
            fit_q = HistGradientBoostingRegressor(
                loss="quantile", quantile=0.85, max_iter=120, max_leaf_nodes=20,
                learning_rate=0.06, min_samples_leaf=20, l2_regularization=1.0,
                categorical_features=[0], random_state=2026
            ).fit(df.loc[tr, cols], df.loc[tr, "actual"] - df.loc[tr, base_col])
            preds[key][te_m] = df.loc[te_m, base_col] + fit_q.predict(df.loc[te_m, cols])

        # 3. Causal calibrated exceedance classifier (threshold tuned ONLY on trailing 35% of training window)
        for th in thresholds:
            y_bin_tr = (df.loc[tr, "actual"].to_numpy() >= th)
            if y_bin_tr.sum() < 10:
                continue
            for key, cols in [
                (f"clf_rc_weather_{th}", iw_feats),
                (f"clf_direct_no_service_{th}", common_feats),
            ]:
                # Split tr chronologically into inner train & inner val for threshold p* selection
                tr_idx = np.where(tr)[0]
                cut = int(len(tr_idx) * 0.65)
                in_tr = tr_idx[:cut]
                in_val = tr_idx[cut:]
                p_star = 0.35
                if df.loc[in_tr, "actual"].ge(th).sum() >= 5 and df.loc[in_val, "actual"].ge(th).sum() >= 3:
                    # Drop non-matured overlap between in_tr and in_val
                    in_tr = [i for i in in_tr if df.loc[i, "end_time"] < df.loc[in_val[0], "origin"]]
                    if len(in_tr) >= 100 and df.loc[in_tr, "actual"].ge(th).sum() >= 5:
                        c_in = HistGradientBoostingClassifier(
                            max_iter=100, max_leaf_nodes=15, learning_rate=0.06,
                            min_samples_leaf=20, categorical_features=[0], random_state=2026
                        ).fit(df.loc[in_tr, cols], df.loc[in_tr, "actual"] >= th)
                        p_val = c_in.predict_proba(df.loc[in_val, cols])[:, 1]
                        p_star = select_causal_prob_threshold(df.loc[in_val, "actual"].to_numpy() >= th, p_val)
                c_full = HistGradientBoostingClassifier(
                    max_iter=100, max_leaf_nodes=15, learning_rate=0.06,
                    min_samples_leaf=20, categorical_features=[0], random_state=2026
                ).fit(df.loc[tr, cols], y_bin_tr)
                p_test = c_full.predict_proba(df.loc[te_m, cols])[:, 1]
                preds[key][te_m] = (p_test >= p_star).astype(int)

    for k, v in preds.items():
        df[k] = v

    sub = df[df["origin"] >= tc_ts].dropna(subset=["rc_weather", "rc_hgb_weather", "direct_hgb_no_service"]).copy()
    sub["farm"] = farm_name
    sub["mode"] = "window_max" if window_max else "endpoint"

    # Summaries: MAE all, MAE hot regime, and interaction metrics
    hot_thr = 70 if farm_name == "kelmarsh" else 60
    mae_rows = []
    model_cols = ["rc_history", "rc_weather", "ridge_no_service", "ridge_weather",
                  "rc_hgb_history", "rc_hgb_weather", "direct_hgb_no_service", "direct_hgb_weather"]
    for reg_lbl, mask in [("all", np.ones(len(sub), dtype=bool)),
                          (f"actual>={hot_thr}", sub["actual"].to_numpy() >= hot_thr),
                          (f"actual<{hot_thr}", sub["actual"].to_numpy() < hot_thr)]:
        part = sub[mask]
        if part.empty:
            continue
        for mcol in model_cols:
            mae_rows.append(dict(
                farm=farm_name, mode=sub["mode"].iloc[0], regime=reg_lbl, model=mcol,
                n=len(part), mae=float((part[mcol] - part["actual"]).abs().mean()),
            ))

    # Alert metrics
    alert_rows = []
    alert_models = [
        ("rc_weather", lambda g, th: g["rc_weather"] >= th),
        ("ridge_no_service", lambda g, th: g["ridge_no_service"] >= th),
        ("rc_hgb_weather", lambda g, th: g["rc_hgb_weather"] >= th),
        ("direct_hgb_no_service", lambda g, th: g["direct_hgb_no_service"] >= th),
        ("rc_q85_weather", lambda g, th: g["rc_q85_weather"] >= th),
        ("direct_q85_no_service", lambda g, th: g["direct_q85_no_service"] >= th),
        ("clf_rc_weather", lambda g, th: g[f"clf_rc_weather_{th}"] == 1),
        ("clf_direct_no_service", lambda g, th: g[f"clf_direct_no_service_{th}"] == 1),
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
                farm=farm_name, mode=sub["mode"].iloc[0], threshold=th, model=mname,
                n=len(sub), positives=int(act.sum()), tp=tp, fp=fp, fn=fn_cnt,
                precision=prec, recall=rec, f1=f1,
            ))

    return sub, pd.DataFrame(mae_rows), pd.DataFrame(alert_rows)


def run():
    all_daily, all_mae, all_alerts = [], [], []
    for farm, fn in [("kelmarsh", load_kelmarsh), ("towie", load_towie)]:
        for wmax in (False, True):
            d, m, a = evaluate_farm(farm, fn, wmax)
            all_daily.append(d)
            all_mae.append(m)
            all_alerts.append(a)
            print(f"\n=== {farm.upper()} ({'window_max' if wmax else 'endpoint'}) MAE ===")
            print(m.pivot(index="model", columns="regime", values="mae").round(3).to_string())
            print(f"=== {farm.upper()} ({'window_max' if wmax else 'endpoint'}) ALERTS ===")
            print(a[a["threshold"] == a["threshold"].max()][["model", "positives", "tp", "fp", "fn", "precision", "recall", "f1"]].to_string(index=False))

    pd.concat(all_daily, ignore_index=True).to_csv(RESULTS / "uk_tail_upgrade_daily.csv.gz", index=False)
    pd.concat(all_mae, ignore_index=True).to_csv(RESULTS / "uk_tail_upgrade_mae_summary.csv", index=False)
    pd.concat(all_alerts, ignore_index=True).to_csv(RESULTS / "uk_tail_upgrade_alerts.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
