"""Evaluate real 2024 operational NWP ambient forecasts vs statistical ambient forecasts on Barug2025.

Strictly reads Barug2025_sensordata.csv and norway_2024_nwp_previous_runs.csv.gz, and writes outputs
exclusively under analysis/barug_forecast_value/external_validation/. Does NOT touch run_study.py
or analysis/barug_forecast_value/results/*.

Causality note:
  Uses Open-Meteo `temperature_2m_previous_day1`, which stores the forecast issued 24h before
  each valid timestamp tau. Therefore, for any origin t and lead j in 1..24, the forecast at
  t+j was issued at (t+j)-24h <= t, preserving strict Point-in-Time causality. Day-0 `temperature_2m`
  is excluded because hourly-cycling NWP models incorporate assimilation inside [t, t+24].
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear
from threadpoolctl import threadpool_limits


CHANNELS = {
    "A": "Ambient [degC]",
    "I": "Current [A]",
    "oil": "Top oil [degC]",
    "HV": "Hot-spot HV [degC]",
    "LV": "Hot-spot LV [degC]",
}
TARGETS = ("HV", "LV", "oil")
HORIZONS = (6, 24)
SEED = 17223516
BOOTSTRAPS = 2500


def shifted(series: pd.Series, offsets) -> np.ndarray:
    return np.column_stack([series.shift(-int(offset)).to_numpy() for offset in offsets])


def finite(*matrices) -> np.ndarray:
    return np.logical_and.reduce([np.isfinite(x).reshape(len(x), -1).all(axis=1) for x in matrices])


def endpoints(path: np.ndarray) -> np.ndarray:
    return np.column_stack([path[:, -1], path.mean(axis=1)])


def ridge(x: np.ndarray, y: np.ndarray, penalty: float):
    center = x.mean(axis=0)
    scale = x.std(axis=0) + 1e-9
    z = (x - center) / scale
    intercept = y.mean(axis=0)
    coef = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - intercept))
    return lambda rows: ((rows - center) / scale) @ coef + intercept


def partitions(index: pd.DatetimeIndex):
    months = index.to_period("M")
    for month in months.unique()[1:]:
        yield str(month), np.asarray(months == month), month.start_time


def block_interval(frame: pd.DataFrame, col: str, days: int = 3):
    rng = np.random.default_rng(SEED + days)
    keys = [frame["month"], (frame["origin"].dt.day - 1) // days]
    blocks = frame.groupby(keys)[col].agg(["sum", "count"])
    months = []
    for _, month in blocks.groupby(level=0):
        draws = rng.integers(len(month), size=(BOOTSTRAPS, len(month)))
        sums = month["sum"].to_numpy()[draws].sum(axis=1)
        counts = month["count"].to_numpy()[draws].sum(axis=1)
        months.append(sums / counts)
    return np.quantile(np.mean(months, axis=0), [0.025, 0.975])


def physical_fit(data: pd.DataFrame, target: str, start: pd.Timestamp):
    t = data[target].to_numpy()
    forcing = np.column_stack([np.ones(len(t)), data.A, np.square(data.I) / 1000.0])
    y = data[target].shift(-1).to_numpy()
    x = np.column_stack([t, np.roll(forcing, -1, axis=0)])
    valid = finite(x, y) & (data.index + pd.Timedelta(hours=1) < start)
    valid[-1] = False
    fit = lsq_linear(x[valid], y[valid], bounds=([0, -np.inf, 0, 0], [0.995, np.inf, np.inf, np.inf]))
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def physical_fit_2state(data: pd.DataFrame, target: str, start: pd.Timestamp):
    oil = data.oil.to_numpy()
    hs = data[target].to_numpy()
    forcing = np.column_stack([np.ones(len(oil)), data.A, np.square(data.I) / 1000.0])
    f_next = np.roll(forcing, -1, axis=0)
    past = data.index + pd.Timedelta(hours=1) < start

    x_o = np.column_stack([oil, f_next])
    y_o = data.oil.shift(-1).to_numpy()
    vo = finite(x_o, y_o) & past
    vo[-1] = False
    fit_o = lsq_linear(x_o[vo], y_o[vo], bounds=([0, -np.inf, 0, 0], [0.995, np.inf, np.inf, np.inf]))
    if not fit_o.success:
        raise RuntimeError(fit_o.message)

    grad = hs - oil
    x_g = np.column_stack([grad, f_next])
    y_g = (data[target] - data.oil).shift(-1).to_numpy()
    vg = finite(x_g, y_g) & past
    vg[-1] = False
    fit_g = lsq_linear(x_g[vg], y_g[vg], bounds=([0, -np.inf, -np.inf, 0], [0.995, np.inf, np.inf, np.inf]))
    if not fit_g.success:
        raise RuntimeError(fit_g.message)
    return fit_o.x, fit_g.x


def propagate(params, initial: np.ndarray, amb: np.ndarray, current: np.ndarray) -> np.ndarray:
    rho, offset, air, heat = params
    state = initial.copy()
    for j in range(amb.shape[1]):
        state = rho * state + offset + air * amb[:, j] + heat * (current[:, j] ** 2) / 1000.0
    return state


def propagate_2state(po, pg, oil0: np.ndarray, hs0: np.ndarray, amb: np.ndarray, current: np.ndarray) -> np.ndarray:
    o = propagate(po, oil0, amb, current)
    rho_g, cg, ag, hg = pg
    g = (hs0 - oil0).copy()
    for j in range(amb.shape[1]):
        g = rho_g * g + cg + ag * amb[:, j] + hg * (current[:, j] ** 2) / 1000.0
    return o + g


def build_stat_drivers(data: pd.DataFrame, h: int):
    index = data.index
    lead = np.arange(1, h + 1)
    clock = np.column_stack([
        np.sin(2 * np.pi * index.hour / 24),
        np.cos(2 * np.pi * index.hour / 24),
        np.sin(2 * np.pi * index.dayofweek / 7),
        np.cos(2 * np.pi * index.dayofweek / 7),
    ])
    recent = [0, -1, -2, -3, -6, -12, -23, -24, -47, -48, -71, -167, -168]
    basis = np.column_stack([clock, shifted(data.A, recent), shifted(data.I, recent)])

    truth, forecasts = {}, {}
    for ch in ("A", "I"):
        s = data[ch]
        truth[ch] = shifted(s, lead)
        methods = {
            "persist": np.repeat(s.to_numpy()[:, None], h, axis=1),
            "day": shifted(s, lead - 24),
            "learned": np.full((len(index), h), np.nan),
        }
        valid_train = finite(basis, truth[ch])
        s_np = s.to_numpy()
        for _, test, start in partitions(index):
            train = valid_train & (index + pd.Timedelta(hours=h) < start)
            issue = test & finite(basis)
            if train.sum() >= 168 and issue.sum() > 0:
                model = ridge(basis[train], truth[ch][train] - s_np[train, None], 30)
                fc = s_np[issue, None] + model(basis[issue])
                methods["learned"][issue] = np.maximum(0, fc) if ch == "I" else fc
        forecasts[ch] = methods
    return truth, forecasts


def build_nwp_series(data_index: pd.DatetimeIndex, a_obs: pd.Series, nwp_sub: pd.DataFrame):
    """Align raw day-ahead (previous_day1) NWP and strictly causal monthly MOS-calibrated NWP."""
    g = nwp_sub.set_index("Timestamp")
    raw_d1 = pd.to_numeric(g["temperature_2m_previous_day1"], errors="coerce").reindex(data_index)

    # Strictly causal linear MOS calibration (fitted on past verified pairs t < start of each month; intercept unpenalized)
    mos_d1 = pd.Series(np.nan, index=data_index)
    bc_d1 = pd.Series(np.nan, index=data_index)
    obs_np = a_obs.to_numpy()
    raw_np = raw_d1.to_numpy()
    reg_mat = np.diag([0.0, 1.0])

    for _, test, start in partitions(data_index):
        past = (data_index < start) & np.isfinite(obs_np) & np.isfinite(raw_np)
        if past.sum() >= 168:
            bias = float(np.mean(obs_np[past] - raw_np[past]))
            bc_d1.loc[test] = raw_np[test] + bias
            X_tr = np.column_stack([np.ones(past.sum()), raw_np[past]])
            beta = np.linalg.solve(X_tr.T @ X_tr + reg_mat, X_tr.T @ obs_np[past])
            mos_d1.loc[test] = beta[0] + beta[1] * raw_np[test]
    return raw_d1, bc_d1, mos_d1


def evaluate_nwp_site(
    data: pd.DataFrame,
    nwp_df: pd.DataFrame,
    site: str,
    model: str,
    stat_cache: dict,
):
    sub = nwp_df[(nwp_df["site"] == site) & (nwp_df["model"] == model)]
    raw_d1, bc_d1, mos_d1 = build_nwp_series(data.index, data["A"], sub)

    index = data.index
    contrast_rows = []
    driver_rows = []

    pairs = [
        ("oracle_current_sq", "B2_sq", "D_sq"),
        ("oracle_ambient_over_statA", "statA_sq", "B2_sq"),
        ("nwp_raw_ambient_over_statA", "statA_sq", "nwpRawA_sq"),
        ("nwp_mos_ambient_over_statA", "statA_sq", "nwpMosA_sq"),
        ("stat_op_current_sq", "statA_sq", "statAI_sq"),
        ("nwp_raw_plus_op_current_sq", "nwpRawA_sq", "nwpRawAI_sq"),
        ("nwp_mos_plus_op_current_sq", "nwpMosA_sq", "nwpMosAI_sq"),
        ("nwp_mos_plus_oracle_current_sq", "nwpMosA_sq", "nwpMosA_oracleI_sq"),
        ("rc2_oracle_current_vs_persist", "RC2_oracleA_persistI", "RC2_oracle"),
        ("rc2_stat_op_current_vs_persist", "RC2_statA_persistI", "RC2_statAI"),
        ("rc2_nwp_mos_op_current_vs_persist", "RC2_nwpMosA_persistI", "RC2_nwpMosAI"),
        ("rc2_nwp_mos_oracle_current_vs_persist", "RC2_nwpMosA_persistI", "RC2_nwpMosA_oracleI"),
    ]

    for h in HORIZONS:
        lead = np.arange(1, h + 1)
        truth, forecasts = stat_cache[h]

        nwp_raw_path = shifted(raw_d1, lead)
        nwp_mos_path = shifted(mos_d1, lead)
        nwp_bc_path = shifted(bc_d1, lead)

        fa = endpoints(truth["A"])
        fi = endpoints(truth["I"])
        fi_sq = endpoints(truth["I"] ** 2 / 1000.0)
        pa = endpoints(forecasts["A"]["learned"])
        pi = endpoints(forecasts["I"]["learned"])
        pi_sq = endpoints(forecasts["I"]["learned"] ** 2 / 1000.0)
        na_raw = endpoints(nwp_raw_path)
        na_mos = endpoints(nwp_mos_path)

        # Evaluate driver accuracy on common Apr-Dec origins
        drv_valid = finite(truth["A"], forecasts["A"]["learned"], forecasts["A"]["day"], nwp_raw_path, nwp_mos_path, nwp_bc_path)
        for month, test, _ in partitions(index):
            if month < "2024-04":
                continue
            m = drv_valid & test
            for mname, path in [
                ("stat_day_A", forecasts["A"]["day"]),
                ("stat_learned_A", forecasts["A"]["learned"]),
                (f"nwp_{model}_raw_d1", nwp_raw_path),
                (f"nwp_{model}_bc_d1", nwp_bc_path),
                (f"nwp_{model}_mos_d1", nwp_mos_path),
            ]:
                err = (path - truth["A"])[m]
                driver_rows.append({
                    "site": site, "model": model, "h": h, "month": month, "method": mname,
                    "n_origins": int(m.sum()),
                    "endpoint_mae": float(np.mean(np.abs(err[:, -1]))),
                    "path_mae": float(np.mean(np.abs(err))),
                    "path_rmse": float(np.sqrt(np.mean(err ** 2))),
                    "path_bias": float(np.mean(err)),
                })

        for target in TARGETS:
            t0 = data[target].to_numpy()
            oil0 = data["oil"].to_numpy()
            future_t = data[target].shift(-h).to_numpy()
            y = future_t - t0

            base = np.column_stack([shifted(data[ch], range(-23, 1)) for ch in (target, "A", "I")])
            base_sq = np.column_stack([base, shifted(data.I ** 2 / 1000.0, range(-23, 1))])

            # Model-family training validity avoids missing early-2024 NWP MOS rows contaminating non-NWP baselines,
            # while the Apr-Dec evaluation mask (valid_te) keeps all comparators strictly paired on identical test origins.
            valid_non_nwp = (
                finite(base_sq, y, fa, fi, fi_sq, pa, pi, pi_sq, oil0)
                & (np.arange(len(index)) >= 696)
            )
            valid_raw = valid_non_nwp & finite(na_raw)
            valid_mos = valid_non_nwp & finite(na_mos)
            valid_te = valid_raw & valid_mos

            cond_specs = [
                ("B2_sq", np.column_stack([base_sq, fa]), valid_non_nwp, 1),
                ("D_sq", np.column_stack([base_sq, fa, fi, fi_sq]), valid_non_nwp, 1),
                ("statA_sq", np.column_stack([base_sq, pa]), valid_non_nwp, 30),
                ("statAI_sq", np.column_stack([base_sq, pa, pi, pi_sq]), valid_non_nwp, 30),
                ("nwpRawA_sq", np.column_stack([base_sq, na_raw]), valid_raw, 30),
                ("nwpRawAI_sq", np.column_stack([base_sq, na_raw, pi, pi_sq]), valid_raw, 30),
                ("nwpMosA_sq", np.column_stack([base_sq, na_mos]), valid_mos, 30),
                ("nwpMosAI_sq", np.column_stack([base_sq, na_mos, pi, pi_sq]), valid_mos, 30),
                ("nwpMosA_oracleI_sq", np.column_stack([base_sq, na_mos, fi, fi_sq]), valid_mos, 30),
            ]

            preds = []
            for month, test, start in partitions(index):
                if month < "2024-04":
                    continue
                past = index + pd.Timedelta(hours=h) < start
                te = valid_te & test
                if te.sum() == 0:
                    continue

                rec = pd.DataFrame({
                    "origin": index[te], "month": month, "actual": future_t[te],
                })
                for cname, X, tr_base, pen in cond_specs:
                    tr = tr_base & past
                    if tr.sum() < 168:
                        raise RuntimeError(f"Insufficient training rows for {site}/{model}/{target}/h={h}/{month}/{cname}: {tr.sum()}")
                    rec[cname] = t0[te] + ridge(X[tr], y[tr], pen)(X[te])

                # Physical RC1 (for oil) or RC2 (for HV/LV)
                if target in ("HV", "LV"):
                    po, pg = physical_fit_2state(data, target, start)
                    for rname, ap, ip in [
                        ("RC2_oracleA_persistI", truth["A"], forecasts["I"]["persist"]),
                        ("RC2_oracle", truth["A"], truth["I"]),
                        ("RC2_statA_persistI", forecasts["A"]["learned"], forecasts["I"]["persist"]),
                        ("RC2_statAI", forecasts["A"]["learned"], forecasts["I"]["learned"]),
                        ("RC2_nwpMosA_persistI", nwp_mos_path, forecasts["I"]["persist"]),
                        ("RC2_nwpMosAI", nwp_mos_path, forecasts["I"]["learned"]),
                        ("RC2_nwpMosA_oracleI", nwp_mos_path, truth["I"]),
                    ]:
                        rec[rname] = propagate_2state(po, pg, oil0[te], t0[te], ap[te], ip[te])
                else:
                    rc = physical_fit(data, target, start)
                    for rname, ap, ip in [
                        ("RC2_oracleA_persistI", truth["A"], forecasts["I"]["persist"]),
                        ("RC2_oracle", truth["A"], truth["I"]),
                        ("RC2_statA_persistI", forecasts["A"]["learned"], forecasts["I"]["persist"]),
                        ("RC2_statAI", forecasts["A"]["learned"], forecasts["I"]["learned"]),
                        ("RC2_nwpMosA_persistI", nwp_mos_path, forecasts["I"]["persist"]),
                        ("RC2_nwpMosAI", nwp_mos_path, forecasts["I"]["learned"]),
                        ("RC2_nwpMosA_oracleI", nwp_mos_path, truth["I"]),
                    ]:
                        rec[rname] = propagate(rc, t0[te], ap[te], ip[te])
                preds.append(rec)

            dfp = pd.concat(preds, ignore_index=True)
            for cname, ref, imp in pairs:
                g = dfp[["origin", "month", "actual", ref, imp]].dropna().copy()
                g["ref_mae"] = np.abs(g[ref] - g["actual"])
                g["new_mae"] = np.abs(g[imp] - g["actual"])
                g["gain"] = g["ref_mae"] - g["new_mae"]
                agg = g.groupby("month")[["ref_mae", "new_mae", "gain"]].mean()
                lo, hi = block_interval(g, "gain", 3)
                contrast_rows.append({
                    "site": site,
                    "model": model,
                    "target": target,
                    "h": h,
                    "contrast": cname,
                    "folds": int(len(agg)),
                    "n": int(len(g)),
                    "ref_mae": float(agg["ref_mae"].mean()),
                    "new_mae": float(agg["new_mae"].mean()),
                    "gain": float(agg["gain"].mean()),
                    "pooled_gain": float(g["gain"].mean()),
                    "wins": int((agg["gain"] > 0).sum()),
                    "leave_one_min": float(((agg["gain"].sum() - agg["gain"]) / (len(agg) - 1)).min()),
                    "lo_3d": float(lo),
                    "hi_3d": float(hi),
                })

    return pd.DataFrame(driver_rows), pd.DataFrame(contrast_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor", type=Path, default=Path("Barug2025_sensordata.csv"))
    parser.add_argument(
        "--nwp-file",
        type=Path,
        default=Path("analysis/barug_forecast_value/external_validation/data/norway_2024_nwp_previous_runs.csv.gz"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("analysis/barug_forecast_value/external_validation"),
    )
    args = parser.parse_args()

    raw = pd.read_csv(args.sensor.resolve(), parse_dates=["Timestamp"]).set_index("Timestamp").asfreq("h")
    data = raw[list(CHANNELS.values())].copy()
    data.columns = list(CHANNELS)

    nwp_df = pd.read_csv(args.nwp_file.resolve(), parse_dates=["Timestamp"])
    stat_cache = {h: build_stat_drivers(data, h) for h in HORIZONS}

    # Evaluate all 8 SE/Southern Norway sites x all 3 operational NWP models (24 configurations)
    sites = ["Oslo", "Halden", "Fredrikstad", "Askim", "Drammen", "Skien", "Arendal", "Kristiansand"]
    models = ["metno_seamless", "ecmwf_ifs025", "icon_seamless"]
    configs = [(site, model) for site in sites for model in models]

    drv_all, cnt_all = [], []
    for site, model in configs:
        d_df, c_df = evaluate_nwp_site(data, nwp_df, site, model, stat_cache)
        drv_all.append(d_df)
        cnt_all.append(c_df)

    out_dir = args.out_dir.resolve()
    drv_cat = pd.concat(drv_all, ignore_index=True)
    cnt_cat = pd.concat(cnt_all, ignore_index=True)
    drv_cat.to_csv(out_dir / "nwp_driver_monthly.csv", index=False)
    cnt_cat.to_csv(out_dir / "nwp_barug_downstream_contrasts.csv", index=False)

    print(f"Evaluated {len(configs)} site-model pairs -> {len(cnt_cat)} contrast rows.")
    sub = cnt_cat.query("site == 'Oslo' and target == 'HV' and h == 24 and contrast in ['oracle_current_sq', 'nwp_mos_ambient_over_statA', 'nwp_mos_plus_op_current_sq', 'nwp_mos_plus_oracle_current_sq', 'rc2_nwp_mos_op_current_vs_persist']")
    print(sub[["model", "contrast", "n", "ref_mae", "new_mae", "gain", "lo_3d", "hi_3d", "wins"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
