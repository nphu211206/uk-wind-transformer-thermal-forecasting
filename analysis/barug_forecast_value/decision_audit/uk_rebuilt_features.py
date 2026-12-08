"""Construct common 12 UTC histories and chronological current-forecast paths."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from uk_matched_current_check import COMMON
from uk_multiyear_eval import build_gfs_hourly_for_site, model
from uk_multiyear_extract import HOURLY_DIR
from uk_scada_harmonized import ASSETS, CHANNELS, END_YEAR, FIRST_YEAR, write_csv


START_FEATURES = pd.Timestamp("2022-01-01")
START_TEST = pd.Timestamp("2022-07-01")
LEADS = np.arange(1, 25)
ORDERED = COMMON + ["wind_roll6", "I_lag1", "I_lag6", "I_lag24"] + [
    f"{field}_h{lead}" for lead in LEADS for field in ("air", "wind")]
CURRENT_STAT = ("mean", "max", "end", "sq_mean")
GFS_FILES = ("ncar_gfs_uk_2021_2025.csv", "s3_gfs_extra.csv")


def heat_columns(service: str) -> list[str]:
    return [f"q_{service}_h{lead:02d}" for lead in LEADS]


def load_weather(cache: Path) -> pd.DataFrame:
    weather = pd.concat([pd.read_csv(cache / name) for name in GFS_FILES], ignore_index=True)
    issue_dates = weather.issue_date.astype(str).str.replace("-", "", regex=False)
    weather["issue_date"] = pd.to_datetime(issue_dates, format="%Y%m%d").dt.strftime("%Y-%m-%d")
    keys = ["issue_date", "lead_h", "site"]
    variables = ["air_2m_C", "wind_10m_ms", "wind_80m_ms"]
    duplicates = weather.loc[weather.duplicated(keys, keep=False)].groupby(keys)[variables]
    if duplicates.max().sub(duplicates.min()).gt(0.000101).any().any():
        raise ValueError("GFS duplicate cycle/lead/site keys disagree")
    weather = weather.drop_duplicates(keys, keep="first")
    days = pd.date_range(f"{FIRST_YEAR}-01-01", f"{max(END_YEAR.values())}-12-31", freq="D")
    coverage = pd.MultiIndex.from_frame(weather[keys])
    expected = pd.MultiIndex.from_product([days.strftime("%Y-%m-%d"), np.arange(12, 37, 3), END_YEAR], names=keys)
    if len(coverage.symmetric_difference(expected)) or not np.isfinite(weather[variables].to_numpy()).all():
        raise ValueError("The archived GFS input must cover the expected 00 UTC date/lead/site grid")
    return weather


def at_offsets(values, positions: np.ndarray, offsets) -> np.ndarray:
    indices = positions[:, None] + np.asarray(offsets)
    valid = (indices >= 0) & (indices < len(values))
    values = np.asarray(values, dtype=float)
    return np.where(valid, values[indices.clip(0, len(values) - 1)], np.nan)


def daily_histories(hour: pd.DataFrame, weather: pd.DataFrame, asset: str, stop: pd.Timestamp):
    time = hour.index
    ends = time + pd.Timedelta(hours=24)
    positions = np.flatnonzero((time.hour == 12) & (ends < stop))
    origin = time[positions]
    wx = weather.reindex(time)
    air = at_offsets(wx.air, positions, LEADS)
    wind = at_offsets(wx.wind, positions, LEADS)
    future_t = at_offsets(hour["T"], positions, LEADS)
    future_i = at_offsets(hour.I, positions, LEADS)
    lag_t = at_offsets(hour["T"], positions, [0, -1, -6, -24])
    lag_i = at_offsets(hour.I, positions, [0, -1, -6, -24])
    local = hour.iloc[positions]
    current_history = np.column_stack([lag_i, local.wind, local.A, hour.I.rolling(6).mean().iloc[positions],
                                       hour.wind.rolling(6).mean().iloc[positions]])
    peak_past = hour["T"].rolling(24).max().to_numpy()[positions]
    features = pd.DataFrame(dict(
        origin=origin, end_time=ends[positions], nwp_init_utc=origin.normalize(), asset=asset,
        T0=lag_t[:, 0], dT_1h=lag_t[:, 0] - lag_t[:, 1], dT_6h=lag_t[:, 0] - lag_t[:, 2],
        T_past_peak24=peak_past, I0=lag_i[:, 0], I0_sq=lag_i[:, 0] ** 2,
        I_roll6=current_history[:, 6], A0=local.A.to_numpy(), W0=local.wind.to_numpy(),
        air_mean=air.mean(axis=1), air_max=air.max(axis=1), air_min=air.min(axis=1), air_end=air[:, -1],
        wind_mean=wind.mean(axis=1), wind_max=wind.max(axis=1), wind_min=wind.min(axis=1), wind_end=wind[:, -1],
        wind_gt15_cnt=(wind >= 15).sum(axis=1), wind_gt20_cnt=(wind >= 20).sum(axis=1),
        doy_sin=np.sin(2 * np.pi * origin.dayofyear.to_numpy() / 365.25),
        doy_cos=np.cos(2 * np.pi * origin.dayofyear.to_numpy() / 365.25),
        wind_roll6=current_history[:, 7], I_lag1=lag_i[:, 1], I_lag6=lag_i[:, 2], I_lag24=lag_i[:, 3],
        endpoint=future_t[:, -1], window_max=future_t.max(axis=1),
        origin_T_known=np.isfinite(lag_t[:, 0]), temperature_history_complete=model.finite(lag_t),
        current_history_complete=model.finite(current_history), weather_complete=model.finite(air, wind),
        past_peak_complete=np.isfinite(peak_past), endpoint_label_known=np.isfinite(future_t[:, -1]),
        window_max_label_known=model.finite(future_t)))
    weather_path = pd.DataFrame(np.column_stack([air, wind]), columns=[
        f"{field}_h{lead}" for field in ("air", "wind") for lead in LEADS])
    return pd.concat([features, weather_path], axis=1), current_history, air, wind, future_i


def current_paths(frame: pd.DataFrame, history: np.ndarray, air: np.ndarray, wind: np.ndarray,
                  truth: np.ndarray, quarterly: bool):
    """Make every path using only labels matured strictly before its fold starts."""
    current_h = np.column_stack([np.repeat(history, len(LEADS), axis=0), np.tile(LEADS, len(frame))])
    current_w = np.column_stack([current_h, air.ravel(), wind.ravel()])
    trainable = model.finite(current_w, truth.ravel())
    ready = (frame.current_history_complete & frame.weather_complete).to_numpy()
    first_test = ready & frame.origin.ge(START_FEATURES).to_numpy()
    if not first_test.any():
        raise ValueError(f"No usable current features for {frame.asset.iloc[0]}")
    folds = pd.period_range(START_FEATURES, frame.origin.max(), freq="Q") if quarterly else [None]
    shapes = (len(frame), len(LEADS))
    paths = {service: np.full(shapes, np.nan) for service in ("history", "weather", "frozen")}
    fit_cutoff = np.full(len(frame), np.datetime64("NaT"), dtype="datetime64[us]")
    audit = []
    for fold in folds:
        cutoff = START_FEATURES if fold is None else fold.start_time
        test = first_test if fold is None else ready & frame.origin.dt.to_period("Q").eq(fold).to_numpy()
        if not test.any():
            continue
        train = trainable & np.repeat(frame.end_time.lt(cutoff).to_numpy(), len(LEADS))
        if not train.any():
            raise ValueError(f"No matured current training rows for {frame.asset.iloc[0]} at {cutoff}")
        used = train.reshape(shapes).any(axis=1)
        latest_label = frame.loc[used, "end_time"].max()
        first_issue = frame.loc[test, "origin"].min()
        if not latest_label < cutoff <= first_issue:
            raise ValueError(f"Current fold overlap for {frame.asset.iloc[0]} at {cutoff}")
        first_fold = cutoff == START_FEATURES
        methods = {"history": current_h, "weather": current_w} if quarterly else {"weather": current_w}
        for service, features in methods.items():
            fit = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=12, learning_rate=.07,
                                               l2_regularization=2., random_state=2026, early_stopping=False)
            fit.fit(features[train], truth.ravel()[train])
            paths[service][test] = fit.predict(features[np.repeat(test, len(LEADS))]).reshape(-1, len(LEADS))
            if first_fold and service == "weather":
                paths["frozen"][first_test] = fit.predict(features[np.repeat(first_test, len(LEADS))]).reshape(
                    -1, len(LEADS))
        fit_cutoff[test] = cutoff.to_datetime64()
        audit.append(dict(asset=frame.asset.iloc[0], fit_cutoff_utc=cutoff, max_train_window_end_utc=latest_label,
                          first_prediction_origin_utc=first_issue, last_prediction_origin_utc=frame.loc[test, "origin"].max(),
                          train_origins=int(used.sum()), train_lead_rows=int(train.sum()), predicted_origins=int(test.sum())))
    return paths, fit_cutoff, audit


def rc_readouts(params, initial: np.ndarray, air: np.ndarray, paths: np.ndarray):
    state = initial.copy()
    maximum = np.full_like(state, -np.inf)
    for lead in range(len(LEADS)):
        state = model.propagate(params, state, air[:, lead:lead + 1], paths[:, lead:lead + 1])
        maximum = np.maximum(maximum, state)
    return state, maximum


def prepare_asset(farm: str, asset: str, xyz: pd.DataFrame, weather: pd.DataFrame, quarterly: bool):
    with threadpool_limits(limits=1):
        stop = pd.Timestamp(END_YEAR[farm] + 1, 1, 1)
        grid = pd.date_range(pd.Timestamp(FIRST_YEAR, 1, 1), stop, freq="h", inclusive="left")
        hour = xyz.set_index("time").sort_index().reindex(grid)
        frame, history, air, wind, future_i = daily_histories(hour, weather, asset, stop)
        paths, cutoff, audit = current_paths(frame, history, air, wind, future_i, quarterly)
        params = model.physical_fit(hour, "T", START_FEATURES)
        frame.insert(0, "farm", farm)
        frame["asset_idx"] = ASSETS[farm].index(asset)
        frame["current_fit_cutoff_utc"] = cutoff
        frozen = paths["frozen"]
        with np.errstate(invalid="ignore"):
            frame["iw_mean"] = frozen.mean(axis=1)
            frame["iw_max"] = frozen.max(axis=1)
            frame["iw_end"] = frozen[:, -1]
            frame["iw_sq_mean"] = (frozen ** 2).mean(axis=1)
        base = frame.T0.to_numpy()
        extra = {}
        services = ("frozen", "history", "weather") if quarterly else ("frozen",)
        for service in services:
            extra[f"rc_{service}_endpoint"], extra[f"rc_{service}_window_max"] = rc_readouts(
                params, base, air, paths[service])
        if quarterly:
            for service, current in [("history", paths["history"]), ("weather", paths["weather"]), ("observed", future_i)]:
                extra.update(zip(heat_columns(service), (current ** 2).T))
        frame = pd.concat([frame, pd.DataFrame(extra)], axis=1)
        rho, intercept, ambient, heat = params
        physical = dict(farm=farm, asset=asset, fit_end_exclusive_utc=START_FEATURES, rho=rho,
                        intercept=intercept, ambient=ambient, heat_per_1000_A2=heat)
        return frame, [dict(farm=farm, **row) for row in audit], physical


def load_hourly(farm: str, output: Path, cache: Path, legacy: bool) -> pd.DataFrame:
    if legacy:
        path = cache / HOURLY_DIR.name / f"{farm}_2021_{END_YEAR[farm]}.csv.gz"
        return pd.read_csv(path, parse_dates=["time"])
    return pd.read_parquet(output / "hourly" / f"{farm}.parquet", columns=["time", "asset", *CHANNELS])


def prepare_all(cache: Path, output: Path, stage: Path, pool: ProcessPoolExecutor, legacy: bool):
    gfs = load_weather(cache)
    jobs = {}
    for farm in END_YEAR:
        weather = build_gfs_hourly_for_site(farm, "wind_10m_ms", gfs)
        hour = load_hourly(farm, output, cache, legacy)
        if set(hour.asset.unique()) != set(ASSETS[farm]):
            raise ValueError(f"Unexpected hourly asset inventory for {farm}")
        for asset, group in hour.groupby("asset"):
            jobs[pool.submit(prepare_asset, farm, asset, group.drop(columns="asset"), weather, not legacy)] = farm

    frames = {farm: [] for farm in END_YEAR}
    remaining = {farm: len(assets) for farm, assets in ASSETS.items()}
    folds, physical = [], []
    for future in as_completed(jobs):
        farm = jobs[future]
        frame, fold_audit, params = future.result()
        frames[farm].append(frame)
        folds.extend(fold_audit)
        physical.append(params)
        remaining[farm] -= 1
        if not remaining[farm]:
            combined = pd.concat(frames.pop(farm), ignore_index=True).sort_values(["origin", "asset"])
            combined.to_parquet(stage / f"{farm}.parquet", index=False, compression="zstd")
            print(f"Prepared {farm}: {len(combined):,} calendar origins on {combined.asset.nunique()} assets", flush=True)
    if not legacy:
        write_csv(pd.DataFrame(folds).sort_values(["farm", "asset", "fit_cutoff_utc"]), output / "current_oof_folds.csv")
        write_csv(pd.DataFrame(physical).sort_values(["farm", "asset"]), output / "rc_2021_coefficients.csv")
