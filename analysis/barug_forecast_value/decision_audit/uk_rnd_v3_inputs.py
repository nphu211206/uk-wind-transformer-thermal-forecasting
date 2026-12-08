"""Build issue-time current predictors and a separate bank of realized drivers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from uk_multiyear_eval import build_gfs_hourly_for_site
from uk_rebuilt_features import GFS_FILES, at_offsets, load_weather
from uk_rnd_physics import reindex_asset
from uk_rnd_v3_common import (KEY, LEADS, OUTPUT, V1, V2, array, hcols, record_stage,
                              save_table, snapshot)
from uk_scada_harmonized import ASSETS, CACHE, END_YEAR


OBS = ("Q1", "wind", "A", "P", "R", "setpoint", "curtail")
STEPS = (0, -1, -3, -6, -12, -24)
TRUTH = dict(zip(OBS, ("heat", "wind", "air", "power", "reactive", "setpoint", "curtail")))
SCALES = {"Q1": 1e6, "P": 1e3, "R": 1e3, "setpoint": 1e3}
LOCAL = ["asset_idx", "sin_doy", "cos_doy", "A_lag0", "P_lag0", "P_lag6", "R_lag0",
         "setpoint_lag0", "setpoint_lag6", "curtail_lag0", "yaw_sin_lag0", "yaw_cos_lag0",
         "Qvar_lag0", *[f"{c}_lag{-lag}" for c in ("Q1", "wind") for lag in STEPS],
         "issue_low_load"]
PEER = ["peer_fraction", "peer_wind", "peer_wind_spread", "peer_wind_change", "peer_q",
        "peer_low_load", "peer_setpoint", "peer_q_change", "peer_wind_innovation"]


def weather_frames(gfs):
    result = {}
    for farm in END_YEAR:
        a = build_gfs_hourly_for_site(farm, "wind_10m_ms", gfs)
        w = build_gfs_hourly_for_site(farm, "wind_80m_ms", gfs)
        result[farm] = pd.DataFrame({"air": a.air, "w10": a.wind, "w80": w.wind})
    return result


def peer_context(issues, farm):
    data = issues.copy()
    data["wind_change"] = data.wind_lag0 - data.wind_lag6
    data["q_change"] = data.Q1_lag0 - data.Q1_lag6
    data["wind_innovation"] = data.wind_lag0 - data.gfs_issue_w80
    columns = ["wind_lag0", "wind_change", "Q1_lag0", "issue_low_load", "setpoint_lag0",
               "q_change", "wind_innovation"]
    renamed = dict(zip(columns, [c for c in PEER if c not in ("peer_fraction", "peer_wind_spread")]))
    outputs = []
    for asset in ASSETS[farm]:
        peer = data.loc[data.asset.ne(asset)].groupby("origin")
        values = peer[columns].median().rename(columns=renamed)
        values["peer_fraction"] = peer.wind_lag0.count() / (len(ASSETS[farm]) - 1)
        values["peer_wind_spread"] = peer.wind_lag0.quantile(.75) - peer.wind_lag0.quantile(.25)
        outputs.append(issues.loc[issues.asset.eq(asset)].join(values, on="origin", validate="many_to_one"))
    return pd.concat(outputs, ignore_index=True)


def build_farm(farm, weather, output):
    stop = pd.Timestamp(END_YEAR[farm] + 1, 1, 1)
    frames, actuals = [], []
    weather_name = ("air", "w10", "w80")
    signals = (*OBS, "yaw_sin", "yaw_cos", "Qvar")
    raw = pd.read_parquet(V1 / f"scada_{farm}_delay0.parquet", columns=["asset", "time", *signals])
    for asset, group in raw.groupby("asset", sort=True):
        h = reindex_asset(group, stop)
        pos = np.flatnonzero((h.index.hour == 12) & (h.index + pd.Timedelta(hours=24) < stop))
        origin = h.index[pos]
        cols = dict(farm=farm, asset=asset, origin=origin, end_time=origin + pd.Timedelta(hours=24),
                    last_observation_end_utc=origin, nwp_init_utc=origin.normalize(),
                    asset_idx=ASSETS[farm].index(asset), sin_doy=np.sin(2 * np.pi * origin.dayofyear / 365.25),
                    cos_doy=np.cos(2 * np.pi * origin.dayofyear / 365.25))
        for name in signals:
            levels = at_offsets(h[name], pos, STEPS) / SCALES.get(name, 1.)
            cols.update(zip((f"{name}_lag{-lag}" for lag in STEPS), levels.T))
        cols["issue_low_load"] = np.where(np.isfinite(cols["P_lag0"]) & np.isfinite(cols["wind_lag0"]),
                                         (cols["P_lag0"] < .2) & (cols["wind_lag0"] >= 8), np.nan)
        cols["gfs_issue_w80"] = weather[farm].w80.reindex(origin).to_numpy()
        for other, fc in weather.items():
            for name in weather_name if other == farm else ("w80",):
                label = name if other == farm else f"w80_{other}"
                cols.update(zip(hcols(label), at_offsets(fc[name].reindex(h.index), pos, LEADS).T))
        frames.append(pd.DataFrame(cols))
        truth = {k: cols[k] for k in KEY}
        for name, label in TRUTH.items():
            truth.update(zip(hcols(label), (at_offsets(h[name], pos, LEADS) / SCALES.get(name, 1.)).T))
        actuals.append(pd.DataFrame(truth))
    issue = peer_context(pd.concat(frames, ignore_index=True), farm)
    wanted = ["Q1_lag0", "Q1_lag1", "Q1_lag6", "Q1_lag24", "wind_lag0", "A_lag0", "gfs_issue_w80"]
    issue = issue.loc[issue[wanted].notna().all(axis=1)].sort_values(["origin", "asset"]).reset_index(drop=True)
    truth = issue[KEY].merge(pd.concat(actuals, ignore_index=True), on=KEY, validate="one_to_one")
    ref = pd.read_parquet(V2 / f"current_paths_{farm}.parquet", columns=[*KEY, *hcols("q_true"), *hcols("w_true")])
    known = ref.merge(truth, on=KEY, validate="one_to_one")
    if len(known) != len(ref):
        raise ValueError(f"{farm}: archived current keys missing from input bank")
    for a, b in [("q_true", "heat"), ("w_true", "wind")]:
        np.testing.assert_allclose(array(known, a), array(known, b), rtol=0, atol=1e-9, equal_nan=True)
    files = [save_table(d, output / f"{name}_{farm}.parquet")
             for d, name in ((issue, "issue_inputs"), (truth, "realized_drivers"))]
    print(f"V3 inputs {farm}: {len(issue):,} issues, {len(known):,} v2 current paths reproduced", flush=True)
    return files


def load_inputs(output, farm):
    issue = pd.read_parquet(output / f"issue_inputs_{farm}.parquet")
    actual = pd.read_parquet(output / f"realized_drivers_{farm}.parquet")
    if not issue[KEY].equals(actual[KEY]):
        raise ValueError(f"{farm}: issue and label banks are misaligned")
    return issue, actual


def lead_design(d, farm, scope="local", wind=None):
    """Issue-mode design, or an explicit measured-wind bridge with neutral weather slots."""
    w80, w10, air = (array(d, k) for k in ("w80", "w10", "air"))
    lead = np.broadcast_to(LEADS, w80.shape)
    local = d[LOCAL].to_numpy(dtype=float)
    shape = (*w80.shape, len(LOCAL))
    matrix = [np.broadcast_to(local[:, None, :], shape), lead, np.cos(2 * np.pi * (lead + 12) / 24), air]
    if wind is not None:
        # This branch holds issue covariates fixed while changing future wind.
        matrix.extend([wind, np.clip(wind, 3, 13) ** 3 / 13 ** 3])
    else:
        pad = np.pad(w80, ((0, 0), (2, 2)), mode="edge")
        matrix.extend([w80, w10, w80 - w10, (pad[:, 1:-3] + w80 + pad[:, 3:-1]) / 3,
                       pad[:, 4:] - pad[:, :-4], np.clip(w80, 3, 13) ** 3 / 13 ** 3,
                       w80 - d.gfs_issue_w80.to_numpy()[:, None]])
    if scope in ("peer", "both"):
        matrix.extend(np.broadcast_to(d[c].to_numpy()[:, None], lead.shape) for c in PEER)
    if scope in ("spatial", "both"):
        matrix.extend(array(d, f"w80_{region}") - w80 for region in END_YEAR if region != farm)
    return np.dstack(matrix).astype("float32")


def run(output, cache, workers):
    snapshot(output)
    weather = weather_frames(load_weather(cache))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [pool.submit(build_farm, farm, weather, output) for farm in END_YEAR]
        files = [file for task in tasks for file in task.result()]
    record_stage(output, "inputs", files,
                 [__file__, "uk_rnd_physics.py", "uk_rebuilt_features.py", "uk_multiyear_eval.py"], (),
                 dict(weather="One archived 00Z cycle. Local 10m and 80m winds plus the two other farm grid points.",
                      context="Leave-self-out fleet summaries of intervals ending at issue. Own current and load lags only.",
                      labels="Realized wind, ambient, heat and electrical paths are isolated from issue input tables.",
                      heat="Hourly mean squared 10-minute SCADA current in millions of A squared."),
                 [cache / name for name in GFS_FILES])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--workers", type=int, default=3)
    a = p.parse_args()
    run(a.output, a.cache, a.workers)
