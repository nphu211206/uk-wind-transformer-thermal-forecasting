"""Fit the fixed v3 readout factorial with restartable quarterly checkpoints."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256 as digest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import uk_rnd_v3_readouts as heads
from uk_rnd_physics import RICH
from uk_rnd_v3_common import (CASE, KEY, OUTPUT, TARGETS, common_panel, exact_match,
                              record_stage, save_table, sha256)
from uk_scada_harmonized import END_YEAR


@lru_cache(maxsize=1)
def prepare(output, farm):
    data = heads.frames(output, farm)
    local = heads.common_features(data)
    geometry = heads.geometry_features(data)
    hold = data.T0.to_numpy()
    designs = {}
    for target in TARGETS:
        scalar = data[f"v2_point_{target}"].to_numpy()
        point = data[f"v3_joint_{target}"].to_numpy()
        joint = data[f"joint_anchor_{target}"].to_numpy()
        shuffle = data[f"shuffled_anchor_{target}"].to_numpy()
        shared = np.column_stack([local, geometry, scalar, point, *(
            data[f"{tag}_{target}"] for tag in ("static_state", "wind_state", "projection_median",
                                                "projection_mean", "forecast_static", "forecast_wind")
        )])
        coherent = np.column_stack([shared, heads.fan_features(data, "coherent", target),
                                    heads.fan_features(data, "wind_coherent", target)])
        shuffled = np.column_stack([shared, heads.fan_features(data, "shuffled", target),
                                    heads.fan_features(data, "wind_shuffled", target)])
        designs[target] = {
            "scalar_rc": (np.column_stack([local, scalar]), scalar, False, None),
            "direct_plain": (coherent, hold, False, None),
            "point_plain": (coherent, point, False, None),
            "scenario_plain": (coherent, joint, False, None),
            "direct_tail": (coherent, hold, True, None),
            "scenario_tail": (coherent, joint, True, None),
            "shuffled_tail": (shuffled, shuffle, True, None),
            "recent_tail": (coherent, joint, True, 210.),
        }
    gap = np.maximum(0., data.window_max.to_numpy() - data.endpoint.to_numpy())
    gap_base = np.maximum(0., data.joint_anchor_window_max.to_numpy() - data.joint_anchor_endpoint.to_numpy())
    gap_x = np.column_stack([designs["window_max"]["scenario_tail"][0], data.joint_anchor_endpoint, gap_base])
    return data, data.origin.dt.to_period("Q"), designs, gap, gap_base, gap_x


def checkpoint_file(work, farm, quarter):
    return work / f"{farm}_{quarter}.npz"


def fit_quarter(output, farm, quarter, path):
    with threadpool_limits(limits=1):
        data, quarters, designs, gap, gap_base, gap_x = prepare(output, farm)
        cut = quarter.start_time
        mature = data.end_time.lt(cut).to_numpy()
        use = quarters.eq(quarter).to_numpy()
        peak = data.past_peak_complete.to_numpy()
        category = [RICH.index("asset_idx")]
        values = {}
        for target, design in designs.items():
            actual = data[target].to_numpy()
            train = mature & np.isfinite(actual)
            if target == "window_max":
                train &= peak
            for name, (x, base, weighted, half_life) in design.items():
                values[f"{target}_{name}"] = heads.fit_head(data, x, actual, base, train, use, cut,
                                                             weighted, half_life, category=category)
        values["excursion"] = np.maximum(0., heads.fit_head(
            data, gap_x, gap, gap_base, mature & peak, use, cut, True, category=category, gap=True))
    values["positions"] = np.flatnonzero(use)
    pending = path.with_suffix(".pending")
    with pending.open("wb") as handle:
        np.savez_compressed(handle, **values)
    pending.replace(path)


def assemble(output, farm, work, schedule):
    data = heads.frames(output, farm)
    quarters = data.origin.dt.to_period("Q")
    score = data.origin.ge(heads.START).to_numpy()
    predictions = {target: {name: np.full(len(data), np.nan) for name in heads.READOUTS} for target in TARGETS}
    excursion = np.full(len(data), np.nan)
    fits, adjustments, forecasts = [], [], []
    for quarter in schedule:
        cut = quarter.start_time
        use = quarters.eq(quarter).to_numpy()
        mature = data.end_time.lt(cut).to_numpy()
        with np.load(checkpoint_file(work, farm, quarter), allow_pickle=False) as block:
            np.testing.assert_array_equal(block["positions"], np.flatnonzero(use))
            excursion[use] = block["excursion"]
            for target, mapping in predictions.items():
                train = mature & data[target].notna().to_numpy()
                if target == "window_max":
                    train &= data.past_peak_complete.to_numpy()
                for name, vector in mapping.items():
                    vector[use] = block[f"{target}_{name}"]
                fits.append(dict(farm=farm, target=target, fit_cutoff_utc=cut,
                                 max_train_end_utc=data.loc[train, "end_time"].max(),
                                 first_issue_utc=data.loc[use, "origin"].min(),
                                 train_cases=int(train.sum()), cases=int(use.sum())))
    for target, mapping in predictions.items():
        base = data[f"joint_anchor_{target}"].to_numpy()
        correction, audit = heads.offset_calibration(data, mapping["scenario_tail"], data[target].to_numpy(), base)
        mapping["calibrated_tail"] = correction
        linked = predictions["endpoint"]["scenario_tail"]
        mapping["linked_tail"] = linked if target == "endpoint" else linked + excursion
        out = data.loc[score, [*KEY, "end_time", "nwp_init_utc", "last_observation_end_utc", target]]
        out = out.rename(columns={target: "actual"}).reset_index(drop=True).assign(target=target)
        forecasts.append(pd.concat([out, pd.DataFrame({name: p[score] for name, p in mapping.items()})], axis=1))
        adjustments.extend(dict(farm=farm, target=target, **row) for row in audit)
    return pd.concat(forecasts, ignore_index=True), fits, adjustments


def run(output, workers):
    execution_lock = "".join(sha256(Path(p)) for p in (
        __file__, heads.__file__, output / "states_manifest.json", output / "baseline_snapshot.json"))
    work = output / (".readout_" + digest(execution_lock.encode("ascii")).hexdigest()[:16])
    work.mkdir(exist_ok=True)
    schedule, tasks = {}, []
    for farm in END_YEAR:
        days = pd.read_parquet(output / f"state_features_{farm}.parquet", columns=["origin"]).origin
        schedule[farm] = sorted(days[days.ge(heads.START)].dt.to_period("Q").unique())
        for quarter in schedule[farm]:
            tasks.append((int(days.lt(quarter.start_time).sum()), farm, quarter))
    pending = [(farm, q, checkpoint_file(work, farm, q)) for _, farm, q in sorted(tasks, reverse=True)
               if not checkpoint_file(work, farm, q).exists()]
    finished = len(tasks) - len(pending)
    print(f"Readout quarters already saved: {finished} / {len(tasks)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(fit_quarter, output, farm, q, dest) for farm, q, dest in pending]
        for job in as_completed(jobs):
            job.result()
            finished += 1
            if finished % 5 == 0 or finished == len(tasks):
                print(f"Readout quarters saved: {finished} / {len(tasks)}", flush=True)
    results = [assemble(output, farm, work, schedule[farm]) for farm in END_YEAR]
    common = common_panel()
    daily = pd.concat([d for d, _, _ in results], ignore_index=True)
    names = ["physical", "tail_weighted", "matched_direct", "polished"]
    ref = common[[*CASE, "actual", "hot_threshold_C", *names, "v1_statistical_residual", "direct_early_train"]]
    ref = ref.rename(columns={name: f"v2_{name}" for name in names})
    d = ref.merge(daily.drop(columns="actual"), on=CASE, validate="one_to_one")
    exact_match(common, daily[CASE + ["actual"]].merge(d[CASE], on=CASE, validate="one_to_one"), CASE)
    tables = {
        "point_daily.parquet": d.sort_values(CASE),
        "point_scores.csv": heads.scores(d),
        "v2_switch_attribution.csv": heads.switch_attribution(common),
        "point_folds.csv": pd.DataFrame(row for _, f, _ in results for row in f),
        "offset_folds.csv": pd.DataFrame(row for _, _, f in results for row in f),
    }
    files = [save_table(frame, output / file) for file, frame in tables.items()]
    record_stage(output, "readout", files, [__file__, heads.__file__, "uk_rnd_v3_states.py", "uk_rnd_v2_common.py"],
                 ("states",), dict(
                     cutoffs="Expanding quarterly heads with strictly matured target labels.",
                     controls="Matched direct uses identical issued features. A shuffled fan replaces coherent innovations.",
                     stability="Fixed architecture factorial with common train-only support bounds.",
                     tail="Weight past labels above the prior 90th percentile by 2.25.",
                     recency="210-day half-life and separate mature OOF monthly offset calibration.",
                     link="Joint endpoint and nonnegative excursion enforce a consistent maximum.",
                     execution="Each immutable forecast quarter is fitted independently and checkpointed before assembly.",
                 ))
    for _, farm, q in tasks:
        checkpoint_file(work, farm, q).unlink()
    if not any(work.iterdir()):
        work.rmdir()
    print(f"V3 readouts saved on {len(d):,} exact common temperature cases", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    run(a.output, a.workers)
