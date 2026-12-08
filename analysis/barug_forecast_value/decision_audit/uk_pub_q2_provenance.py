"""Recount Kelmarsh release defects on the original transformer-temperature channel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from uk_pub_q2_common import OUTPUT, REBUILT, init, read_json, record, sha256, table
from uk_scada_harmonized import (ASSETS, BOUNDS, CACHE, DUPLICATE_TOLERANCE, KEL_COLS, REPO_DATA,
                                 archive_inventory, clean_samples)


TEMP_FIELD = next(key for key, value in KEL_COLS.items() if value == "T")
TIME_FIELD = next(key for key, value in KEL_COLS.items() if value == "time")
SUMS = ["rows", "valid", "nulls", "bad", "under", "sentinel"]


def groups_for(rows, asset):
    d = rows.rename(columns={TIME_FIELD: "time", TEMP_FIELD: "T"}).assign(asset=asset)
    cleaned, audit = clean_samples(d.copy(), ("T",), start_stamped=True)
    source = pd.to_numeric(d.loc[cleaned.index, "T"], errors="coerce")
    cleaned = cleaned.assign(rows=1, valid=cleaned["T"].notna(),
                             nulls=d.loc[cleaned.index, "T"].isna(),
                             bad=d.loc[cleaned.index, "T"].notna() & cleaned["T"].isna(),
                             under=source.lt(BOUNDS["T"][0]),
                             sentinel=np.isclose(source, float(np.float32(-273.2)), atol=5e-5, rtol=0))
    aggs = {name: (name, "sum") for name in SUMS}
    aggs.update(lo=("T", "min"), hi=("T", "max"))
    return cleaned.groupby("time", sort=False).agg(**aggs), cleaned.time, audit


def evaluate_groups(blocks):
    all_groups = pd.concat(blocks).groupby(level=0, sort=True)
    d = all_groups[SUMS].sum()
    d[["lo", "hi"]] = pd.concat([all_groups.lo.min(), all_groups.hi.max()], axis=1)
    repeated = d.rows.gt(1)
    conflict = d.hi.sub(d.lo).gt(DUPLICATE_TOLERANCE)
    single = repeated & d.valid.eq(1) & d.nulls.gt(0)
    recovered = repeated & d.valid.gt(0) & d.nulls.gt(0) & ~conflict
    return dict(
        aligned_rows=int(d.rows.sum()),
        unique_stamps=len(d),
        duplicate_timestamps=int(repeated.sum()),
        duplicate_rows_removed=int((d.rows - 1).sum()),
        np_missing_temp_rows=int(d.nulls.sum()),
        invalid_temp_rows=int(d.bad.sum()),
        below_minus10_rows=int(d.under.sum()),
        float32_minus273_2_rows=int(d.sentinel.sum()),
        timestamps_with_float32_minus273_2=int(d.sentinel.gt(0).sum()),
        timestamps_with_below_minus10=int(d.under.gt(0).sum()),
        temp_conflict_timestamps=int(conflict.sum()),
        repeated_timestamps_with_one_valid_and_nulls=int(single.sum()),
        repeated_timestamps_with_valid_temp_and_nulls=int(recovered.sum()),
        repeated_timestamps_still_missing_temp=int((repeated & (d.valid.eq(0) | conflict)).sum()),
    )


def inspect_archive(source):
    result = []
    with ZipFile(source.path) as z:
        names = sorted(name for name in z.namelist() if name.startswith("Turbine_Data_Kelmarsh_") and name.endswith(".csv"))
        for name in names:
            unit = re.fullmatch(r"Turbine_Data_Kelmarsh_(\d+)_.*\.csv", name)
            if unit is None:
                raise ValueError(name)
            asset = f"KEL_{int(unit[1]):02d}"
            blocks, counts, previous, resets = [], {}, None, 0
            with z.open(name) as f:
                comments = [f.readline().decode("utf-8-sig", errors="replace").strip() for _ in range(9)]
                if "# Time zone: UTC" not in comments:
                    raise ValueError("UTC declaration changed")
                for chunk in pd.read_csv(f, usecols=[TIME_FIELD, TEMP_FIELD], chunksize=350_000):
                    group, stamps, audit = groups_for(chunk, asset)
                    blocks.append(group)
                    for key, n in audit.items():
                        counts[key] = counts.get(key, 0) + n
                    if len(stamps):
                        resets += int(stamps.diff().lt(pd.Timedelta(0)).sum())
                        resets += int(previous is not None and stamps.iloc[0] < previous)
                        previous = stamps.iloc[-1]
            summary = evaluate_groups(blocks)
            if summary["invalid_temp_rows"] != counts["T_invalid_rows"]:
                raise ValueError("Temperature rejection counts differ from the frozen cleaner")
            result.append(dict(farm=source.farm, year=source.year, asset=asset, archive=source.path.name,
                               member=name, time_order_resets=resets, **counts, **summary))
    print(f"Kelmarsh {source.year}: {len(result)} archived turbine files recounted", flush=True)
    return result


def run(output, workers):
    init(output)
    sources = [item for item in archive_inventory(CACHE, REPO_DATA) if item.farm == "kelmarsh"]
    manifest = read_json(REBUILT / "scada_manifest.json")
    hold = {x["archive"]: x["sha256"] for x in manifest["sources"] if x["farm"] == "kelmarsh"}
    for source in sources:
        if sha256(source.path) != hold[source.path.name]:
            raise ValueError(f"Unexpected archive {source.path.name}")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        member = pd.DataFrame(row for result in pool.map(inspect_archive, sources) for row in result)
    old = pd.read_csv(REBUILT / "scada_member_audit.csv").query("farm == 'kelmarsh'")
    fields = ["raw_rows", "unparseable_time_rows", "off_grid_time_rows", "T_raw_null_rows", "T_invalid_rows"]
    both = member.merge(old[["member", *fields]], on="member", validate="one_to_one", suffixes=("_new", "_old"))
    if len(both) != len(old) or len(member) != len(old):
        raise ValueError("Kelmarsh member inventory differs")
    for col in fields:
        if not both[col + "_new"].eq(both[col + "_old"]).all():
            raise ValueError(f"Member audit differs for {col}")
    duplicate = pd.read_csv(REBUILT / "scada_duplicate_audit.csv").query("farm == 'kelmarsh'").iloc[0]
    names = {"aligned_rows": "raw_aligned_rows", "unique_stamps": "unique_samples",
             "duplicate_rows_removed": "duplicate_rows_removed", "duplicate_timestamps": "duplicate_timestamps",
             "temp_conflict_timestamps": "T_conflict_samples"}
    for field, historic in names.items():
        if int(member[field].sum()) != int(duplicate[historic]):
            raise ValueError(f"Duplicate audit differs for {field}")
    year = member.groupby("year", as_index=False).sum(numeric_only=True)
    year["turbine_files"] = member.groupby("year").size().to_numpy()
    coverage = []
    for farm, names in ASSETS.items():
        hourly = pd.read_parquet(REBUILT / "hourly" / f"{farm}.parquet", columns=["T", "A", "I", "wind"])
        coverage.append(dict(farm=farm, assets=len(names), hourly_rows=len(hourly), complete_temperature=hourly["T"].notna().sum(),
                             complete_all=hourly.notna().all(axis=1).sum()))
    paths = [table(output, "kelmarsh_source_members.csv", member), table(output, "kelmarsh_cleaning_by_year.csv", year),
             table(output, "scada_hourly_coverage.csv", pd.DataFrame(coverage))]
    record(output, "provenance", paths, [Path(__file__).name, "uk_scada_harmonized.py", "uk_multiyear_extract.py"],
           inputs=[item.path for item in sources], design=dict(
               temperature="Exact Greenbyte transformer temperature channel, 2021 to 2024. Counts are raw rows or unique unit and end stamps as labelled.",
               sentinels="Inclusive [-10, 180] degC bounds. Float32 -273.2 detected to 0.00005 degC for audit. Other channels follow frozen rules.",
               duplicates="Trace counts to locked logs. Report recoverable channel values separately from excess source rows.",
           ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.output, args.workers)
