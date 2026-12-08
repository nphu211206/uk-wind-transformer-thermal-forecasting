"""Rebuild the UK benchmark's hourly inputs from public ten-minute archives."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from functools import reduce
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from uk_multiyear_extract import CACHE, KEL_COLS, PEN_COLS, REPO_DATA


OUTPUT = REPO_DATA.parent.parent / "outputs" / "barug_research" / "uk_rebuilt"
FIRST_YEAR = 2021
END_YEAR = {"kelmarsh": 2024, "penmanshiel": 2024, "towie": 2025}
ASSETS = {
    "kelmarsh": tuple(f"KEL_{i:02d}" for i in range(1, 7)),
    "penmanshiel": tuple(f"PEN_{i:02d}" for i in range(1, 16) if i != 3),
    "towie": tuple(f"TOW_{i}" for i in range(2304510, 2304531)),
}
CHANNELS = ("T", "A", "I", "wind")
BOUNDS = {"T": (-10, 180), "A": (-40, 60), "I": (0, 5000), "wind": (0, 80)}
DUPLICATE_TOLERANCE = 0.01
SAMPLES_PER_HOUR = 6
TOWIE_TABLES = {
    "tblSCTurTemp": {"wtc_TraOilTF_mean": "T", "wtc_AmbieTmp_mean": "A"},
    "tblSCTurGrid": {"wtc_AmpPhR_mean": "I"},
    "tblSCTurbine": {"wtc_AcWindSp_mean": "wind"},
}
DOIS = {"kelmarsh": "10.5281/zenodo.16807551", "penmanshiel": "10.5281/zenodo.16807304",
        "towie": "10.5281/zenodo.22662930"}


@dataclass(frozen=True)
class Archive:
    farm: str
    year: int
    path: Path


def archive_inventory(cache: Path, discovered: Path) -> list[Archive]:
    archives = []
    for year in range(FIRST_YEAR, END_YEAR["kelmarsh"] + 1):
        directory = discovered / "kelmarsh_2024" if year == 2024 else cache / "kelmarsh"
        matches = sorted(directory.glob(f"Kelmarsh_SCADA_{year}_*.zip"))
        if len(matches) != 1:
            raise ValueError(f"Expected one Kelmarsh SCADA ZIP for {year} in {directory}, found {matches}")
        archives.append(Archive("kelmarsh", year, matches[0]))
    for year, count in {2021: 2, 2022: 2, 2023: 5, 2024: 1}.items():
        matches = sorted((cache / "penmanshiel").glob(f"Penmanshiel_SCADA_{year}_*.zip"))
        if len(matches) != count:
            raise ValueError(f"Expected {count} Penmanshiel SCADA ZIPs for {year}, found {matches}")
        archives.extend(Archive("penmanshiel", year, match) for match in matches)
    for year in range(FIRST_YEAR, END_YEAR["towie"] + 1):
        directory = discovered / "hill_of_towie" if year >= 2024 else cache / "hill_of_towie"
        path = directory / f"{year}.zip"
        if not path.is_file():
            raise FileNotFoundError(path)
        archives.append(Archive("towie", year, path))
    return archives


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    pending = path.with_name(path.name + ".pending")
    compression = {"method": "gzip", "compresslevel": 3, "mtime": 0} if path.suffix == ".gz" else None
    frame.to_csv(pending, index=False, compression=compression)
    pending.replace(path)


def write_json(data: dict, path: Path) -> None:
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def clean_samples(raw: pd.DataFrame, channels: tuple[str, ...], start_stamped: bool):
    """Represent every sample by the UTC end of its ten-minute measurement interval."""
    time = pd.to_datetime(raw.pop("time"), format="mixed", errors="coerce", utc=True).dt.tz_convert(None)
    on_grid = time.notna() & time.eq(time.dt.floor("10min"))
    audit = {"raw_rows": len(raw), "unparseable_time_rows": int(time.isna().sum()),
             "off_grid_time_rows": int((time.notna() & ~on_grid).sum())}
    raw = raw.loc[on_grid].copy()
    raw["time"] = time.loc[on_grid]
    if start_stamped:
        raw["time"] += pd.Timedelta(minutes=10)
    for field in channels:
        lo, hi = BOUNDS[field]
        values = pd.to_numeric(raw[field], errors="coerce").astype("float64")
        valid = values.between(lo, hi)
        audit[f"{field}_raw_null_rows"] = int(raw[field].isna().sum())
        audit[f"{field}_invalid_rows"] = int((raw[field].notna() & ~valid).sum())
        raw[field] = values.where(valid)
    return raw[["asset", "time", *channels]], audit


def read_greenbyte_member(archive: ZipFile, member: str, farm: str):
    name = "Kelmarsh" if farm == "kelmarsh" else "Penmanshiel"
    prefix = "KEL" if farm == "kelmarsh" else "PEN"
    match = re.fullmatch(rf"Turbine_Data_{name}_(\d+)_.*\.csv", member)
    if match is None:
        raise ValueError(f"Unexpected turbine CSV name {member}")
    fields = KEL_COLS if farm == "kelmarsh" else PEN_COLS
    with archive.open(member) as stream:
        comments = [stream.readline().decode("utf-8-sig", errors="replace").strip() for _ in range(9)]
        if "# Time zone: UTC" not in comments:
            raise ValueError(f"Missing UTC declaration in {member}")
        raw = pd.read_csv(stream, usecols=list(fields)).rename(columns=fields)
    raw["asset"] = f"{prefix}_{int(match[1]):02d}"
    return clean_samples(raw, CHANNELS, start_stamped=True)


def read_towie_member(archive: ZipFile, member: str, fields: dict[str, str]):
    with archive.open(member) as stream:
        raw = pd.read_csv(stream, usecols=["TimeStamp", "StationId", *fields])
    identifiers = pd.to_numeric(raw.pop("StationId"), errors="coerce")
    if identifiers.isna().any() or identifiers.mod(1).ne(0).any():
        raise ValueError(f"Invalid StationId in {member}")
    raw["asset"] = "TOW_" + identifiers.astype("int64").astype(str)
    return clean_samples(raw.rename(columns={"TimeStamp": "time", **fields}), tuple(fields.values()),
                         start_stamped=False)


def stage_archive(source: Archive, staging: Path):
    started = perf_counter()
    staged, audits = {}, []
    with ZipFile(source.path) as archive:
        if source.farm == "towie":
            groups = {table: [f"{table}_{source.year}_{month:02d}.csv" for month in range(1, 13)]
                      for table in TOWIE_TABLES}
        else:
            groups = {"scada": sorted(name for name in archive.namelist()
                                     if name.startswith("Turbine_Data_") and name.endswith(".csv"))}
        for table, members in groups.items():
            if not members:
                raise ValueError(f"No SCADA members in {source.path}")
            path = staging / f"{source.farm}_{source.path.stem}_{table}.parquet"
            writer = None
            try:
                for member in members:
                    if source.farm == "towie":
                        raw, qc = read_towie_member(archive, member, TOWIE_TABLES[table])
                    else:
                        raw, qc = read_greenbyte_member(archive, member, source.farm)
                    encoded = pa.Table.from_pandas(raw, preserve_index=False)
                    if writer is None:
                        writer = pq.ParquetWriter(path, encoded.schema, compression="zstd")
                    writer.write_table(encoded)
                    audits.append({"farm": source.farm, "year": source.year, "archive": source.path.name,
                                   "member": member, "table": table, "first_end_utc": raw.time.min(),
                                   "last_end_utc": raw.time.max(), "assets": raw.asset.nunique(), **qc})
            finally:
                if writer is not None:
                    writer.close()
            staged[table] = path
    provenance = dict(farm=source.farm, year=source.year, archive=source.path.name, doi=DOIS[source.farm],
                      bytes=source.path.stat().st_size, sha256=sha256(source.path), members=len(audits),
                      seconds=round(perf_counter() - started, 3))
    return source.farm, staged, audits, provenance


def reconcile_duplicates(samples: pd.DataFrame, channels: tuple[str, ...]):
    """Agreeing values collapse once. A conflict invalidates only the affected channel."""
    keys = ["asset", "time"]
    duplicate = samples.duplicated(keys, keep=False)
    touched = samples.loc[duplicate].groupby(keys, sort=False)[list(channels)]
    low, high = touched.min(), touched.max()
    conflicts = high.sub(low).gt(DUPLICATE_TOLERANCE)
    merged = low.add(high).div(2).mask(conflicts).reset_index()
    unique = pd.concat([samples.loc[~duplicate], merged], ignore_index=True)
    audit = {"raw_aligned_rows": len(samples), "unique_samples": len(unique),
             "duplicate_timestamps": len(merged), "duplicate_rows_removed": len(samples) - len(unique)}
    audit.update({f"{field}_conflict_samples": int(conflicts[field].sum()) for field in channels})
    return unique, audit


def aggregate_hourly(samples: pd.DataFrame, channels: tuple[str, ...]) -> pd.DataFrame:
    samples = samples.assign(time=samples.time.dt.ceil("h"))
    if "I" in channels:
        samples["I"] = samples.I.pow(2)
    grouped = samples.groupby(["asset", "time"], sort=False)[list(channels)]
    counts = grouped.count()
    if grouped.size().gt(SAMPLES_PER_HOUR).any():
        raise ValueError("More than six distinct ten-minute stamps in an hourly bin")
    hourly = grouped.mean().where(counts.eq(SAMPLES_PER_HOUR))
    if "I" in channels:
        hourly["I2_A2"] = hourly.I
        hourly["I"] = np.sqrt(hourly.I2_A2)
    return hourly.join(counts.astype("uint8").add_prefix("n_")).reset_index()


def build_farm(farm: str, sources: list[dict], output: Path):
    tables = {table: tuple(fields.values()) for table, fields in TOWIE_TABLES.items()} if farm == "towie" else {
        "scada": CHANNELS}
    hourly_parts, audits = [], []
    for table, fields in tables.items():
        samples = pd.concat([pd.read_parquet(parts[table]) for parts in sources], ignore_index=True)
        if set(samples.asset.unique()) != set(ASSETS[farm]):
            raise ValueError(f"Unexpected asset inventory for {farm}/{table}: {sorted(samples.asset.unique())}")
        samples, audit = reconcile_duplicates(samples, fields)
        hourly_parts.append(aggregate_hourly(samples, fields))
        audits.append(dict(farm=farm, table=table, **audit))
        del samples
    hourly = reduce(lambda left, right: left.merge(right, on=["asset", "time"], how="outer",
                                                   validate="one_to_one"), hourly_parts)
    stop = pd.Timestamp(END_YEAR[farm] + 1, 1, 1)
    start = pd.Timestamp(FIRST_YEAR, 1, 1)
    hourly = hourly.loc[hourly.time.ge(start) & hourly.time.lt(stop)].sort_values(["asset", "time"])
    for field in CHANNELS:
        count = f"n_{field}"
        hourly[count] = hourly[count].fillna(0).astype("uint8")
        if not hourly[field].notna().equals(hourly[count].eq(SAMPLES_PER_HOUR)):
            raise ValueError(f"Hourly completeness mismatch for {farm}/{field}")
    hourly = hourly[["time", "asset", *CHANNELS, "I2_A2", *(f"n_{col}" for col in CHANNELS)]]
    path = output / "hourly" / f"{farm}.parquet"
    pending = path.with_suffix(".pending")
    hourly.to_parquet(pending, index=False, compression="zstd")
    pending.replace(path)
    counts = {f"complete_{field}_hours": hourly[field].notna() for field in CHANNELS}
    observed = hourly.assign(month=hourly.time.dt.to_period("M"), hours_with_source=True,
                             hours_with_any_valid_sample=hourly[[f"n_{col}" for col in CHANNELS]].gt(0).any(axis=1),
                             complete_all_hours=hourly[list(CHANNELS)].notna().all(axis=1), **counts)
    columns = ["hours_with_source", "hours_with_any_valid_sample", *counts, "complete_all_hours",
               *(f"n_{col}" for col in CHANNELS)]
    index = pd.MultiIndex.from_product([ASSETS[farm], pd.period_range(start, stop - pd.Timedelta(hours=1), freq="M")],
                                      names=["asset", "month"])
    audit = observed.groupby(["asset", "month"])[columns].sum().reindex(index, fill_value=0).reset_index()
    audit = audit.rename(columns={f"n_{field}": f"valid_{field}_samples" for field in CHANNELS})
    audit.insert(0, "farm", farm)
    audit.insert(3, "expected_hours", audit.month.dt.days_in_month * 24)
    print(f"{farm}: {len(hourly):,} source hours, {audit.complete_all_hours.sum():,} complete", flush=True)
    return path, audit, audits


def run(cache: Path, discovered: Path, output: Path, workers: int) -> None:
    started = perf_counter()
    archives = archive_inventory(cache, discovered)
    output = output.resolve()
    (output / "hourly").mkdir(parents=True, exist_ok=True)
    sources, member_audit, provenance = {farm: [] for farm in END_YEAR}, [], []
    # All scratch files belong to this invocation and live under the requested output root.
    with TemporaryDirectory(dir=output, prefix="_raw_uk_") as directory:
        staging = Path(directory).resolve()
        if staging.parent != output:
            raise ValueError(f"Scratch path outside output: {staging}")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = {pool.submit(stage_archive, arc, staging): arc for arc in archives}
            for future in as_completed(jobs):
                farm, staged, audits, source = future.result()
                sources[farm].append(staged)
                member_audit.extend(audits)
                provenance.append(source)
                print(f"Read {farm} {source['archive']} ({source['members']} CSVs, {source['seconds']:.1f} s)",
                      flush=True)
        hourly, availability, duplicates = [], [], []
        for farm, parts in sources.items():
            path, audit, conflicts = build_farm(farm, parts, output)
            hourly.append(path)
            availability.append(audit)
            duplicates.extend(conflicts)
    member_path = output / "scada_member_audit.csv"
    duplicate_path = output / "scada_duplicate_audit.csv"
    availability_path = output / "scada_asset_month_availability.csv"
    write_csv(pd.DataFrame(member_audit).sort_values(["farm", "year", "archive", "member"]), member_path)
    write_csv(pd.DataFrame(duplicates).sort_values(["farm", "table"]), duplicate_path)
    write_csv(pd.concat(availability, ignore_index=True), availability_path)
    write_json({"version": 1, "first_year": FIRST_YEAR, "last_year": END_YEAR, "assets": ASSETS,
                "timestamp": "UTC. Greenbyte is start-stamped (+10 min); Towie end-stamped under archive convention. "
                             "Hourly bins use interval ends in (h-1 hour, h]; label h is UTC.",
                "current": "I2_A2 is the mean square of six ten-minute reported single-phase means "
                           "(Greenbyte L1/U and Towie R). I is sqrt(I2_A2).",
                "samples_per_channel_hour": SAMPLES_PER_HOUR, "range_by_channel": BOUNDS,
                "duplicate_absolute_tolerance_by_channel": DUPLICATE_TOLERANCE,
                "sources": sorted(provenance, key=lambda source: (source["farm"], source["year"], source["archive"])),
                "outputs_sha256": {path.relative_to(output).as_posix(): sha256(path) for path in
                                   [*hourly, member_path, duplicate_path, availability_path]},
                "elapsed_seconds": round(perf_counter() - started, 3)}, output / "scada_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--discovered", type=Path, default=REPO_DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    run(args.cache, args.discovered, args.output, args.workers)
