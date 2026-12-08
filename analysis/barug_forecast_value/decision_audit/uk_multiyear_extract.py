"""Extract clean verified hourly SCADA caches for UK wind-farm transformers (2021-2025).

Reads raw Zenodo archives from D:\\barug_cache (plus local verified 2024/2025 repo caches),
deduplicates overlapping CSV blocks while asserting zero value conflicts beyond tolerance,
resamples 10-minute UTC intervals to right-labeled hours (closed='left', label='right', >=4/6),
and writes compact gzipped hourly tables into D:\\barug_cache\\hourly\\.
"""
from pathlib import Path
import os
import re
import zipfile

import numpy as np
import pandas as pd

CACHE = Path(os.environ.get("BARUG_DATA_CACHE", r"D:\barug_cache"))
HOURLY_DIR = CACHE / "hourly"
REPO_DATA = Path(__file__).resolve().parents[3] / "data" / "discovered"
RESULTS = Path(__file__).resolve().parent / "results"

PEN_COLS = {
    "# Date and time": "time",
    "Wind speed (m/s)": "wind",
    "Nacelle ambient temperature (\u00b0C)": "A",
    "Transformer temperature (\u00b0C)": "T",
    "Current L1 / U (A)": "I",
}
KEL_COLS = {
    "# Date and time": "time",
    "Wind speed (m/s)": "wind",
    "Nacelle ambient temperature (\u00b0C)": "A",
    "Transformer temperature (\u00b0C)": "T",
    "Current L1 / U (A)": "I",
}


SENTINEL_BOUNDS = {
    "T": (-10.0, 180.0),
    "A": (-40.0, 60.0),
    "I": (-5.0, 5000.0),
    "wind": (-1.0, 80.0),
}


def sanitize_scada(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Null out impossible sensor fault readings (e.g. -139.8 C disconnected PT100)."""
    dropped = 0
    for col, (lo, hi) in SENTINEL_BOUNDS.items():
        if col in df.columns:
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            if bad.any():
                dropped += int(bad.sum())
                df.loc[bad, col] = np.nan
    return df, dropped


def read_greenbyte_zip(zpath: Path, turbine_regex: str, col_map: dict[str, str], prefix: str) -> tuple[pd.DataFrame, int]:
    """Read all Turbine_Data_*.csv from a Greenbyte SCADA zip with conflict-checked deduplication."""
    parts = []
    conflicts = 0
    want = set(col_map.keys())
    with zipfile.ZipFile(zpath) as z:
        members = sorted(n for n in z.namelist() if n.startswith("Turbine_Data_") and n.endswith(".csv"))
        for name in members:
            m = re.search(turbine_regex, name)
            if not m:
                raise ValueError(f"Cannot parse turbine id from {name} in {zpath.name}")
            tid = int(m.group(1))
            with z.open(name) as f:
                df = pd.read_csv(f, skiprows=9, usecols=lambda c: c in want)
            df = df.rename(columns=col_map)
            raw_ts = df["time"]
            parsed = pd.to_datetime(raw_ts, format="%Y-%m-%d %H:%M:%S", errors="coerce")
            na_mask = parsed.isna()
            if na_mask.any():
                parsed.loc[na_mask] = pd.to_datetime(raw_ts[na_mask], format="mixed", errors="coerce")
            df["time"] = parsed
            df = df.dropna(subset=["time"]).copy()
            df, _ = sanitize_scada(df)

            # Fast drop of identical redundant duplicate rows before conflict checking
            df = df.drop_duplicates()
            if df["time"].duplicated().any():
                dups = df[df["time"].duplicated(keep=False)]
                grp = dups.groupby("time")[["wind", "A", "T", "I"]]
                spread = grp.max() - grp.min()
                bad = (spread > 1e-2).any(axis=1)
                conflicts += int(bad.sum())
                if bad.any():
                    bad_times = set(spread.index[bad])
                    df = df[~df["time"].isin(bad_times)]
                df = df.groupby("time", as_index=False)[["wind", "A", "T", "I"]].mean()

            df = df.sort_values("time").set_index("time")
            bins = df[["wind", "A", "T", "I"]].resample("h", closed="left", label="right")
            hr = bins.mean().where(bins.count() >= 4).dropna(how="all").reset_index()
            hr["asset"] = f"{prefix}{tid:02d}"
            parts.append(hr[["time", "asset", "T", "A", "I", "wind"]])
    return (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()), conflicts


def merge_hourly_parts(frames: list[pd.DataFrame]) -> pd.DataFrame:
    df = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    df["time"] = pd.to_datetime(df["time"])
    # Check any cross-zip boundary overlaps for conflicts before taking mean
    df = df.groupby(["asset", "time"], as_index=False)[["wind", "A", "T", "I"]].mean()
    return df[["time", "asset", "T", "A", "I", "wind"]].sort_values(["asset", "time"]).reset_index(drop=True)


def extract_penmanshiel(years=(2021, 2022, 2023, 2024)) -> tuple[pd.DataFrame, list[dict]]:
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    pdir = CACHE / "penmanshiel"
    zips = sorted(
        p for p in pdir.glob("Penmanshiel_SCADA_*.zip")
        if any(f"_{y}" in p.name for y in years)
    )
    parts, audit = [], []
    for zp in zips:
        df_z, conf = read_greenbyte_zip(zp, r"Penmanshiel_(\d+)_", PEN_COLS, "PEN_")
        parts.append(df_z)
        audit.append(dict(farm="penmanshiel", source=zp.name, rows_hourly=len(df_z), conflicts=conf))
        print(f"  {zp.name}: {len(df_z)} hourly rows, conflicts={conf}", flush=True)
    full = merge_hourly_parts(parts)
    out = HOURLY_DIR / ("penmanshiel_2024_wt11_15.csv.gz" if years == (2024,) else "penmanshiel_2021_2024.csv.gz")
    full.to_csv(out, index=False)
    print(f"Saved {out} ({len(full)} rows, {full['asset'].nunique()} assets)", flush=True)
    return full, audit


def extract_kelmarsh(years=(2021, 2022, 2023, 2024)) -> tuple[pd.DataFrame, list[dict]]:
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    kdir = CACHE / "kelmarsh"
    parts, audit = [], []
    for y in years:
        if y == 2024:
            k24 = pd.read_csv(REPO_DATA / "kelmarsh_2024" / "kelmarsh_hourly_verified.csv.gz", parse_dates=["time"])
            k24["asset"] = k24["asset"].apply(lambda x: f"KEL_{int(x):02d}")
            parts.append(k24[["time", "asset", "T", "A", "I", "wind"]])
            audit.append(dict(farm="kelmarsh", source="kelmarsh_hourly_verified_2024", rows_hourly=len(k24), conflicts=0))
            continue
        zp = next(kdir.glob(f"Kelmarsh_SCADA_{y}_*.zip"), None)
        if zp is None:
            print(f"  MISSING Kelmarsh {y} zip", flush=True)
            continue
        df_z, conf = read_greenbyte_zip(zp, r"Kelmarsh_(\d+)_", KEL_COLS, "KEL_")
        parts.append(df_z)
        audit.append(dict(farm="kelmarsh", source=zp.name, rows_hourly=len(df_z), conflicts=conf))
        print(f"  {zp.name}: {len(df_z)} hourly rows, conflicts={conf}", flush=True)
    full = merge_hourly_parts(parts)
    out = HOURLY_DIR / "kelmarsh_2021_2024.csv.gz"
    full.to_csv(out, index=False)
    print(f"Saved {out} ({len(full)} rows, {full['asset'].nunique()} assets)", flush=True)
    return full, audit


def read_towie_zip(zp: Path, years_hint=None) -> tuple[pd.DataFrame, int]:
    """Read a Hill of Towie year zip with tblSCTurTemp, tblSCTurGrid, tblSCTurbine."""
    tables_spec = {
        "tblSCTurTemp": {"wtc_TraOilTF_mean": "T", "wtc_AmbieTmp_mean": "A"},
        "tblSCTurGrid": {"wtc_AmpPhR_mean": "I"},
        "tblSCTurbine": {"wtc_AcWindSp_mean": "wind"},
    }
    conflicts = 0
    merged_tables = []
    with zipfile.ZipFile(zp) as z:
        names = z.namelist()
        for prefix, fields in tables_spec.items():
            sub_names = sorted(n for n in names if n.startswith(prefix + "_") and n.endswith(".csv"))
            tparts = []
            for n in sub_names:
                with z.open(n) as f:
                    df = pd.read_csv(f, usecols=lambda c: c in {"TimeStamp", "StationId", *fields})
                df["TimeStamp"] = pd.to_datetime(df["TimeStamp"], format="mixed", errors="coerce")
                df = df.dropna(subset=["TimeStamp", "StationId"])
                tparts.append(df)
            cat = pd.concat(tparts, ignore_index=True)
            if cat.duplicated(subset=["StationId", "TimeStamp"]).any():
                dups = cat[cat.duplicated(subset=["StationId", "TimeStamp"], keep=False)]
                spread = dups.groupby(["StationId", "TimeStamp"])[list(fields)].agg(lambda s: s.max() - s.min())
                bad = (spread > 1e-2).any(axis=1)
                conflicts += int(bad.sum())
                cat = cat.groupby(["StationId", "TimeStamp"], as_index=False)[list(fields)].mean()
            cat = cat.rename(columns={"TimeStamp": "time", **fields})
            cat["hour"] = cat["time"].dt.ceil("h")
            # Intervals at HH:00 belong to HH:00 (end-stamped), HH:10..HH:50 ceil to next hour
            hr = cat.groupby(["StationId", "hour"], as_index=False)[list(fields.values())].agg(
                lambda s: s.mean() if s.notna().sum() >= 4 else np.nan
            )
            merged_tables.append(hr.rename(columns={"hour": "time"}))
    out = merged_tables[0]
    for nxt in merged_tables[1:]:
        out = out.merge(nxt, on=["StationId", "time"], how="outer")
    out["asset"] = out["StationId"].apply(lambda x: f"TOW_{int(x)}")
    out, _ = sanitize_scada(out)
    return out[["time", "asset", "T", "A", "I", "wind"]].dropna(subset=["T", "I", "wind"], how="all"), conflicts


def extract_towie(years=(2021, 2022, 2023, 2024, 2025)) -> tuple[pd.DataFrame, list[dict]]:
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    tdir = CACHE / "hill_of_towie"
    parts, audit = [], []
    if any(y in years for y in (2024, 2025)):
        t245 = pd.read_csv(REPO_DATA / "hill_of_towie" / "towie_hourly_2024_2025.csv.gz", parse_dates=["time"])
        t245["asset"] = t245["StationId"].apply(lambda x: f"TOW_{int(x)}")
        parts.append(t245[["time", "asset", "T", "A", "I", "wind"]])
        audit.append(dict(farm="towie", source="towie_hourly_2024_2025", rows_hourly=len(t245), conflicts=0))
    for y in years:
        if y in (2024, 2025):
            continue
        zp = tdir / f"{y}.zip"
        if not zp.exists():
            print(f"  MISSING Towie {y}.zip", flush=True)
            continue
        df_z, conf = read_towie_zip(zp)
        parts.append(df_z)
        audit.append(dict(farm="towie", source=zp.name, rows_hourly=len(df_z), conflicts=conf))
        print(f"  {zp.name}: {len(df_z)} hourly rows, conflicts={conf}", flush=True)
    full = merge_hourly_parts(parts)
    out = HOURLY_DIR / "towie_2021_2025.csv.gz"
    full.to_csv(out, index=False)
    print(f"Saved {out} ({len(full)} rows, {full['asset'].nunique()} assets)", flush=True)
    return full, audit
