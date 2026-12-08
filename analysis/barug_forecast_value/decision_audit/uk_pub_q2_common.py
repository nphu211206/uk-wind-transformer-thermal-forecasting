"""Immutable inputs and provenance for the UK publication experiments."""

from importlib.metadata import version
from pathlib import Path
import platform
import sys

import pandas as pd

from uk_rnd_v3_common import (BASELINES, CASE, KEY, OUTPUT as FROZEN, REBUILT, V2, exact_match,
                              read_json, save_table, sha256, write_json)


OUTPUT = FROZEN.with_name("uk_pub_q2")
SOURCE = Path(__file__).resolve().parent
BASE = {**BASELINES, FROZEN.name: FROZEN}
LIBRARIES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "torch", "pyarrow",
             "matplotlib", "python-docx", "pytest")
LABELS = {"kelmarsh": "Kelmarsh", "penmanshiel": "Penmanshiel", "towie": "Hill of Towie",
          "endpoint": "Hour 24", "window_max": "24 h maximum", "within": "Within farm",
          "transfer": "Held turbine"}


def fingerprint():
    formats = {".json", ".csv", ".parquet", ".npz", ".gz"}
    return {tag: {file.relative_to(root).as_posix(): sha256(file)
                   for file in sorted(root.rglob("*")) if file.is_file() and file.suffix in formats}
            for tag, root in BASE.items()}


def init(output):
    output.mkdir(parents=True, exist_ok=True)
    for sub in ("tables", "figures", "manuscript", "audit"):
        (output / sub).mkdir(exist_ok=True)
    path = output / "audit" / "baseline_inventory.json"
    if not path.exists():
        write_json(dict(roots=fingerprint(), python=sys.executable, version=platform.python_version(),
                        environment={package: version(package) for package in LIBRARIES},
                        os=platform.platform(), processor=platform.processor()), path)
    return path


def verify_baseline(output):
    recorded = read_json(output / "audit" / "baseline_inventory.json")["roots"]
    actual = fingerprint()
    if actual != recorded:
        raise ValueError("The locked empirical inputs differ from their starting hashes")
    return {name: len(files) for name, files in actual.items()}


def record(output, stage, paths, code, parents=(), design=None, inputs=()):
    audit = output / "audit"
    write_json(dict(
        stage=stage,
        outputs={Path(p).relative_to(output).as_posix(): sha256(p) for p in sorted(set(paths))},
        code={name: sha256(SOURCE / name) for name in sorted(set([Path(__file__).name, *code]))},
        inputs={str(Path(p).resolve()): sha256(p) for p in sorted(set(inputs))},
        dependencies={name: sha256(audit / name) for name in
                      ("baseline_inventory.json", *(p + "_manifest.json" for p in parents))},
        design=design or {},
    ), audit / f"{stage}_manifest.json")


def panels():
    main = pd.read_parquet(FROZEN / "point_daily.parquet")
    transfer = pd.read_parquet(FROZEN / "transfer_daily.parquet").assign(target="endpoint")
    v3 = read_json(FROZEN / "verification.json")["matching"]
    if (len(main), len(transfer)) != (v3["common_cases"], v3["transfer_cases"]):
        raise ValueError("The study panels disagree with the locked verification record")
    for data in (main, transfer):
        if data.duplicated(CASE).any() or data.origin.dt.hour.ne(12).any():
            raise ValueError("Ambiguous issue-time cases")
    return main, transfer


def table(output, name, frame):
    return save_table(frame, output / "tables" / name)
