"""Shared provenance, exact panels, and thermal replay for the UK v3 study."""

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from uk_multiyear_eval import model as legacy_model
from uk_rnd_diagnostics import thermal_path
from uk_rnd_physics import AIR, reindex_asset
from uk_rnd_v2_common import (KEY, LEADS, OUTPUT as V2, REBUILT, TARGETS, V1, hcols,
                              put_parquet, read_json, sha256, write_csv, write_json)
from uk_rnd_v2_thermal import forecast_path
from uk_scada_harmonized import END_YEAR


OUTPUT = V2.with_name("uk_rnd_v3")
SCORES = ["reference", "candidate", "gain", "lo14", "hi14", "lo28", "hi28"]
CASE = [*KEY, "target"]
THERMAL_PARAMS = ["b0", "ambient_gain", "heat_fast", "heat_slow"]
LEGACY_PARAMS = ["rho", "intercept", "ambient", "heat_per_1000_A2"]
BASELINES = {p.name: p for p in (REBUILT, V1, V2)}


def snapshot(output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "baseline_snapshot.json"
    if not path.exists():
        extensions = {".json", ".csv", ".parquet", ".npz", ".gz"}
        write_json(dict(
            version=1,
            roots={folder: {file.relative_to(root).as_posix(): sha256(file)
                            for file in sorted(root.rglob("*"))
                            if file.is_file() and file.suffix in extensions}
                   for folder, root in BASELINES.items()},
        ), path)
    return path


def record_stage(output, stage, files, code, dependencies, design, inputs=()):
    source = Path(__file__).resolve().parent
    paths = sorted({Path(file).relative_to(output).as_posix() for file in files})
    declared = sorted({Path(__file__).name, *(Path(name).name for name in code)})
    write_json(dict(
        version=1,
        stage=stage,
        design=design,
        software={name: version(name) for name in
                  ("lightgbm", "numba", "numpy", "pandas", "scipy", "scikit-learn", "pyarrow")},
        code_sha256={name: sha256(source / name) for name in declared},
        dependencies_sha256={name: sha256(output / name) for name in
                             ("baseline_snapshot.json", *(f"{dep}_manifest.json" for dep in dependencies))},
        input_sha256={str(file.resolve()): sha256(file) for file in inputs},
        output_sha256={name: sha256(output / name) for name in paths},
    ), output / f"{stage}_manifest.json")


def save_table(frame, path):
    if path.suffix == ".parquet":
        put_parquet(frame, path)
    else:
        write_csv(frame, path)
    return path


def exact_match(expected, observed, keys, label="actual"):
    cols = [*keys, label] if label else keys
    joined = expected[cols].merge(observed[cols], on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError(f"Paired keys differ: {joined._merge.value_counts().to_dict()}")
    if label:
        np.testing.assert_allclose(joined[label + "_x"], joined[label + "_y"], atol=1e-9, rtol=0)
    return len(joined)


def common_panel():
    data = pd.read_parquet(V2 / "readout_daily.parquet", filters=[("common", "=", True)])
    expected = pd.read_parquet(V1 / "readout_daily.parquet", columns=[*CASE, "actual"],
                               filters=[("delay_min", "=", 0), ("latency_common", "=", True)])
    exact_match(expected, data, CASE)
    return data


def array(data, field):
    return data[hcols(field)].to_numpy(dtype=float)


class ThermalReplay:
    """Rerun the frozen v2 thermal fits with explicit forcing streams."""

    def __init__(self, data, farm):
        self.data = data
        self.farm = farm
        self.air = data[AIR].to_numpy(dtype=float)
        self.local_air = array(data, "air_local")
        self.wind = array(data, "w_cal")
        self.heat = array(data, "q_selected")
        self.initial = data.T0.to_numpy()
        self.heat0 = data.I0_sq.to_numpy() / 1e6
        self.wind0 = data.W0.to_numpy()
        self.labels = data.origin.dt.to_period("Q")
        self.coeff = pd.read_csv(REBUILT / "rc_2021_coefficients.csv").set_index(["farm", "asset"])[LEGACY_PARAMS]
        fits = pd.read_csv(V2 / "physics_fits.csv", parse_dates=["fit_cutoff_utc"])
        self.fits = fits.loc[fits.farm.eq(farm)].set_index(["asset", "fit_cutoff_utc", "parameter_type"])
        self.past = {}

    def legacy(self, asset, cutoff):
        if cutoff.year >= 2022:
            return self.coeff.loc[(self.farm, asset)].to_numpy()
        key = (asset, cutoff)
        if key not in self.past:
            raw = pd.read_parquet(V1 / f"scada_{self.farm}_delay0.parquet",
                                  columns=["time", "T", "A", "Q1", "wind"], filters=[("asset", "=", asset)])
            h = reindex_asset(raw, pd.Timestamp(END_YEAR[self.farm] + 1, 1, 1))
            h["I"] = np.sqrt(h.Q1)
            self.past[key] = legacy_model.physical_fit(h, "T", cutoff)
        return self.past[key]

    def jobs(self, target, kind=None):
        name = kind if kind else self.data[f"anchor_choice_{target}"].to_numpy()
        table = pd.DataFrame(dict(asset=self.data.asset, period=self.labels, kind=name))
        return table.groupby(["asset", "period", "kind"], sort=False).indices

    def path(self, target, heat=None, wind=None, air=None, kind=None):
        heat = self.heat if heat is None else np.asarray(heat, dtype=float)
        wind = self.wind if wind is None else np.asarray(wind, dtype=float)
        n, draws = len(self.data), (heat.shape[1] if heat.ndim == 3 else 1)
        wide = (n, draws, len(LEADS))
        values = np.empty(wide)
        for (asset, period, variant), at in self.jobs(target, kind).items():
            lead = self.air if variant == "legacy" else self.local_air
            if air is not None:
                lead = air
            h = heat[at].reshape(-1, len(LEADS))
            a = np.repeat(lead[at], draws, axis=0) if lead.ndim == 2 else lead[at].reshape(h.shape)
            init = np.repeat(self.initial[at], draws)
            if variant == "legacy":
                t = thermal_path(self.legacy(asset, period.start_time), init, a, h * 1e6)
            else:
                fit = self.fits.loc[(asset, period.start_time, variant)]
                w = np.repeat(wind[at], draws, axis=0) if wind.ndim == 2 else wind[at].reshape(h.shape)
                t = forecast_path(int(fit.config), fit[THERMAL_PARAMS].to_numpy(dtype=float), init,
                                  np.repeat(self.heat0[at], draws), np.repeat(self.wind0[at], draws), a, w, h)
            values[at] = t.reshape(-1, draws, len(LEADS))
        return values if heat.ndim == 3 else values[:, 0]
