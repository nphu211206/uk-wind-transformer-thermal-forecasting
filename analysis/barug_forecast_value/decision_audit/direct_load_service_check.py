"""Does a direct HV forecast benefit from an explicit current forecast?

Exploratory comparison on the native 00Z MEPS archive, daily 12Z origins,
24h horizon. Reuse the historical HGB load recipe. All four regressions have
the same fit period, target and estimator. Default to fixed regularization.
With --tune, select a penalty within each training period using forward
validation and save predictions, contrasts and selection logs separately.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from meps_8sites_selection import SITES_8, extract_paths_for_site, fit_predict_hgb_load, model, read_sensors


RESULTS = Path(__file__).resolve().parent / "results"


def select_penalty(x, y, times, horizon=24):
    """Forward 14-origin validation blocks after 20 observations, label-maturity gap."""
    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Expected chronological unique origins")
    penalties = (2., 20., 200., 2000.)
    errors = np.zeros(len(penalties))
    n_valid = 0
    for start in range(21, len(times), 14):
        train = times + pd.Timedelta(hours=horizon) < times[start]
        val = slice(start, min(start + 14, len(times)))
        if train.sum() < 15:
            continue
        for j, penalty in enumerate(penalties):
            forecast = model.ridge(x[train], y[train], penalty)(x[val])
            errors[j] += np.abs(forecast - y[val]).sum()
        n_valid += len(x[val])
    if not n_valid:
        raise ValueError("No matured inner validation block")
    return penalties[int(errors.argmin())]


def prepare_clock(archive, sensors, clock):
    paths = []
    times = None
    for name, *_ in SITES_8:
        group = archive[archive.site == name]
        site_times, temperatures = extract_paths_for_site(group, clock, sensors, 24)
        if times is not None and not times.equals(site_times):
            raise ValueError("Missing paired weather origins")
        times = site_times
        paths.append(temperatures)
    assert len(paths) == 8
    sites = np.stack(paths)
    pos = sensors.index.get_indexer(times)
    assert (pos >= 0).all()
    leads = np.arange(1, 25)
    observed = model.shifted(sensors.A, leads)[pos]
    months = times.to_period("M")
    end = times + pd.Timedelta(hours=24)
    weather = np.zeros_like(observed)
    for month in months.unique():
        past = (end < month.start_time) & model.finite(observed)
        current = months == month
        weights = np.ones(len(sites))
        if past.sum() >= 14:
            weights = 1 / np.maximum(((sites[:, past] - observed[past]) ** 2).mean(axis=(1, 2)), 1e-6)
        weights = weights / sum(weights)
        weather[current] = sum(weight * site[current] for weight, site in zip(weights, sites))

    load = fit_predict_hgb_load(times, pos, sensors, 24, {"weather": weather})
    return times, pos, weather, load


def direct_designs(times, pos, weather, load, sensors, target="HV"):
    leads = np.arange(1, 25)
    actual = sensors[target].to_numpy()[pos + 24]
    hv0 = sensors[target].to_numpy()[pos]
    valid_times = pd.DatetimeIndex((times.to_numpy()[:, None] + leads.astype("timedelta64[h]")).ravel())
    local = np.column_stack([
        sensors.iloc[pos][["A", "I", target, "oil"]].to_numpy(),
        model.shifted(sensors.I, leads - 24)[pos], model.shifted(sensors.I, leads - 168)[pos],
        model.shifted(sensors.A, leads - 24)[pos],
        np.sin(valid_times.hour * 2 * np.pi / 24).to_numpy().reshape(-1, 24),
        np.cos(valid_times.hour * 2 * np.pi / 24).to_numpy().reshape(-1, 24),
        valid_times.dayofweek.to_numpy().reshape(-1, 24),
    ])
    # Even the no-service weather model sees the full weather path and the
    # local inputs used to construct the HGB features.
    direct_weather = np.column_stack([local, weather])
    designs = {"local": local, "weather": direct_weather,
               "weather_history_load": np.column_stack([direct_weather, load["history"]]),
               "weather_informed_load": np.column_stack([direct_weather, load["weather"]])}
    return designs, actual, hv0


def check_clock(archive, sensors, rc2, clock, tune=False):
    times, pos, weather, load = prepare_clock(archive, sensors, clock)
    months = times.to_period("M")
    end = times + pd.Timedelta(hours=24)
    designs, actual, hv0 = direct_designs(times, pos, weather, load, sensors)
    common = model.finite(actual, *designs.values())
    predictions = pd.DataFrame(np.nan, index=times, columns=list(designs))
    selections = []
    for month in months.unique():
        train = common & (end < month.start_time)
        test = common & (months == month)
        if train.sum() < 40 or not test.any():
            continue
        for name, x in designs.items():
            residual = (actual - hv0)[train]
            penalty = select_penalty(x[train], residual, times[train]) if tune else 20.
            selections.append(dict(clock=clock, month=str(month), design=name, penalty=penalty,
                                   n_features=x.shape[1], n_train=int(train.sum()),
                                   latest_training_label=end[train].max(), first_test=times[test].min()))
            fit = model.ridge(x[train], residual, penalty=penalty)
            predictions.loc[test, name] = hv0[test] + fit(x[test])
    losses = predictions.sub(actual, axis=0).abs().dropna()
    physics = rc2[rc2.clock == clock].pivot(index="origin", columns="cell", values="abs_hs")
    reference = rc2[(rc2.clock == clock) & (rc2.cell == "on_on")].set_index("origin")
    losses = losses.loc[losses.index.intersection(physics.dropna().index)]
    np.testing.assert_allclose(reference.loc[losses.index, "actual_hs"],
                               pd.Series(actual, index=times).loc[losses.index], atol=1e-5, rtol=0)
    losses["weather_gain"] = losses.local - losses.weather
    losses["service_gain"] = losses.weather - losses.weather_informed_load
    losses["upgrade_gain"] = losses.weather_history_load - losses.weather_informed_load
    losses["rc2_upgrade_gain"] = physics.off_on - physics.on_on
    losses["gain_difference"] = losses.rc2_upgrade_gain - losses.upgrade_gain
    losses["month"] = losses.index.strftime("%Y-%m")
    by_month = losses.groupby("month").mean()
    print(clock, len(losses), losses.index.min(), losses.index.max())
    print(by_month.mean().round(4).to_string())
    summaries = []
    for contrast in ["weather_gain", "service_gain", "upgrade_gain", "rc2_upgrade_gain", "gain_difference"]:
        interval = model.block_interval(losses.rename_axis("origin").reset_index(), contrast, 7)
        print(contrast, "7-day block interval", interval.round(4))
        summaries.append(dict(clock=clock, contrast=contrast, n=len(losses), gain=by_month[contrast].mean(),
                              lo=interval[0], hi=interval[1]))
    daily = predictions.loc[losses.index].assign(actual=pd.Series(actual,index=times), clock=clock)
    return daily.rename_axis("origin").reset_index(), pd.DataFrame(summaries), pd.DataFrame(selections)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--rc2-file", type=Path, default=RESULTS / "meps_8sites_dual_pathway_errors.csv.gz")
    args = parser.parse_args()
    tune = args.tune
    data = pd.read_csv(RESULTS / "meps_8sites_daily.csv.gz",
                       parse_dates=["origin_utc", "valid_utc"])
    rc2 = pd.read_csv(args.rc2_file, parse_dates=["origin"])
    rc2 = rc2.query("selector == 'causal_inv_mse_ens' and sky == 'anchor' and target == 'HV' and h == 24")
    with threadpool_limits(limits=1):
        sensor_data = read_sensors()
        results = [check_clock(data, sensor_data, rc2, clock_name, tune)
                   for clock_name in ["Europe/Oslo", "Etc/GMT-1", "UTC"]]
        if tune:
            for i, filename in enumerate(["predictions", "contrasts", "penalties"]):
                pd.concat([r[i] for r in results]).to_csv(RESULTS / f"direct_tuned_{filename}.csv", index=False)
