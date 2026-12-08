"""Targeted causality and reproduction checks for the editorial extensions."""

import json
import numpy as np
import pandas as pd
import pytest
import torch

from build_q2_manuscript import bib_string, display, latex_authors, tex
from uk_pub_q2_common import KEY
from uk_pub_q2_editor_audit import calibrate_peak, episode_rows, loss_components
from uk_pub_q2_held import dense_forecast, peak_panel, pooled_peak, train_pair
from uk_pub_q2_models import fit_mask
from uk_pub_q2_sources import review_author_names
from uk_pub_q2_submission import author_info, endmatter
from uk_rnd_physics import AIR
from uk_rnd_v3_common import LEGACY_PARAMS, hcols
from uk_rnd_v3_states import CONFIGS


def test_peak_panel_is_exact_intersection():
    base = pd.DataFrame({"farm": ["f"]*3, "asset": ["u"]*3,
                         "origin": pd.date_range("2023-01-01 12:00", periods=3)})
    peaks = base.assign(target=["window_max", "endpoint", "window_max"], actual=[31., 30., 37.])
    selected = peak_panel(peaks, base.iloc[:2])
    assert selected.actual.tolist() == [31.]
    assert selected[KEY].equals(base.iloc[:1][KEY])


def test_source_mask_and_paired_fit_exclude_held_and_unmatured_labels(monkeypatch):
    origin = pd.to_datetime(["2022-01-01", "2022-01-02", "2022-12-31", "2023-01-01", "2022-02-01"])
    frame = pd.DataFrame({"farm": ["f"]*5, "asset": ["source", "held", "source", "held", "source"],
                          "origin": origin, "end_time": origin+pd.Timedelta(days=1),
                          "window_max": [31., 60., 80., 90., 95.],
                          "past_peak_complete": [True, True, True, True, False],
                          "T0": [26.]*5, "W0": [8.]*5})
    cut = pd.Timestamp("2023-01-01")
    fit = fit_mask(frame, cut, "window_max", "held")
    assert fit.tolist() == [True, False, False, False, False]
    arguments = []

    def intercept(family, train, test, response):
        arguments.append((family, train.copy(), test.copy(), response.copy()))
        return np.zeros(len(test))

    monkeypatch.setattr("uk_pub_q2_held.prediction", intercept)
    use = np.array([False, False, False, True, False])
    x = np.arange(10).reshape(5, 2)
    _, folds = train_pair(frame, "window_max", x, np.full(5, 27.), fit, use, "held", cut, ["source"])
    for (_, train, test, response), y in zip(arguments, [5, 4, 5, 4], strict=True):
        assert train.tolist() == [[0, 1]] and test.tolist() == [[6, 7]]
        assert response.tolist() == [y]
    assert all(r["held_labels_fitted"] == 0 and r["latest_fit_end"] < r["cutoff"] for r in folds)


def test_peak_thermal_parameters_are_source_only(monkeypatch):
    d = pd.DataFrame({"farm": ["f"], "origin": [pd.Timestamp("2023-01-01")], "T0": [20.]})
    for c in [*AIR, *hcols("air_local")]:
        d[c] = 10.
    for c in hcols("q_selected"):
        d[c] = 1.
    legacy = pd.DataFrame([["f","source",.92,1.,.08,0.], ["f","held",.10,10.,.01,0.]],
                          columns=["farm", "asset", *LEGACY_PARAMS])
    heat, wind = np.ones((1, 24)), np.full((1, 24), 6.)
    history = np.stack([heat, np.full_like(heat, 10.), wind], axis=-1)
    fan = np.stack([heat*.5, heat*1.5], axis=1)
    calls = []
    config = next(i for i, (_, _, gamma, modes) in enumerate(CONFIGS) if not gamma and modes == 2)

    def fit(_store, period, variant, exclude):
        calls.append((str(period), variant, exclude))
        return config, np.array([3., 1., 4., 6.]), 0.

    monkeypatch.setattr("uk_pub_q2_held.from_stats", fit)
    point, dist = pooled_peak(d, history, wind, heat, fan, {}, legacy, "held")
    legacy.loc[legacy.asset.eq("held"), LEGACY_PARAMS] = 999.
    point2, dist2 = pooled_peak(d, history, wind, heat, fan, {}, legacy, "held")
    np.testing.assert_array_equal(point, point2)
    np.testing.assert_array_equal(dist, dist2)
    assert calls == [("2023Q1", "free_two", "held")]*2
    assert dist.shape == (1, 4) and dist[0, 0] <= dist[0, 1] <= dist[0, 2]


def test_dense_head_repeats_training_without_test_scaling():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 7))
    y = x[:, 2] + x[:, 0]
    first = dense_forecast(x, x[:4], y)
    second = dense_forecast(x, np.vstack([x[:4], np.full((5, 7), 1e7)]), y)
    np.testing.assert_allclose(first, second[:4], atol=1e-6)
    assert np.isfinite(second).all()


def test_loss_decomposition_and_full_episode_dates():
    y = np.array([1., 2., 9.])
    direct, anchored = np.array([1., 3., 5.]), np.array([2., 0., 11.])
    over, under, shift, squared, align = loss_components(y, direct, anchored)
    np.testing.assert_allclose(over+under, abs(anchored-y)-abs(direct-y))
    np.testing.assert_allclose(squared+align, (anchored-y)**2-(direct-y)**2)
    block = pd.DataFrame({"asset": ["a"]*5, "origin": pd.date_range("2024-01-01 12:00", periods=5),
                          "actual": [12, 15, 80, 30, 85], "guard_active": [True, True, False, True, True]})
    best = episode_rows(block, radius=1)
    assert best.actual.tolist() == [80, 30, 85]
    assert best.center_issue.nunique() == 1 and best.center_issue.iloc[0] == block.origin.iloc[3]
    with pytest.raises(ValueError):
        episode_rows(block.iloc[[0, 2, 4]], radius=1)


def test_peak_offsets_use_strictly_matured_labels_and_identical_scoring_keys():
    issue = pd.to_datetime(["2023-01-29", "2023-01-30", "2023-01-31", "2023-02-01"])
    panel = pd.DataFrame(dict(farm="farm", origin=issue, end_time=issue + pd.Timedelta(days=1),
                              actual=[10., 14., 1000., 1000.], equal_mean_point=8., coherent_mean=11.))
    scored, folds = calibrate_peak(panel, min_dates=2)
    assert scored.origin.tolist() == [issue[-1]]
    assert scored.equal_mean_point_adjusted.tolist() == scored.coherent_mean_adjusted.tolist() == [12.]
    assert folds.fit_dates.tolist() == [2]
    assert folds.latest_fit_end.iloc[0] < folds.cutoff.iloc[0] == scored.origin.iloc[0]


def test_author_modes_and_ascii_diacritical_sources(tmp_path):
    path = tmp_path/"authors.json"
    payload = {"review_mode": "single_blind", "funding": "Author-entered text",
               "authors": [{"given": "Test", "family": "Author", "affiliation": "Test lab",
                            "email": "author@example.org", "corresponding": True}]}
    path.write_text(json.dumps(payload), "ascii")
    assert "Test lab" in " ".join(latex_authors(author_info(path)))
    payload["review_mode"] = "double_blind"
    path.write_text(json.dumps(payload), "ascii")
    info = author_info(path)
    assert "Test lab" not in " ".join(latex_authors(info))
    assert "Funding" not in dict(endmatter(info))
    names = review_author_names({"key": "cqr", "author": "Candes, Emmanuel J."})
    assert names["author"] == "Cand\u00e8s, Emmanuel J."
    assert bib_string(names["author"]) == r"Cand{\`e}s, Emmanuel J."
    assert tex("1.2 degC") == r"1.2 \textdegree{}C"
    assert display("1.2 degC") == "1.2 \u00b0C"
