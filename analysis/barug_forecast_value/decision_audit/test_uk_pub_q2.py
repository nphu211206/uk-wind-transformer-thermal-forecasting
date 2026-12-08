"""Causal and structural checks for the publication workflow."""

import numpy as np
import pandas as pd
import pytest
import torch

from build_q2_manuscript import cited_tex, cited_word, tex
from plot_q2_figures import FIGURES
from uk_pub_q2_article import one, supported
from uk_pub_q2_models import CHANNELS, SequenceHead, align_test, fit_mask, forcing, prior_scaling
from uk_pub_q2_provenance import TEMP_FIELD, TIME_FIELD, evaluate_groups, groups_for
from uk_pub_q2_sources import REFERENCES, ascii_text
from uk_pub_q2_stats import dm_calendar, holm, interval_losses, monthly_score, pinball


def test_maturity_source_turbines_and_peak_support():
    d = pd.DataFrame(dict(end_time=pd.to_datetime(["2023-01-01", "2022-12-31", "2022-12-30", "2022-12-29"]),
                          origin=pd.to_datetime(["2022-12-31", "2022-12-30", "2022-12-29", "2022-12-28"]),
                          asset=["other", "hold", "other", "other"], endpoint=[1., 2., 3., 4.],
                          window_max=[11., 12., 13., 14.], past_peak_complete=[True, True, False, True]))
    cutoff = pd.Timestamp("2023-01-01")
    assert fit_mask(d, cutoff, "endpoint", "hold").tolist() == [False, False, True, True]
    assert fit_mask(d, cutoff, "window_max").tolist() == [False, True, False, True]


def test_scaling_uses_only_training_values_and_handles_absent_columns():
    train = np.array([[1., np.nan], [2., np.nan], [3., np.nan]])
    a, b = prior_scaling(train, [[2., np.nan], [4., 3.]])
    c, d = prior_scaling(train, [[2., np.nan], [4000., 999.]])
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b[0], d[0])
    assert a[:, 1].sum() == 0 and np.isfinite(d).all()


def test_sequence_only_uses_named_issued_columns_in_lead_order():
    x = {"endpoint": [999999.], "window_max": [999999.]}
    for i, names in enumerate(CHANNELS):
        x.update({n: [i * 100 + j] for j, n in enumerate(names, 1)})
    path = forcing(pd.DataFrame(x))
    assert path.shape == (1, 3, 24)
    assert path[0, -1].tolist() == list(range(201, 225))
    net = SequenceHead(9)
    assert net(torch.zeros(2, 9), torch.zeros(2, 3, 24)).shape == (2,)


def test_exact_issue_membership_rejects_missing_held_case():
    d = pd.DataFrame(dict(farm=["x", "x"], asset=["1", "2"], origin=pd.to_datetime(["2022-01-01"]*2)))
    assert align_test(d, d.iloc[[1]]).tolist() == [False, True]
    with pytest.raises(ValueError):
        align_test(d, d.iloc[[1]].assign(asset="7"))


def test_float32_sentinel_and_null_duplicate_accounting():
    d = pd.DataFrame({TIME_FIELD: ["2022-01-01 00:00:00"] * 2 + ["2022-01-01 00:10:00"] * 3,
                      TEMP_FIELD: [20., np.nan, float(np.float32(-273.2)), -11., np.nan]})
    a, stamps, trace = groups_for(d, "KEL_01")
    r = evaluate_groups([a])
    assert str(stamps.iloc[0]) == "2022-01-01 00:10:00"
    assert trace["T_invalid_rows"] == 2
    assert r["duplicate_rows_removed"] == 3
    assert r["repeated_timestamps_with_valid_temp_and_nulls"] == 1
    assert r["repeated_timestamps_still_missing_temp"] == 1
    assert r["float32_minus273_2_rows"] == 1


def test_dm_calendar_sign_symmetry_and_holm_missing_values():
    dates = pd.date_range("2021-01-01 12:00", periods=93).delete([1, 4, 5, 31, 33])
    drift = pd.Series(1 + np.sin(np.arange(len(dates))/7), index=dates)
    z, p = dm_calendar(drift, lag=14)
    other, alt = dm_calendar(-drift, lag=14)
    assert z > 0 and p < .05
    assert other == pytest.approx(-z) and alt == pytest.approx(p)
    np.testing.assert_allclose(holm([.03, np.nan, .01, .1]), [.06, np.nan, .03, .1], equal_nan=True)


def test_month_weighting_and_interval_score_identities():
    d = pd.DataFrame(dict(origin=pd.to_datetime(["2022-01-01", "2022-01-02", "2022-02-01", "2022-02-01"])))
    assert monthly_score(d, [0, 0, 6, 4]) == 2.5
    keys = interval_losses(np.array([0., 1., 2.]), np.full(3, .5), np.full(3, 1.5))
    np.testing.assert_array_equal(keys["covered"], [0., 1., 0.])
    np.testing.assert_array_equal(keys["winkler"], [11., 1., 11.])
    np.testing.assert_allclose(keys["winkler"], 20 * (keys["pinball_05"] + keys["pinball_95"]))
    assert pinball([2], [1], .9).item() == pytest.approx(.9)


def test_manuscript_citations_and_exact_row_selection():
    assert len(REFERENCES) == len({r["key"] for r in REFERENCES})
    assert ascii_text("degree " + chr(176) + "C").isascii()
    assert cited_word("Methods <<dm,cqr>>.", dict(dm=2, cqr=4)) == "Methods [2, 4]."
    assert cited_tex("An interval <<cqr>>.") == r"An interval \cite{cqr}."
    assert cited_tex("See [[fig:figure_protocol]].") == r"See Figure~\ref{fig:figure_protocol}."
    assert cited_word("See [[fig:figure_protocol]].", {}, {("fig", "figure_protocol"): 1}) == "See Figure 1."
    assert tex("90%") == r"90\%"
    f = pd.DataFrame({"topic": ["a", "b"], "gain": [1., -1.], "lo14": [.2, -1.3], "lo28": [.1, -1.5],
                      "hi14": [1.5, -.1], "hi28": [1.8, .1]})
    assert one(f, topic="a").gain == 1
    assert supported(f, 1) == 1 and supported(f, -1) == 0
    assert set(FIGURES) == {"figure_protocol", "figure_1_model_families", "figure_2_mechanisms",
                            "figure_3_operations", "figure_hot_episodes", "figure_excursion_utility", "figure_4_held_turbine",
                            "figure_5_cross_asset"}
