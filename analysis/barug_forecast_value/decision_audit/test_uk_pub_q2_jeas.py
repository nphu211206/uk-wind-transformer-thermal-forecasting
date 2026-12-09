"""Regression checks for the JEAS analyses, declarations and numeric render audit."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from build_q2_manuscript import bibtex, latex_authors
from uk_pub_q2_alarms import alarm_cost_contrasts, alarm_metrics
from uk_pub_q2_article import Table
from uk_pub_q2_layout import matrix, verify_matrix
from uk_pub_q2_neural import source_offsets
from uk_pub_q2_sources import REFERENCES, checked_bibliography
from uk_pub_q2_submission import ANONYMOUS, DECLARATIONS, Declaration, endmatter


def test_alarm_regret_is_relative_to_perfect_classification():
    event = np.asarray([1, 1, 1, 0, 0, 0, 0], dtype=bool)
    alert = np.asarray([1, 0, 1, 1, 0, 1, 0], dtype=bool)
    s = alarm_metrics(event, alert)
    assert (s["hit"], s["miss"], s["false_alarm"], s["correct_negative"]) == (2, 1, 2, 2)
    assert s["recall"] == 2/3 and s["precision"] == .5 and s["false_alarm_rate"] == .5
    assert s["f1"] == 4/7 and s["csi"] == .4
    assert s["regret_2"] == 400/7 and s["regret_5"] == 100 and s["regret_10"] == 1200/7


def test_paired_alarm_cost_contrasts_keep_equal_case_weights():
    cases = pd.DataFrame({
        "farm": "site", "origin": pd.to_datetime(["2023-01-01"] * 3 + ["2023-02-01"]),
        "p90": .5, "p95": .5, "actual": [0, 0, 0, 1],
        "raw_upper": [0, 0, 0, 0], "scenario_risk_upper": [1, 1, 1, 1], "scenario_guard_upper": 0,
    })
    scores = alarm_cost_contrasts(cases).query("threshold == 'P95' and miss_cost == 5").set_index("policy")
    risk = scores.loc["Risk-group CQR"]
    assert risk.difference == -50 and risk.pairs == 4 and risk.issue_days == 2
    assert risk.blocks14 == risk.blocks28 == 2
    assert risk.lo14 == risk.lo28 == -500 and risk.hi14 == risk.hi28 == 100
    guard = scores.loc["Scenario upper-tail guard"]
    assert guard.difference == guard.lo14 == guard.hi14 == guard.lo28 == guard.hi28 == 0


def test_conditional_anchor_offset_ignores_target_queries():
    a, pooled, cuts, offsets, counts = source_offsets(np.arange(9), np.arange(9)*2, [-1, 5, 1000])
    np.testing.assert_allclose(a, [2., 8., 14.])
    np.testing.assert_allclose(offsets, [2., 8., 14.])
    np.testing.assert_array_equal(counts, [3, 3, 3])
    assert pooled == 8 and 2 < cuts[0] < 3 and 5 < cuts[1] < 6


def test_numeric_witness_checks_cell_location_as_well_as_value():
    block = Table("caption", ("Policy", "Mean", "Gap"), (("A", "10", "-1.05"), ("B", "11", "-1.05")), key="alarm")
    values = matrix(block)
    assert verify_matrix(block, values, 1)["compared_numeric_cells"] == 4
    values[1][1], values[2][1] = values[2][1], values[1][1]
    with pytest.raises(ValueError, match="row 2 col 2"):
        verify_matrix(block, values, 1)


def test_journal_metadata_and_named_declarations():
    selected = {"hartmann", "switching", "jia", "hu", "cqr"}
    data = [r for r in REFERENCES if r["key"] in selected]
    refs = checked_bibliography([dict(r, url="https://doi.org/"+r["locator"]) for r in data])
    b = bibtex(refs)
    assert all(f"@article{{{key}," in b for key in selected - {"cqr"})
    assert "@inproceedings{cqr," in b and "pages = {3538--3548}" in b and "booktitle = " in b
    assert "volume = {234}" in b and "number = {12}" in b and "number = {21}" in b
    named = dict(review_mode="single_blind", authors=[dict(given="Given", family="Family", affiliation="Institute",
                                                            orcid="0009-0005-0529-2131", display_name="Family Given")])
    assert "authororcid{0009-0005-0529-2131}" in " ".join(latex_authors(named))
    assert dict(endmatter(named))["Declarations"][0] == Declaration(DECLARATIONS[0][0], "Author statement pending for the submission copy.")
    assert "Declarations" not in dict(endmatter(ANONYMOUS))
