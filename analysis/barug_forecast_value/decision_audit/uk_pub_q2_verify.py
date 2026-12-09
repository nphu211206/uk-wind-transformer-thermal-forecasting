"""Verify immutable sources, paired scores and the exported submission artifacts."""

import argparse
from pathlib import Path
import re
import subprocess
import sys

from docx import Document
from docx.oxml.ns import qn
import fitz
import numpy as np
import pandas as pd
from PIL import Image

from build_q2_manuscript import INTERNAL_VERSION, display
from uk_pub_q2_alarms import alarm_cost_contrasts, alarm_scores, case_panel, coverage_scores
from uk_pub_q2_article import Equation, Figure, Table, article
from uk_pub_q2_common import CASE, FROZEN, KEY, OUTPUT, SOURCE, V2, exact_match, panels, read_json, sha256, verify_baseline, write_json
from uk_pub_q2_editor_audit import diagnose_transfer, operational_examples, peak_bias_controls, persistence_controls
from uk_pub_q2_held import MODELS, peak_panel
from uk_pub_q2_layout import compare_main, main_tables, matrix, witness
from uk_pub_q2_models import FAMILIES, READOUTS, fit_mask
from uk_pub_q2_neural import ARMS as NEURAL_ARMS, FARMS as NEURAL_FARMS, FAMILIES as NEURAL_FAMILIES, scores as neural_scores
from uk_pub_q2_stats import (attach_thresholds, ensemble_scores, external_tables, interval_inputs, interval_scores,
                            mechanism_tables, model_scores)
from uk_pub_q2_supplement import supplement
from uk_pub_q2_submission import DECLARATIONS, RELEASE_URL, ZENODO_URL, author_info
from uk_rnd_v3_transfer import FIT_START
from uk_scada_harmonized import ASSETS


STAGES = ("sources", "provenance", "models", "statistics", "held_extension", "editor_audit", "neural", "alarms", "figures", "manuscript")
ASCII_TYPES = {".py", ".tex", ".bib", ".json", ".txt"}


def artifact_graph(output, standalone=False):
    staging = {}
    audit = output / "audit"
    for stage in STAGES:
        path = audit / (stage + "_manifest.json")
        m = read_json(path)
        assert m["stage"] == stage
        for key, base in [("outputs", output), ("code", SOURCE), ("inputs", Path(".")), ("dependencies", audit)]:
            if standalone and key == "inputs":
                continue
            for name, wanted in m[key].items():
                path_in_stage = base / name
                assert sha256(path_in_stage) == wanted, str(path_in_stage)
                new_code = key == "code" and "_q2_" in path_in_stage.stem
                if (key in {"outputs", "dependencies"} or new_code) and path_in_stage.suffix in {
                    ".csv", ".json", ".py", ".tex", ".bib", ".txt"
                }:
                    assert path_in_stage.read_bytes().isascii(), str(path_in_stage)
        staging[stage] = dict(files=len(m["outputs"]), manifest_sha256=sha256(path))
    return staging


def expect_csv(frame, table):
    dates = [key for key in frame if pd.api.types.is_datetime64_any_dtype(frame[key])]
    compare = pd.read_csv(table, parse_dates=dates)
    pd.testing.assert_frame_equal(compare, frame.reset_index(drop=True), check_dtype=False, atol=1e-9, rtol=0)
    return len(frame)


def check_scores(output):
    t = output / "tables"
    main, transfer = panels()
    predictions = pd.read_parquet(t / "model_predictions.parquet")
    assert set(predictions.family) == {*FAMILIES, "LightGBM", "Nonlinear median ensemble"}
    for (scope, family), rows in predictions.groupby(["scope", "family"]):
        exact_match(main if scope == "within" else transfer, rows, CASE)
        assert np.isfinite(rows[[*READOUTS, "actual"]]).all().all()
        if family == "LightGBM":
            ref = main if scope == "within" else transfer
            for a, b in [("direct", "direct_plain"), ("anchored", "scenario_plain")]:
                exact_match(ref[CASE + [b]].rename(columns={b: a}), rows, CASE, a)
    fits = pd.read_csv(t / "readout_folds_and_timing.csv", parse_dates=["cutoff", "latest_fit_end", "first_issue"])
    assert fits.latest_fit_end.lt(fits.cutoff).all()
    assert fits.first_issue.ge(fits.cutoff).all()
    assert fits.held_labels_fitted.eq(0).all()
    assert fits.fit_seconds.gt(0).all() and fits.predict_ms_per_forecast.gt(0).all()
    targets = fits.groupby(["scope", "family", "branch"]).forecasts.sum()
    for family in FAMILIES:
        for branch in READOUTS:
            assert targets.loc["within", family, branch] == len(main)
            assert targets.loc["transfer", family, branch] == len(transfer)
    thresholds = pd.read_csv(t / "pretest_tail_thresholds.csv", keep_default_na=False)
    paired = attach_thresholds(predictions, thresholds)
    assert len(paired) == len(predictions)
    table, dm = model_scores(paired)
    intervals, interval_pairs = interval_scores(interval_inputs(output, main, thresholds))
    pairs = {"model_family_scores": table, "diebold_mariano_hac": dm,
             "ensemble_contrasts": ensemble_scores(paired), "interval_conditional_scores": intervals,
             "interval_paired_scores": interval_pairs}
    counts = {name: expect_csv(data, t / (name + ".csv")) for name, data in pairs.items()}
    for frame, name in zip(external_tables(), ("barug_meps_robustness", "barug_switching", "edp_phase_boundary")):
        counts[name] = expect_csv(frame, t / (name + ".csv"))
    for frame, name in zip(mechanism_tables(), ("peak_aggregation", "forcing_attribution", "six_hour_ramps")):
        counts[name] = expect_csv(frame, t / (name + ".csv"))
    return dict(exact_temperature_targets=len(main), exact_held_turbine_endpoints=len(transfer),
                number_of_held_turbines=transfer.asset.nunique(), issued_fit_records=len(fits), recomputed_tables=counts)


def check_held(output):
    t = output / "tables"
    main, endpoints = panels()
    peaks = peak_panel(main, endpoints)
    inputs = pd.read_parquet(t / "held_extension_predictions.parquet")
    assert set(zip(inputs.target, inputs.family)) == {(k, m) for k, families in MODELS.items() for m in families}
    assert np.isfinite(inputs[["actual", "direct", "anchored", "raw_anchor"]]).all().all()
    for (target, _), rows in inputs.groupby(["target", "family"]):
        exact_match(endpoints if target == "endpoint" else peaks, rows, CASE)
        assert (rows.end_time - rows.origin).eq(pd.Timedelta(hours=24)).all()
    peak_rows = peaks.merge(endpoints[KEY + ["actual"]], on=KEY, suffixes=("_peak", "_end"), validate="one_to_one")
    assert peak_rows.actual_peak.ge(peak_rows.actual_end).all()
    exact_match(endpoints.rename(columns={"pooled_scenario": "raw_anchor"}), inputs.query("target == 'endpoint'"),
                CASE, "raw_anchor")
    folds = pd.read_csv(t / "held_extension_folds.csv", parse_dates=["cutoff", "latest_fit_end", "first_issue"])
    assert folds.held_labels_fitted.eq(0).all() and folds.fit_and_predict_s.gt(0).all()
    key = ["farm", "held_asset", "target", "family", "cutoff"]
    assert folds.groupby(key).branch.apply(set).map(lambda x: x == set(READOUTS)).all()
    event = inputs.assign(held_asset=inputs.asset, cutoff=inputs.origin.dt.to_period("Y").dt.start_time)
    event = event.groupby(key).origin.agg(["size", "min"])
    labels = pd.read_csv(t / "held_extension_tails.csv", parse_dates=["cutoff"])
    for farm, log in folds.groupby("farm"):
        cols = KEY + ["end_time", "endpoint", "window_max", "past_peak_complete"]
        history = pd.read_parquet(V2 / f"thermal_paths_{farm}.parquet", columns=cols,
                                  filters=[("origin", ">=", FIT_START)])
        for row in log.itertuples(index=False):
            fit = fit_mask(history, row.cutoff, row.target, row.held_asset)
            source = history.loc[fit]
            assert row.latest_fit_end == source.end_time.max() < row.cutoff <= row.first_issue
            assert row.fit_rows == len(source)
            assert set(row.source_assets.split(",")) == set(source.asset)
            assert set(row.thermal_source_assets.split(",")) == set(ASSETS[farm]) - {row.held_asset}
            actual = event.loc[tuple(getattr(row, c) for c in key)]
            assert row.cases == actual["size"] and row.first_issue == actual["min"]
        for row in labels[labels.farm.eq(farm)].itertuples(index=False):
            fit = fit_mask(history, row.cutoff, row.target, row.held_asset)
            y = history.loc[fit, row.target]
            assert len(y) == row.trained_labels
            np.testing.assert_allclose(y.quantile([.9, .95, .9]), [row.p90, row.p95, row.hot_threshold])
    d = attach_thresholds(inputs, labels)
    assert len(d) == len(inputs)
    scores, dm = model_scores(d)
    recomputed = dict(
        held_extension_scores=scores, held_extension_dm=dm,
        penmanshiel_transfer_loss_components=diagnose_transfer(output), hot_episode_forecasts=operational_examples(output))
    counts = {name: expect_csv(frame, t / (name + ".csv")) for name, frame in recomputed.items()}
    return dict(held_maximum_targets=len(peaks), dense_endpoint_targets=len(endpoints),
                eligible_turbines=peaks.asset.nunique(), verified_fit_records=len(folds), derived_tables=counts)


def check_controls(output):
    main, _ = panels()
    bias, folds = peak_bias_controls(main)
    assert folds.latest_fit_end.lt(folds.cutoff).all() and folds.first_issue.ge(folds.cutoff).all()
    assert folds.fit_dates.ge(90).all()
    assert bias.groupby("farm").pairs.nunique().eq(1).all()
    assert bias.query("adjustment == 'No correction'").pairs.sum() == folds.scored_cases.sum()
    tables = {"peak_bias_controls": bias, "peak_bias_calibration_folds": folds,
              "point_persistence_controls": persistence_controls(main)}
    return dict(scored_after_warmup=int(folds.scored_cases.sum()), matured_calibration_folds=len(folds),
                derived_tables={stem: expect_csv(df, output / "tables" / (stem + ".csv"))
                                for stem, df in tables.items()})


def check_neural(output, standalone=False):
    tables = output / "tables"
    d = pd.read_parquet(tables / "neural_ablation_predictions.parquet")
    folds = pd.read_csv(tables / "neural_ablation_folds.csv", parse_dates=["cutoff", "latest_fit_end", "first_issue"])
    assert set(d.farm) == set(NEURAL_FARMS) and set(d.family) == set(NEURAL_FAMILIES)
    assert not d.duplicated(CASE+["family"]).any()
    assert d.uncentered.equals(d.pooled_offset) and np.isfinite(d[list(NEURAL_ARMS)]).all().all()
    for family, file in zip(NEURAL_FAMILIES, ("model_predictions.parquet", "held_extension_predictions.parquet"), strict=True):
        prior = pd.read_parquet(tables/file).query("scope == 'transfer' and target == 'endpoint' and family == @family and farm in @NEURAL_FARMS")
        part = d[d.family.eq(family)].rename(columns={"uncentered": "anchored"})
        for col in ("actual", "direct", "anchored"):
            exact_match(prior, part, CASE, col)
    assert folds.held_labels_fitted.eq(0).all() and folds.latest_fit_end.lt(folds.cutoff).all()
    assert folds.cutoff.le(folds.first_issue).all() and folds.max_anchor_replay_error.le(.0001).all()
    assert not folds.duplicated(["farm", "held_asset", "family", "cutoff"]).any()
    assert folds.seeds.eq("73,101").all() and folds.epochs.eq(14).all()
    assert folds[["low_fit_cases", "middle_fit_cases", "high_fit_cases"]].sum(axis=1).eq(folds.fit_cases).all()
    for farm, sub in folds.groupby("farm"):
        history = None if standalone else pd.read_parquet(V2/f"thermal_paths_{farm}.parquet", columns=KEY+["end_time", "endpoint"], filters=[("origin", ">=", FIT_START)])
        for f in sub.itertuples(index=False):
            assert f.held_asset not in f.source_assets.split(",")
            if history is not None:
                train = history.loc[fit_mask(history, f.cutoff, "endpoint", f.held_asset)]
                assert len(train) == f.fit_cases and train.end_time.max() == f.latest_fit_end
                assert set(train.asset) == set(f.source_assets.split(","))
            held = d[d.asset.eq(f.held_asset) & d.family.eq(f.family) & d.origin.dt.year.eq(f.cutoff.year)]
            assert len(held) == f.scored_cases and held.origin.min() == f.first_issue
            groups = np.searchsorted([f.lower_cut, f.upper_cut], held.raw_anchor-held.issue_temperature, side="right")
            np.testing.assert_allclose(held.applied_source_offset, np.asarray([f.low_offset, f.middle_offset, f.high_offset])[groups], atol=1e-10)
    assert folds.scored_cases.sum() == len(d)
    scored, dm = neural_scores(d)
    np.testing.assert_allclose(scored.added_over+scored.added_under, -scored.gain, atol=1e-10)
    return dict(family_cases=len(d), held_assets=d.asset.nunique(), source_only_folds=len(folds),
                compared=expect_csv(scored, tables/"neural_ablation_scores.csv"),
                dm_tests=expect_csv(dm, tables/"neural_ablation_dm.csv"))


def check_alarms(output, standalone=False):
    tables = output / "tables"
    cases = pd.read_parquet(tables / "excursion_cases.parquet")
    assert not cases.duplicated(CASE).any()
    assert cases.cutoff.le(cases.origin).all() and cases.last_observation_end_utc.le(cases.origin).all()
    assert (cases.end_time-cases.origin).eq(pd.Timedelta(days=1)).all()
    if not standalone:
        pd.testing.assert_frame_equal(cases, case_panel(output), check_dtype=False)
    refs = pd.read_parquet(tables / "model_predictions.parquet").query("scope == 'within' and target == 'endpoint' and family == 'LightGBM'")
    for col in ("actual", "direct", "anchored"):
        exact_match(refs, cases, CASE, col)
    return dict(cases=len(cases), alarm_rows=expect_csv(alarm_scores(cases), tables / "excursion_alarm_scores.csv"),
                interval_rows=expect_csv(coverage_scores(cases), tables / "excursion_interval_strata.csv"),
                cost_contrasts=expect_csv(alarm_cost_contrasts(cases), tables / "excursion_alarm_cost_contrasts.csv"))


def check_layout(output):
    files = output / "manuscript"
    docx = files / "transformer_temperature.docx"
    pdf = files / "transformer_temperature.pdf"
    proof = read_json(output / "audit" / "layout_review.json")
    assert proof["docx_sha256"] == sha256(docx) and proof["pdf_sha256"] == sha256(pdf)
    flags = ("word_all_pages_reviewed", "pdf_all_pages_reviewed", "supplement_word_all_pages_reviewed",
             "supplement_pdf_all_pages_reviewed", "figures_reviewed")
    assert all(proof[flag] for flag in flags)
    for name in ("main.tex", "supplement.tex", "references.bib", "xurl.sty"):
        assert proof["compiled_source_sha256"][name] == sha256(files / "springer" / name)
    word = Document(docx)
    _, structure = article(output)
    expected_tables = sum(isinstance(b, Table) for _, blocks in structure for b in blocks)
    expected_figures = sum(isinstance(b, Figure) for _, blocks in structure for b in blocks)
    expected_equations = sum(isinstance(b, Equation) for _, blocks in structure for b in blocks)
    assert len(word.tables) == expected_tables and len(word.inline_shapes) == expected_figures
    assert len(word.element.xpath(".//m:oMath")) == expected_equations
    assert word.styles["Normal"].paragraph_format.line_spacing == 2.0
    assert word.sections[0]._sectPr.xpath("./w:lnNumType")[0].get(qn("w:restart")) == "continuous"
    assert not word.element.xpath(".//w:tbl//w:shd")
    for k in ("main_pdf", "main_word"):
        checked = proof["checks"][k]
        assert checked["compared_numeric_cells"] > 0 and checked["compared_table_numbers"] > 0
        assert checked["per_table"] == [witness(b.key, matrix(b)) for b in main_tables(output)]
    assert compare_main(pdf, main_tables(output)) == proof["checks"]["main_pdf"]["per_table"]
    word_text = "\n".join(p.text for p in word.paragraphs)
    assert "[[" not in word_text and "<<" not in word_text
    references = next(i for i, p in enumerate(word.paragraphs) if p.text == "References")
    assert all(p.paragraph_format.line_spacing in (None, 2.0) for p in word.paragraphs[references+1:])
    for table, block in zip(word.tables, (b for _, items in structure for b in items if isinstance(b, Table)), strict=True):
        assert "".join(table._tbl.getnext().xpath(".//w:t/text()")) == display(block.note)
        for cells, row in zip(table.rows, (block.columns, *block.rows), strict=True):
            assert tuple(c.text for c in cells.cells) == tuple(map(display, row))
            assert not any(re.search(r"\b\d{1,3}(?:,\d{3})+\b", c.text) for c in cells.cells)
    with fitz.open(pdf) as rendered:
        assert len(rendered) == proof["pdf_pages"]
        txt = "\n".join(page.get_text() for page in rendered)
        assert "Penmanshiel" in txt and "References" in txt
        assert "??" not in txt and "<<" not in txt and "[?]" not in txt and "[?," not in txt and "\ufffd" not in txt
        assert "degC" not in txt and chr(176)+"C" in txt
        assert len(re.findall(r"(?m)^Fig\. ?\d+\s", txt)) == expected_figures
        assert len(re.findall(r"(?m)^Table \d+\s", txt)) == expected_tables
    media = list((output / "figures").glob("*.png"))
    assert len(media) == expected_figures
    for file in media:
        with Image.open(file) as img:
            assert abs(img.info["dpi"][0] - 300) < .02
            assert img.width > 1500
        with fitz.open(file.with_suffix(".pdf")) as figure:
            assert len(figure) == 1 and figure[0].get_drawings()
    source = (files / "springer" / "main.tex").read_text("ascii")
    assert not INTERNAL_VERSION.search(source)
    if (files/"author_metadata.json").is_file() and read_json(output/"audit/manuscript_manifest.json")["design"]["review_mode"] == "single_blind":
        info = author_info(files/"author_metadata.json")
        headings = {p.text for p in word.paragraphs if p.style.name == "Heading 2"}
        assert {name for name, _ in DECLARATIONS} <= headings
        assert all(a["orcid"] in word_text and a["email"] in word_text and a["orcid"] in source for a in info["authors"])
        assert all(url in word_text and f"\\url{{{url}}}" in source for url in (RELEASE_URL, ZENODO_URL))
        shown = " ".join(txt.split())
        for text in ("Electric Power Systems Research 234", "Energies 17(12)", "3538", "3548", "0009-0005-0529-2131"):
            assert text in shown, text
    assert proof["bibtex_log_sha256"] == sha256(output/"audit/bibtex_main.log")
    extra_word, extra_pdf = files / "supplement.docx", files / "supplement.pdf"
    assert proof["supplement_docx_sha256"] == sha256(extra_word)
    assert proof["supplement_pdf_sha256"] == sha256(extra_pdf)
    blocks = supplement(output)
    appendix = Document(extra_word)
    assert len(appendix.tables) == len(blocks)
    for doc_table, block in zip(appendix.tables, blocks, strict=True):
        for cells, row in zip(doc_table.rows, (block.table.columns, *block.table.rows), strict=True):
            assert tuple(c.text for c in cells.cells) == tuple(map(display, row))
    with fitz.open(extra_pdf) as rendered:
        assert len(rendered) == len(blocks)+1 == proof["supplement_pdf_pages"] == proof["supplement_word_pages"]
        for page, block in zip(list(rendered)[1:], blocks, strict=True):
            text = " ".join(page.get_text().split())
            assert " ".join(block.title.split()) in text
            assert "degC" not in text
    for name in ("main", "supplement"):
        log = output / "audit" / f"latex_{name}.log"
        assert proof["latex_log_sha256"][name] == sha256(log)
        trouble = re.search(r"Overfull \\[hv]box|undefined (?:references|citations|control sequence)|"
                            r"(?:Citation|Reference).*undefined", log.read_text(encoding="utf-8", errors="replace"), re.I)
        assert trouble is None, (name, trouble)
    return dict(proof=proof, layout_review_sha256=sha256(output / "audit" / "layout_review.json"),
                native_word_equations=expected_equations, figures=expected_figures, main_tables=expected_tables,
                files={f.relative_to(output).as_posix(): sha256(f) for f in (docx, pdf, extra_word, extra_pdf)})


def run(output):
    immutable = verify_baseline(output)
    stages = artifact_graph(output)
    checks = check_scores(output)
    checks["editorial_extensions"] = check_held(output)
    checks["observation_and_peak_controls"] = check_controls(output)
    checks["source_only_neural_ablation"] = check_neural(output)
    checks["excursion_alarms"] = check_alarms(output)
    layout = check_layout(output)
    suite = sorted(SOURCE.glob("test_*.py")) + sorted((SOURCE.parent / "tests").glob("test_*.py"))
    repo = SOURCE.parents[2]
    tests = subprocess.run([sys.executable, "-m", "pytest", "-q", *map(str, suite)], cwd=repo,
                           capture_output=True, encoding="utf-8", errors="replace", check=False)
    log = output / "audit" / "pytest.log"
    log.write_text(tests.stdout + tests.stderr, encoding="ascii", errors="backslashreplace")
    print(tests.stdout, flush=True)
    tests.check_returncode()
    assert verify_baseline(output) == immutable
    repo_log = output / "audit" / "pytest_repository.log"
    repository = {}
    if repo_log.is_file():
        lines = repo_log.read_text(encoding="utf-8-sig", errors="replace").strip().splitlines()
        assert lines and re.match(r"\d+ (?:passed|failed|errors?)", lines[-1]), "Truncated repository pytest log"
        repository = dict(command="python -m pytest -q", summary=lines[-1], sha256=sha256(repo_log),
                          failure_ids=[line.removeprefix("FAILED ").split(" - ", 1)[0]
                                       for line in lines if line.startswith("FAILED ")])
    files = {file.relative_to(output).as_posix(): sha256(file)
             for name in ("tables", "figures", "manuscript", "audit") for file in (output / name).rglob("*")
             if file.is_file() and not any(part.startswith("_") for part in file.relative_to(output).parts)}
    for file in files:
        path = output/file
        if path.suffix in ASCII_TYPES:
            assert path.read_bytes().isascii(), str(path)
    for path in SOURCE.glob("*q2*.py"):
        assert path.read_bytes().isascii(), str(path)
    write_json(dict(immutable=immutable, stages=stages, results=checks, exports=layout,
                    tests=tests.stdout.strip().splitlines()[-1], test_log_sha256=sha256(log),
                    repository_pytest=repository, package_sha256=dict(sorted(files.items())),
                    test_inputs={p.relative_to(repo).as_posix(): sha256(p) for p in suite},
                    verifier_sha256=sha256(Path(__file__))),
               output / "verification.json")
    print(f"Verified {sum(immutable.values())} locked files and all new publication stages", flush=True)


def standalone_check(output):
    """Check an isolated public checkout without the external archive stages."""
    verification = read_json(output / "verification.json")
    assert verification.get("release_mode") == "standalone"
    for name, digest in verification["package_sha256"].items():
        p = output / name
        assert sha256(p) == digest, name
        if p.suffix in ASCII_TYPES:
            assert p.read_bytes().isascii(), name
    repo = SOURCE.parents[2]
    release_hashes = read_json(repo/"release_files.json")
    for name, digest in release_hashes.items():
        p = repo/name
        assert sha256(p) == digest, name
        if p.suffix in ASCII_TYPES:
            assert p.read_bytes().isascii(), name
    assert verification["stages"] == artifact_graph(output, standalone=True)
    assert verification["exports"] == check_layout(output)
    assert verification["results"]["source_only_neural_ablation"] == check_neural(output, standalone=True)
    assert verification["results"]["excursion_alarms"] == check_alarms(output, standalone=True)
    tables = output/"tables"
    prior = pd.read_csv(tables/"pretest_tail_thresholds.csv", keep_default_na=False)
    frozen = attach_thresholds(pd.read_parquet(tables/"model_predictions.parquet"), prior)
    held_prior = pd.read_csv(tables/"held_extension_tails.csv", keep_default_na=False)
    held = attach_thresholds(pd.read_parquet(tables/"held_extension_predictions.parquet"), held_prior)
    for tag, frame in (("primary", frozen), ("held", held)):
        paired, dm = model_scores(frame)
        score_file, dm_file = (("model_family_scores", "diebold_mariano_hac") if tag == "primary" else
                               ("held_extension_scores", "held_extension_dm"))
        expect_csv(paired, tables/(score_file+".csv"))
        expect_csv(dm, tables/(dm_file+".csv"))
    expect_csv(ensemble_scores(frozen), tables/"ensemble_contrasts.csv")
    print(f"Verified {len(release_hashes)} release files, published tables and layouts from the bundled inputs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--standalone", action="store_true")
    args = parser.parse_args()
    (standalone_check if args.standalone else run)(args.output)
