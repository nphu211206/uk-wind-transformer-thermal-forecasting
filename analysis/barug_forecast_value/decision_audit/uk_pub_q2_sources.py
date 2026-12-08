"""Record the literature, DOI checks and fee-route evidence with explicit source limits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from html import unescape
import json
import os
from pathlib import Path
import re
import unicodedata
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

from uk_pub_q2_common import OUTPUT, init, read_json, record, sha256, write_json


LIBRARY = Path(os.environ.get("JEAS_BENCHMARK_DIR", "literature/benchmark_papers"))

NON_JOURNAL = {"park", "wang", "hadzhamolla", "angus", "ramadani", "zhu", "kelmarsh_data", "penmanshiel_data",
               "towie_data", "barug_data", "edp_data", "nwp", "meps"}
METADATA_FIXES = {
    "hartmann": dict(volume="234", pages="110527", metadata_evidence="Crossref 10.1016/j.epsr.2024.110527"),
    "switching": dict(volume="17", issue="12", pages="2898", metadata_evidence="Crossref 10.3390/en17122898"),
    "jia": dict(volume="33", issue="2", pages="127--144", metadata_evidence="Crossref 10.55730/1300-0632.4118"),
    "hu": dict(volume="26", issue="21", pages="6672", metadata_evidence="Crossref 10.3390/s26216672 and local publisher full text"),
    "cqr": dict(volume="32", pages="3538--3548", booktitle="Advances in Neural Information Processing Systems",
                url="https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html",
                metadata_evidence="NeurIPS proceedings record for Conformalized Quantile Regression"),
}
RELATED_STUDIES = [
    ["tembo", "Tembo et al. (2026)", "Top oil, one transformer", "Observed station weather, short-term forecasts",
     "Within one asset", "Raw quantiles", "190 days of telemetry"],
    ["wang", "Wang et al. (2026)", "Top oil, two ONAN transformers", "Measured ambient, 15 min",
     "Two asset datasets", "Not reported in audit", "Loading-guide and equipment inputs"],
    ["hadzhamolla", "Hadzhamolla et al. (2026)", "Temperature, 15 transformers", "Load and ambient inputs, multiple horizons",
     "Fitted per asset", "Not reported in audit", "Limited history can destabilize the Neural ODE"],
    ["angus", "Angus et al. (2026)", "Thermal rating, 644 LV transformers", "Retrospective site temperatures, day ahead",
     "Clustered fleet evaluation", "LightGBM quantiles", "Temperature errors studied by perturbation"],
    ["hartmann", "Hartmann et al. (2024)", "Wind power and substation transformer", "Weather vintage and horizon unverified",
     "No holdout established in audit", "Not established in audit", "Substation loading and wind power"],
    ["benabdesselam", "Benabdesselam et al. (2026)", "Thermal anomaly, 207 wind turbines", "SCADA, early warning up to months",
     "Twenty farms, split unverified", "Conformal prediction", "Shutdown-related exceedances, abstract evidence"],
]


def checked_bibliography(refs):
    repaired = []
    for ref in refs:
        key = ref["key"]
        kind = "inproceedings" if key == "cqr" else "misc" if key in NON_JOURNAL else "article"
        item = dict(ref, entry_type=kind, **{})
        item.update(METADATA_FIXES.get(key, {}))
        if key in METADATA_FIXES:
            item.pop("registry_status", None)
        if key == "cqr":
            item.pop("doi", None)
        repaired.append(item)
    return repaired


def refresh_bibliography(output):
    path = output / "audit" / "literature_audit.json"
    audit = read_json(path)
    audit.update(references=checked_bibliography(audit["references"]), related_studies=RELATED_STUDIES)
    write_json(audit, path)
    manifest = read_json(output / "audit" / "sources_manifest.json")
    record(output, "sources", [path, output / "audit/venue_audit.json"], [Path(__file__).name],
           inputs=[Path(p) for p in manifest["inputs"]], design=manifest["design"])


def citation(key, year, author, title, venue, locator, text="", evidence="", pages=""):
    return dict(key=key, year=year, author=author, title=title, venue=venue,
                locator=locator, text=text, evidence=evidence, pages=pages)


REFERENCES = [
    citation("park", 2026, "Park, Adam and Yin, Luke and Lee, Cooper and Wong, Andrew and Choi, Yoo",
             "Structural defects in the Kelmarsh open SCADA dataset: a provenance audit with file reconstruction and downstream consequences",
             "Wind Energy Science Discussions", "10.5194/wes-2026-166", "park_2026_kelmarsh_wes.txt",
             "Sect. 3 and Table 6 distinguish segment layout, duplicate recovery, and float32 sentinels. Reviewed as a discussion preprint."),
    citation("tembo", 2026, "Tembo, Francis and Bragone, Federica and Laneryd, Tor and Barreau, Matthieu and Morozovska, Kateryna",
             "Data-driven vs traditional approaches to power transformers top-oil temperature estimation",
             "Results in Engineering", "10.1016/j.rineng.2026.110645", "tembo_2025_topoil_arxiv.txt",
             "Sec. 3 and Sec. 4.2 of arXiv:2501.16831 use one transformer, 190 days, station weather and raw quantile intervals. Comparison is about study design.", "110645"),
    citation("wang", 2026, "Wang, Chengjie and Fan, Xiaozhou and Liu, Bowen and Liu, Yidi and Xue, Bowen",
             "Physics-Guided Top-Oil Temperature Prediction for Operational Thermal-State Assessment of Oil-Immersed Power Transformers",
             "Research Square preprint", "10.21203/rs.3.rs-10835464/v1", "tir_mstla_2026_topoil.txt",
             "Sec. 2.3 and Sec. 3.2 use two ONAN assets, 15 min forecasts and IEEE/IEC, LSTM, Transformer and PINN controls."),
    citation("hadzhamolla", 2026, "Hadzhamolla, Berk and Stasik, Alexander Johannes and Riemer-Sorensen, Signe",
             "Virtual Temperature Sensors in Power Transformers Using Neural Ordinary Differential Equations",
             "arXiv preprint 2608.13260", "10.48550/arXiv.2608.13260", "hadzhamolla_2026_neuralode_arxiv.txt",
             "Results and limitations compare Neural ODE with LSTM across 15 transformers and show unstable dynamics under limited training."),
    citation("angus", 2026, "Angus, Scott and Browell, Jethro and Greenwood, David and Deakin, Matthew",
             "Risk-Based Dynamic Thermal Rating in Distribution Transformers via Probabilistic Forecasting",
             "arXiv preprint 2603.11905", "10.48550/arXiv.2603.11905", "angus_2026_prob_dtr_arxiv.txt",
             "Sec. IV-B and IV-C fit clustered LightGBM quantile models for 644 LV transformers and vary retrospective site temperatures within 2 degC."),
    citation("hu", 2026, "Hu, Weicheng and Hu, Chunhua",
             "A Physics-Guided Graph Transformer for Short-Term SCADA-Based Multi-Turbine Wind Power Forecasting",
             "Sensors", "10.3390/s26216672", "sensors_2026_pgragt_penmanshiel.txt",
             "Secs. 2.1.2 and 5.2-5.3 distinguish Penmanshiel retraining from transfer. Includes paired DM tests and runtime, with mixed external wins.", "6672"),
    citation("wu", 2026, "Wu, Xu and Yin, Liang and He, Tao",
             "A hybrid physics-informed digital twin for offshore wind-farm flow prediction: integrating CFD simulations with deep regression forest and probabilistic surrogate models",
             "Journal of Engineering and Applied Science", "10.1186/s44147-026-01268-0", "jeas_2026_wind_pinn.txt",
             "Compares physics-informed surrogates with real mast data and CFD. Offshore flow is a different target and information set.", "422"),
    citation("shi", 2026, "Shi, Lei and Xie, Zhilei and Sun, Jingting and Zhang, Yashu and Liang, Lu",
             "Short-term power forecasting model for distributed wind-PV grid connection based on MIC feature screening and improved FTO optimized XGBoost",
             "Journal of Engineering and Applied Science", "10.1186/s44147-026-01252-8", "jeas_2026_wind_xgb.txt",
             "Uses multiple energy datasets and ablations. Motivates clean predictor and model-family controls.", "388"),
    citation("benabdesselam", 2026, "Benabdesselam, Abderraouf and Comeau, Monelle and Oliveira-Filho, Adaiton and Gagnon, Martin and Tahan, Antoine",
             "Prognostics of Thermal Anomalies in Wind Turbines via Deep Learning and Conformal Prediction Using SCADA Data",
             "IEEE Access", "10.1109/ACCESS.2026.3694778", "",
             "The supplied PDF-named file contains HTML. Use registry and indexed abstract for related work, with no full-text quantitative comparison.", "76850--76867"),
    citation("ramadani", 2026, "Ramadani, Blerant and Fustic, Vangel",
             "A Semi-Analytic Wind-State Predictability Benchmark for Single-Turbine Wind Power Forecasting",
             "Wind Energy Science Discussions", "10.5194/wes-2026-154", "wes_2026_154_wind_predictability.txt",
             "Sec. 6 limits the bound to its wind-only fitted information set. A current-oracle gap in this study is a hindsight benchmark."),
    citation("zhu", 2026, "Zhu, Yuhan and Hu, Jilin and Cai, Xinying and Li, Yingshan and Ma, Li and Qiu, Xiangfei and Li, Linsen and Zhang, Kai and Fu, Yao and Jiang, Weihao and Yang, Bin",
             "WPBench: A Comprehensive Benchmark for Wind Power Forecasting",
             "arXiv preprint 2609.24444", "10.48550/arXiv.2609.24444", "wpbench_2026_arxiv.txt",
             "Benchmark motivates identical cases across families and outcome-specific error diagnostics."),
    citation("jia", 2025, "Jia, Haikun and Sun, Huini and Bai, Shuang",
             "Decomposition LSTM with dual multi-head self-attention for wind turbine drivetrain state forecasting",
             "Turkish Journal of Electrical Engineering and Computer Sciences", "10.55730/1300-0632.4118", pages="127--144"),
    citation("hartmann", 2024, "Hartmann, Maximilian and Morozovska, Kateryna and Laneryd, Tor",
             "Forecasting of wind farm power output based on dynamic loading of power transformer at the substation",
             "Electric Power Systems Research", "10.1016/j.epsr.2024.110527", pages="110527"),
    citation("baerug_thermal", 2026, "Baerug, Henrik and Madshaven, Inge and Espedal, C. and Jaufer, Stefan",
             "Thermomechanical Modeling of Clamping Forces in Power Transformers With Field Data Validation",
             "IEEE Transactions on Power Delivery", "10.1109/TPWRD.2026.3706135", pages="2915--2923"),
    citation("switching", 2024, "Madshaven, Inge and Enoksen, Henrik and Lundgaard, Lars E. and Jaufer, Stefan and Krause, Christian and Prasnikar, Bostjan and Mjelve, Arne",
             "Experimental Study of Clamping Pressure during Step Loading of Power Transformer with and without Prior Energisation",
             "Energies", "10.3390/en17122898", pages="2898"),
    citation("kelmarsh_data", 2025, "Plumley, Charlie and Takeuchi, R.", "Kelmarsh wind farm data",
             "Zenodo data release v4", "10.5281/zenodo.16807551"),
    citation("penmanshiel_data", 2025, "Plumley, Charlie and Takeuchi, R.", "Penmanshiel wind farm data",
             "Zenodo data release v3", "10.5281/zenodo.16807304"),
    citation("towie_data", 2025, "Clerc, Aurelie and Lingkan, E. H.", "Hill of Towie wind farm open dataset",
             "Zenodo data release", "10.5281/zenodo.22662930"),
    citation("barug_data", 2026, "Baerug, Henrik and others", "Sensor data of a power transformer in operation",
             "Zenodo data release", "10.5281/zenodo.17223516"),
    citation("edp_data", 2017, "{EDP Innovation}", "Wind Farm 1 wind turbine SCADA signals",
             "EDP Renewables", "https://edp.com/en/innovation/wind-farm-1-wind-turbine-scada-signals-2017"),
    citation("nwp", 2025, "{National Centers for Environmental Prediction}", "NCEP GFS 0.25 degree global forecast grids historical archive",
             "NSF NCAR Research Data Archive and NOAA Open Data", "https://gdex.ucar.edu/datasets/d084001/"),
    citation("meps", 2024, "{MET Norway}", "MEPS 2.5 km numerical weather prediction archive",
             "MET Norway THREDDS", "https://thredds.met.no/thredds/catalog/meps25epsarchive/catalog.html"),
    citation("dm", 1995, "Diebold, Francis X. and Mariano, Roberto S.", "Comparing predictive accuracy",
             "Journal of Business and Economic Statistics", "10.1080/07350015.1995.10524599", pages="253--263"),
    citation("neweywest", 1987, "Newey, Whitney K. and West, Kenneth D.",
             "A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix",
             "Econometrica", "10.2307/1913610", pages="703--708"),
    citation("cqr", 2019, "Romano, Yaniv and Patterson, Evan and Candes, Emmanuel J.", "Conformalized quantile regression",
             "Advances in Neural Information Processing Systems", "10.48550/arXiv.1905.03222"),
    citation("gneiting", 2007, "Gneiting, Tilmann and Raftery, Adrian E.",
             "Strictly proper scoring rules, prediction, and estimation", "Journal of the American Statistical Association",
             "10.1198/016214506000001437", pages="359--378"),
]


VENUES = [
    ("Journal of Engineering and Applied Science", "2536-9512", "Diamond open access",
     "https://link.springer.com/journal/44147/submission-guidelines"),
    ("Electrical Engineering", "0948-7921", "Traditional subscription",
     "https://link.springer.com/journal/202/how-to-publish-with-us"),
    ("Energy Systems", "1868-3967", "Traditional subscription",
     "https://link.springer.com/journal/12667/how-to-publish-with-us"),
    ("Electric Power Components and Systems", "1532-5008", "Traditional subscription",
     "https://www.tandfonline.com/action/authorSubmission?show=instructions&journalCode=uemp20"),
    ("Turkish Journal of Electrical Engineering & Computer Sciences", "1300-0632", "Diamond open access",
     "https://journals.tubitak.gov.tr/elektrik/policies.html"),
    ("Electric Power Systems Research", "0378-7796", "Traditional subscription",
     "https://www.sciencedirect.com/journal/electric-power-systems-research/about/insights"),
    ("Sustainable Energy, Grids and Networks", "2352-4677", "Traditional subscription",
     "https://www.sciencedirect.com/journal/sustainable-energy-grids-and-networks/about/insights"),
    ("IEEE Transactions on Power Delivery", "0885-8977", "Traditional subscription subject to page limits",
     "https://ieee-pes.org/publications/transactions-on-power-delivery/"),
    ("Journal of Modern Power Systems and Clean Energy", "2196-5625", "Diamond open access",
     "https://www.mpce.info/mpce/site/menus/20230130123150453"),
    ("Journal of Applied Research and Technology", "2448-6736", "Diamond open access",
     "https://jart.icat.unam.mx/index.php/jart/about"),
    ("Journal of Operation and Automation in Power Engineering", "2322-4576", "Diamond open access",
     "https://joape.uma.ac.ir/journal/authors.note"),
    ("Wind Engineering", "0309-524X", "Traditional subscription",
     "https://journals.sagepub.com/author-instructions/WIE"),
]

EDITORIAL_FIT = {
    "2536-9512": "First fit. The journal has recent wind forecasting and physics-guided surrogate papers with ablations. Lead with the question about temperature uncertainty, the matched controls and the practical limits of hot-endpoint calibration.",
    "0948-7921": "Strong equipment and applied electrical-engineering fit. Emphasize the thermal recursion, forcing swaps and the optical winding check. The UK sensor construction and missing nameplate calibration constrain standards-based claims.",
    "1868-3967": "Weaker fit for an asset-level forecast. The results quantify temperature errors and conditional forecast quality. A scheduling or energy-system decision evaluation would strengthen scope alignment.",
    "1532-5008": "Plausible component-level fit. The temperature and current linkage is more relevant than a generic machine-learning benchmark. Keep measured winding and phase checks distinct from the UK channel.",
    "1300-0632": "Plausible electrical and SCADA forecasting fit, with an accepted drivetrain-state analogue. Its policy limits AI use on core findings and interpretation. Confirm eligibility on actual use before filing.",
    "0378-7796": "Stretch. The journal has published on wind farm output and substation transformer loading. A verified grid-side decision or operational impact study would strengthen the forecasting contribution for this audience.",
    "2352-4677": "Stretch. Multi-farm renewable telemetry and interval forecasts fit part of the scope. The study stops at asset temperature and lacks a validated grid constraint or decision outcome.",
    "0885-8977": "Highest equipment-specific stretch. The Barug measurement and loading study is relevant, while three fleet temperature channels lack the sensor equivalence or independent validation needed for a general thermal-rating claim. The Springer source requires IEEE reformatting and a separate length check.",
}

BENCHMARK_REVIEW = {
    "sample_JEAS.pdf": "Gu et al., pp. 12-22. A real-data smart-grid prototype uses several baselines and an explicit limitations discussion. The temperature paper has matched real cases and measurable error trade-offs, with end-to-end deployment evidence still open.",
    "jeas_2026_wind_pinn.pdf": "Wu et al., abstract and results. CFD and meteorological-mast comparisons anchor the physics claim. The UK temperature study identifies a propagation mechanism on issued inputs and has only secondary direct winding validation.",
    "jeas_2026_wind_xgb.pdf": "Shi et al., pp. 13-21. Model and component ablations span energy datasets. The present study controls issued inputs across four families and adds an observation-only baseline and a causal scalar correction for peak aggregation.",
    "tembo_2025_topoil_arxiv.pdf": "Tembo et al., pp. 9-19. A one-transformer top-oil benchmark includes the IEC reference and conditional quantiles. The day-ahead UK panel adds issued weather and asset-label holdouts. Error magnitudes refer to different targets and weather information.",
    "tir_mstla_2026_topoil.pdf": "Wang et al., methods and results. The 15 min top-oil task on two ONAN assets can use loading-guide and equipment inputs. The UK archive supports an effective response for a logged temperature channel.",
    "hadzhamolla_2026_neuralode_arxiv.pdf": "Hadzhamolla et al., pp. 4-7. Fifteen transformers, a matched LSTM and an explicit training-history failure case set a useful standard for negative results. The day-ahead UK transfer and dense controls test a different boundary.",
    "angus_2026_prob_dtr_arxiv.pdf": "Angus et al., pp. 4-7. Clustered LightGBM quantiles on 644 assets are evaluated against an operational dynamic-rating objective. The UK study establishes sensor-temperature accuracy and empirical intervals only.",
    "park_2026_kelmarsh_wes.pdf": "Park et al., Sect. 3 and Table 6. The 81-segment exports and sentinel observations motivate the independent recount on the exact temperature channel and retained years.",
    "wes_2026_154_wind_predictability.pdf": "Ramadani and Fustic, Sec. 6. Wind-state forecast limits depend on the information set. The observed-current swap here estimates a hindsight error gap for a fitted response.",
    "wpbench_2026_arxiv.pdf": "Zhu et al., pp. 2, 12-14. Common forecast cases, curve fidelity and efficiency provide design precedents. The thermal paper uses matched targets, six-hour ramp errors and readout timings.",
    "sensors_2026_pgragt_penmanshiel.html": "Hu and Hu, Secs. 2.1.2 and 5.2-5.3. The usable HTML reports Penmanshiel retraining and mixed performance. It is a different test from withholding all temperature labels of one turbine.",
}


def ascii_text(value):
    return unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode()


def retrieve(url, timeout=12):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 Research citation verification",
                                "Accept": "text/html,application/json,*/*"})
    with urlopen(req, timeout=timeout) as response:
        return response.read(2_500_000).decode("utf-8", "replace")


def review_author_names(ref):
    aliases = {
        "hadzhamolla": ("Riemer-Srensen", "Riemer-S\u00f8rensen", "Local arXiv title page"),
        "cqr": ("Candes", "Cand\u00e8s", "https://profiles.stanford.edu/emmanuel-candes"),
        "barug_data": ("Brug, Havard", "B\u00e6rug, H\u00e5vard", "https://api.datacite.org/dois/10.5281/zenodo.17223516"),
        "baerug_thermal": ("Baerug, Havard", "B\u00e6rug, H\u00e5vard",
                           "Author ORCID 0000-0003-4168-1263 shared with the verified Zenodo record"),
    }
    if ref["key"] in aliases:
        before, after, source = aliases[ref["key"]]
        ref["author"] = ref["author"].replace(before, after)
        if after in ref["author"]:
            ref["author_source"] = source
    if ref["key"] == "jia" and ref["author"].replace(" and ", " ").isupper():
        ref["author"] = " and ".join(n.title() for n in ref["author"].split(" and "))
    return ref


def metadata(ref):
    q = dict(ref)
    raw = q["locator"]
    if raw.startswith("http"):
        q["url"] = raw
        q["status"] = "archive link referenced by the frozen project"
        return q
    q["doi"], q["url"] = raw, "https://doi.org/" + raw
    local = LIBRARY / "text" / q["text"] if q["text"] else None
    q["status"] = "read local extracted text" if local else "reference supplied by frozen audit"
    if local:
        q["source_sha256"] = sha256(local)
    if raw.lower().startswith(("10.5281/", "10.48550/")):
        service = "https://api.datacite.org/dois/" + quote(raw.lower(), safe="/")
        kind = "DataCite"
    else:
        service = "https://api.crossref.org/works/" + quote(raw, safe="/")
        kind = "Crossref"
    try:
        registry = json.loads(retrieve(service))
        if kind == "Crossref":
            doc = registry["message"]
            title = doc["title"][0]
            year = doc.get("issued", {}).get("date-parts", [[q["year"]]])[0][0]
            authors = [", ".join([item["family"], item.get("given", "")]).strip(", ")
                       for item in doc.get("author", []) if "family" in item]
            venue = next(iter(doc.get("container-title", [])), q["venue"])
            location = doc.get("page", doc.get("article-number", q["pages"]))
            q["volume"] = doc.get("volume", "")
            q["issue"] = doc.get("issue", "")
        else:
            doc = registry["data"]["attributes"]
            title = doc["titles"][0]["title"]
            authors = [item["name"] for item in doc.get("creators", [])]
            venue = q["venue"]
            year, location = doc.get("publicationYear", q["year"]), q["pages"]
        if q["key"] == "tembo" and "top-oil" not in title.lower().replace("-", "-"):
            raise ValueError("Title does not identify the intended top-oil study")
        q.update(title=ascii_text(title), year=int(year), venue=ascii_text(venue),
                 author=ascii_text(" and ".join(authors)) if authors else q["author"],
                 pages=ascii_text(location), registry=kind, registry_url=service,
                 status=kind + (" and local full text" if local else " metadata"))
        if q["key"] == "zhu":
            q["author"] = ref["author"]
            q["author_source"] = "Local preprint title page, page 1"
    except (OSError, KeyError, ValueError, TypeError) as exc:
        q["registry_status"] = ascii_text(exc)
    return review_author_names(q)


def venue_check(row):
    name, issn, route, page = row
    out = dict(journal=name, issn=issn, route_to_check=route, publisher_url=page, price_status="unconfirmed")
    if issn in EDITORIAL_FIT:
        out["editorial_fit"] = EDITORIAL_FIT[issn]
    try:
        body = retrieve(page)
        clean = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", body, flags=re.I | re.S)
        clean = re.sub(r"\s+", " ", ascii_text(unescape(re.sub(r"<[^>]*>", " ", clean))))
        if "Client Challenge" in clean or len(clean) < 500:
            out["publisher_check"] = "no usable policy text returned"
        else:
            pattern = (r"processed and published free of charge|do not charge|without (?:any )?fees|"
                       r"no (?:article processing|publication) charge|no OA payment is required|"
                       r"prior written|approval.{0,25}editorial|generative AI tools have been used|"
                       r"subscription publishing|limited to 10 pages|in excess of the first 12 published pages")
            out["publisher_evidence"] = [clean[max(0, m.start()-45):m.end()+115]
                                        for m in list(re.finditer(pattern, clean, re.I))[:7]]
            if "processed and published free of charge" in clean.lower():
                out["price_status"] = "no author charge verified at publisher"
            if issn == "0885-8977" and "no oa payment is required" in clean.lower():
                out["price_status"] = "traditional publication without OA payment, conditional on page charges"
    except OSError as exc:
        out["publisher_check"] = ascii_text(exc)
    doaj = "https://doaj.org/api/v3/search/journals/issn%3A" + issn
    try:
        hits = json.loads(retrieve(doaj, 9)).get("results", [])
        if hits:
            record = hits[0]["bibjson"]
            out.update(doaj_url=doaj, doaj_apc=record.get("apc", {}), doaj_other_charges=record.get("other_charges", {}))
            if (out["price_status"] == "unconfirmed" and record.get("apc", {}).get("has_apc") is False
                    and record.get("other_charges", {}).get("has_other_charges") is False):
                out["price_status"] = "zero APC and zero other charges listed by DOAJ"
    except (OSError, ValueError, KeyError) as exc:
        out["doaj_check"] = ascii_text(exc)
    return out


def run(output):
    init(output)
    with ThreadPoolExecutor(5) as pool:
        refs = list(pool.map(metadata, REFERENCES))
        venues = list(pool.map(venue_check, VENUES))
    refs = checked_bibliography(refs)
    ieee = "https://api.openalex.org/works/https://doi.org/10.1109/access.2026.3694778"
    peer = next(item for item in refs if item["key"] == "benabdesselam")
    try:
        abstract = json.loads(retrieve(ieee))["abstract_inverted_index"]
        if abstract:
            words = sorted((position, word) for word, positions in abstract.items() for position in positions)
            peer["indexed_abstract"] = ascii_text(" ".join(word for _, word in words))
            peer["abstract_url"] = ieee
    except (OSError, KeyError, ValueError):
        pass
    missing = "https://doi.org/10.19139/soic-2310-5070-4148"
    try:
        _ = retrieve(missing)
        soic = "Resolver response requires authorship and title confirmation."
    except HTTPError as exc:
        soic = f"Resolver returned HTTP {exc.code}. Citation withheld."
    except OSError as exc:
        soic = ascii_text(exc)
    now = datetime.now(timezone(timedelta(hours=7))).date().isoformat()
    ranking = "https://www.scimagojr.com/journalrank.php?year=2025&out=xls"
    try:
        _ = retrieve(ranking, 6)
        rank_status = "Quartiles require verification in the target category and index. No rank was inferred."
    except OSError as exc:
        rank_status = ascii_text(exc)
    audit = output / "audit"
    paths = [audit / "literature_audit.json", audit / "venue_audit.json"]
    comparison = [{"file": name, "assessment": note, "sha256": sha256(LIBRARY / name)}
                  for name, note in BENCHMARK_REVIEW.items()]
    write_json(dict(date=now, references=refs, unresolved={missing: soic}, related_studies=RELATED_STUDIES,
                    benchmark_comparison=comparison,
                    inaccessible_full_text=["ieee_access_2026_wt_conformal.pdf", "energies_2023_wt_temp_cm.pdf"],
                    distinction="Temperature outcomes, horizons, input vintages and transfer regimes differ across the cited studies."),
               paths[0])
    write_json(dict(date=now, venues=venues,
                    ranking=dict(url=ranking, read_status=rank_status, verified=False),
                    policy="Fee route and journal fit are separate from quartile and editorial acceptance. Quartiles depend on index, category and year.",
                    candidate="Journal of Engineering and Applied Science if its zero-charge listing is current. A traditional subscription track is the fallback where confirmed.",
                    ai=dict(springer="https://www.springernature.com/gp/editorial-policies/artificial-intelligence--ai-/25428500",
                            tjeecs="https://journals.tubitak.gov.tr/elektrik/policies.html",
                            action="Authors verify the analysis and disclosure and confirm the selected journal's policy.")),
               paths[1])
    local = [LIBRARY / "text" / r["text"] for r in refs if r["text"]] + [LIBRARY / name for name in BENCHMARK_REVIEW]
    record(output, "sources", paths, [Path(__file__).name], inputs=local,
           design={"fee": "Publisher policy and DOAJ records when readable. Unconfirmed routes remain explicitly unconfirmed."})
    print(f"Recorded {len(refs)} literature/data citations and {len(venues)} venue checks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--refresh-bibliography", action="store_true")
    args = parser.parse_args()
    (refresh_bibliography if args.refresh_bibliography else run)(args.output)
