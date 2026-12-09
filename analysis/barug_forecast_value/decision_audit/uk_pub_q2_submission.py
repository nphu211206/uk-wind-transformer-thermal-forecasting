"""Author metadata, JEAS declarations and release instructions."""

from dataclasses import dataclass
import re

from uk_pub_q2_common import read_json


REPOSITORY = "https://github.com/nphu211206/uk-wind-transformer-thermal-forecasting"
RELEASE_VERSION = "1.0.4"
RELEASE_TAG = f"v{RELEASE_VERSION}"
RELEASE_URL = f"{REPOSITORY}/releases/tag/{RELEASE_TAG}"
ZENODO_DOI = "10.5281/zenodo.24973031"
ZENODO_URL = f"https://doi.org/{ZENODO_DOI}"
ANONYMOUS = {"review_mode": "double_blind"}
AI_DRAFT = (
    "Generative AI tools assisted with drafting analysis code and editing the manuscript. The author directed "
    "the study design and statistical analysis, verified the outputs and takes responsibility for the work."
)
DECLARATIONS = (
    ("Ethics approval and consent to participate", "ethics"),
    ("Consent for publication", "consent_for_publication"),
    ("Availability of data and materials", "data_availability"),
    ("Competing interests", "competing_interests"),
    ("Funding", "funding"),
    ("Authors' contributions", "contributions"),
    ("Acknowledgements", "acknowledgements"),
)
TEMPLATE = {
    "review_mode": "double_blind",
    "authors": [{"given": "", "family": "", "display_name": "", "affiliation": "",
                 "email": "", "orcid": "", "corresponding": True}],
    **{key: "" for _, key in DECLARATIONS},
    "ai_disclosure": "",
}


@dataclass(frozen=True)
class Declaration:
    name: str
    text: str


def author_info(path=None):
    info = read_json(path) if path else dict(ANONYMOUS)
    if info.get("review_mode") not in ("double_blind", "single_blind"):
        raise ValueError("Set review_mode to double_blind or single_blind")
    if info["review_mode"] == "single_blind":
        authors = info.get("authors", [])
        if not authors or any(not all(a.get(k, "").strip() for k in ("given", "family", "affiliation")) for a in authors):
            raise ValueError("A named copy requires each author's name and affiliation")
        contacts = [a for a in authors if a.get("corresponding")]
        if not contacts or any(not a.get("email", "").strip() for a in contacts):
            raise ValueError("Provide a corresponding author and contact email")
        for author in authors:
            if author.get("orcid") and not re.fullmatch(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", author["orcid"]):
                raise ValueError("Use the sixteen-character ORCID identifier with hyphens")
    return info


def endmatter(info):
    sections = [("Abbreviations", ("CNN, convolutional neural network. CQR, conformalized quantile regression. "
                                   "DM, Diebold-Mariano. GFS, Global Forecast System. HAC, heteroskedasticity and "
                                   "autocorrelation consistent. HGB, histogram gradient boosting. MAE, mean absolute "
                                   "error. NWP, numerical weather prediction. RC, resistive-capacitive. RMSE, root mean "
                                   "squared error. SCADA, supervisory control and data acquisition. UTC, Coordinated Universal Time.",))]
    if info["review_mode"] == "single_blind":
        sections.append(("Declarations", tuple(Declaration(name, info.get(key, "").strip() or
                                                            "Author statement pending for the submission copy.")
                                               for name, key in DECLARATIONS)))
    else:
        sections.append(("Data availability", ("The data and archive citations identify the public SCADA and weather inputs. "
                                                "The supplement and accompanying tables report the paired evaluations.",)))
    return tuple(sections)


PREFLIGHT = f"""JEAS submission preflight

1. Submit the named copy for single-blind review.
   Main manuscript: transformer_temperature.docx
   Additional file 1 (Supplementary Material): supplement.pdf
   Cover letter: cover_letter_jeas.docx for file upload or cover_letter_jeas.txt for a text box.
   Use transformer_temperature.pdf in a dedicated review PDF field and supplement.docx if editable supplement source is requested.
   Use the complete springer source directory if the portal requests LaTeX sources.
   JEAS is listed by DOAJ as having no APC and no other author charges. Confirm the current terms in the portal.
   The sole author reviews the final files, claims and disclosure before submission.

2. Verify this submission and locate the forecast archive.
   Run python analysis/barug_forecast_value/decision_audit/uk_pub_q2_verify.py from the original study workspace.
   The submission files and reproducibility package are in GitHub release {RELEASE_TAG} at {RELEASE_URL}
   Zenodo concept DOI for the release series: {ZENODO_URL}
   Select {RELEASE_TAG} in the archive's version list for this snapshot.
   Use --standalone in the public checkout to verify and replay the results, including the paired alarm-cost comparison in Supplement K3.

3. If separate figures are requested, use the PDFs in the order below. The corresponding PNGs are 300 DPI.
"""


def cover_letter(info):
    author = info["authors"][0]["display_name"] if info.get("authors") else "Corresponding Author"
    affiliation = info["authors"][0]["affiliation"] if info.get("authors") else ""
    email = info["authors"][0]["email"] if info.get("authors") else ""
    orcid = info["authors"][0].get("orcid", "") if info.get("authors") else ""
    return f"""Dear Editor-in-Chief,

I am pleased to submit the original research article entitled "Day-ahead wind-turbine transformer temperatures under uncertain heating" for consideration in the Journal of Engineering and Applied Science.

Using archived weather forecasts and observations from 41 wind turbines at three UK farms, the study compares direct and thermal-residual forecasts with the same issue-time predictors. It tests whether averaging simulated peaks improves accuracy after correcting for historical bias. Mean absolute error falls by 0.811 degrees C at Kelmarsh and 0.661 degrees C at Penmanshiel. The gain is uncertain at Hill of Towie.

Both neural models lose endpoint accuracy when anchored at Penmanshiel in the held-turbine evaluation. The paper also estimates the paired cost of fixed temperature excursion alarms. The preferred upper bound changes with the cost of missed excursions. These logged-sensor results can guide the choice of forecast and alert rule for asset-specific validation.

The full submission and its verification code are available at {RELEASE_URL}. The package includes the fixed forecast panels and the paired alarm-cost analysis in Supplement K3. The Zenodo concept DOI for the release series is {ZENODO_URL}.

I confirm that this original manuscript is unpublished as a journal article. I am submitting it exclusively to the Journal of Engineering and Applied Science. As the sole author, I approve the submission, declare no competing interests and no external funding, and take responsibility for the analyses and disclosures.

Thank you for considering this work for publication in the Journal of Engineering and Applied Science.

Sincerely,
{author}
{affiliation}
Email: {email}
ORCID: {orcid}
"""
