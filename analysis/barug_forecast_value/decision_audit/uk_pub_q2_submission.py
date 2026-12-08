"""Author metadata, JEAS declarations and release instructions."""

from dataclasses import dataclass
import re

from uk_pub_q2_common import read_json


REPOSITORY = "https://github.com/nphu211206/uk-wind-transformer-thermal-forecasting"
ZENODO_DOI = "10.5281/zenodo.24973031"
ZENODO_URL = f"https://doi.org/{ZENODO_DOI}"
ANONYMOUS = {"review_mode": "double_blind"}
AI_DRAFT = (
    "The author used generative AI tools solely for language polishing and routine scripting assistance during "
    "manuscript preparation. The author directed all study design and statistical analyses, verified all "
    "numerical outputs and takes full responsibility for the final manuscript."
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
    sections.append(("AI-assisted preparation", (info.get("ai_disclosure", "").strip() or AI_DRAFT,)))
    return tuple(sections)


PREFLIGHT = f"""JEAS submission preflight

1. Submit the named copy for single-blind review.
   Main file: transformer_temperature.docx or the complete springer source directory as requested by the portal.
   Review PDF: transformer_temperature.pdf. Supplement: supplement.pdf and editable source as requested.
   The Word manuscript has double-spaced body text, continuous line numbers and editable equations and tables.
   JEAS is listed by DOAJ as having no APC and no other author charges. Confirm the current terms in the portal.
   The sole author reviews the final files, claims and disclosure before submission.

2. Verify the release and cite the public version.
   Repository: {REPOSITORY}
   Version: {REPOSITORY}/releases/tag/v1.0.3
   Zenodo archive (concept DOI resolving to latest synced release): {ZENODO_URL}
   Run python analysis/barug_forecast_value/decision_audit/uk_pub_q2_verify.py from the original study workspace.
   Run the same command with --standalone in the public checkout to verify the released package and replay its scores.
   The raw SCADA and weather archives retain their source licenses.

3. Confirm v1.0.3 in Zenodo.
   Zenodo webhook integration is enabled for uk-wind-transformer-thermal-forecasting.
   Publishing v1.0.3 automatically mints the updated version record linked under concept DOI {ZENODO_DOI}.
"""


def cover_letter(info):
    author = info["authors"][0]["display_name"] if info.get("authors") else "Corresponding Author"
    affiliation = info["authors"][0]["affiliation"] if info.get("authors") else ""
    email = info["authors"][0]["email"] if info.get("authors") else ""
    orcid = info["authors"][0].get("orcid", "") if info.get("authors") else ""
    return f"""Dear Editor-in-Chief,

I am pleased to submit the original research article entitled "Day-ahead wind-turbine transformer temperatures under uncertain heating" for consideration in the Journal of Engineering and Applied Science.

Day-ahead transformer temperature forecasting is frequently confounded because physics-inspired thermal models and purely data-driven models are evaluated on different predictors. Using archived 00 UTC Global Forecast System forecasts available at 12 UTC across 41 wind turbines at three UK farms, together with auxiliary optical-winding (Barug) and phase-temperature (EDP) validation sets, this study matches direct and thermal-residual heads on identical predictors and issue times. We show when scenario peak aggregation improves daily maximum accuracy after rolling bias correction, why held-turbine neural residual transfer degrades endpoints at Penmanshiel despite bounding and offset interventions, and how conformalized quantile calibration and upper-tail guards trade excursion recall against false alarms under varying miss-to-false-alarm cost ratios.

This manuscript aligns directly with the applied engineering scope of the Journal of Engineering and Applied Science, combining rigorous provenance reconciliation, physics-guided thermal state modeling, statistical time-series inference, and full open-source reproducibility (code, matched panels, and verification manifest archived at {REPOSITORY} and Zenodo DOI {ZENODO_DOI}).

I confirm that this manuscript is original, has not been published previously, and is not under consideration for publication elsewhere. As the sole author, I approve this submission for single-blind peer review, declare no competing interests and no external funding, and take full responsibility for all analyses and disclosures.

Thank you for considering this work for publication in the Journal of Engineering and Applied Science.

Sincerely,
{author}
{affiliation}
Email: {email}
ORCID: {orcid}
"""
