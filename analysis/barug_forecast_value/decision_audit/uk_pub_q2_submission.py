"""Author metadata, JEAS declarations and release instructions."""

from dataclasses import dataclass
import re

from uk_pub_q2_common import read_json


REPOSITORY = "https://github.com/nphu211206/uk-wind-transformer-thermal-forecasting"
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
   Version: {REPOSITORY}/releases/tag/v1.0.2
   Run python analysis/barug_forecast_value/decision_audit/uk_pub_q2_verify.py from the original study workspace.
   Run the same command with --standalone in the public checkout to verify the released package and replay its scores.
   The raw SCADA and weather archives retain their source licenses.

3. Archive v1.0.2 in Zenodo.
   Sign in to Zenodo, open https://zenodo.org/account/settings/github/ and authorize access to GitHub.
   Refresh the repository list and enable uk-wind-transformer-thermal-forecasting. With this integration enabled,
   each subsequent published GitHub release automatically triggers a Zenodo record.
   If v1.0.2 was published before enabling the integration, download its source archive from the release page,
   upload that archive as Software in Zenodo, select version 1.0.2 and enter the same author and ORCID.
   Add the repository and release URLs, review the license and metadata, then use Publish to mint the version DOI.
   Cite the version DOI when it is available. A GitHub release alone supplies no Zenodo DOI.
"""
