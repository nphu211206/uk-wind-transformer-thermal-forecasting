# Day-ahead wind-turbine transformer temperatures under uncertain heating

Replication package for the JEAS manuscript by Nguyen Phu Toan. The archive evaluates hour-24 temperature and the maximum of 24 hourly values across 41 wind turbines in three UK farms using the 00 UTC GFS forecast available at the 12 UTC issue.

## Verify and replay

1. Clone https://github.com/nphu211206/uk-wind-transformer-thermal-forecasting and check out `v1.0.4`, or download the versioned release at https://github.com/nphu211206/uk-wind-transformer-thermal-forecasting/releases/tag/v1.0.4.
2. With Python 3.13, create an environment and install `python -m pip install -r requirements.txt`. The lock lists the package versions used for the release, and a CPU Torch install is sufficient.
3. From the repository root, run `python analysis/barug_forecast_value/decision_audit/uk_pub_q2_verify.py --standalone` and `python -m pytest -q`. The verifier checks every staged SHA-256 digest and the rendered main table cells. It recomputes the principal, held and neural point comparisons, the excursion alarm and reliability tables, and the paired alarm-cost comparisons in Supplement K3 from bundled forecasts and frozen thresholds.
4. The JEAS submission files, supplement and supporting tables live under `outputs/barug_research/uk_pub_q2/`. Figure 6 reports the case counts used in the empirical coverage estimates. The `audit` folder records the original locked-input counts, fit cutoffs, software versions, layout checks and source citations. Source references in the public stage manifests identify external artifacts by name and digest.

The public replay uses the bundled matched forecast panels. End-to-end model refitting additionally requires the frozen upstream archive stages, which are represented by SHA-256 inventories. The local verification mode checks all 188 original locked files when those stages are present. The neural intervention, alert scoring, plotting and document generator scripts are in `analysis/barug_forecast_value/decision_audit/`. Run document or figure generation in a separate checkout if you want to retain the release hashes. Regeneration requires Pandoc for native Word equations, a LaTeX installation or Tectonic for PDFs and Word on Windows for the native Word render.

## Source archives

- Kelmarsh SCADA: https://doi.org/10.5281/zenodo.16807551
- Penmanshiel SCADA: https://doi.org/10.5281/zenodo.16807304
- Hill of Towie SCADA: https://doi.org/10.5281/zenodo.22662930
- GFS archive: https://gdex.ucar.edu/datasets/d084001/
- NOAA GFS open data: https://registry.opendata.aws/noaa-gfs-bdp-pds/
- Barug transformer telemetry: https://doi.org/10.5281/zenodo.17223516
- MET Norway MEPS: https://thredds.met.no/thredds/catalog/meps25epsarchive/catalog.html
- EDP phase-temperature check: https://edp.com/en/innovation/wind-farm-1-wind-turbine-scada-signals-2017

The accompanying MIT license covers the original release code. Source archives retain their respective terms. The three UK SCADA archives and Barug telemetry are attributed under CC BY 4.0 in the source references. The Springer template and xurl keep their upstream terms. Raw telemetry and meteorological dumps are external.

## Citation and archival DOI

Use `CITATION.cff` and the versioned release at https://github.com/nphu211206/uk-wind-transformer-thermal-forecasting/releases/tag/v1.0.4 to identify this snapshot. The Zenodo concept DOI `10.5281/zenodo.24973031` (https://doi.org/10.5281/zenodo.24973031) identifies the full release series. Select `v1.0.4` in the archive's version list for the version-specific record.
