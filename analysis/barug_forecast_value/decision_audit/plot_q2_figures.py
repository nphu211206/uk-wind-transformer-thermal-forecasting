"""Render publication exhibits from the verified UK and cross-asset tables."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.dates import DateFormatter, DayLocator
import numpy as np
import pandas as pd

from uk_pub_q2_common import LABELS, OUTPUT, record
from uk_pub_q2_alarms import POLICIES, RATIOS, TEMP_LABELS, WIND_LABELS


FARMS = ("kelmarsh", "penmanshiel", "towie")
TARGETS = ("endpoint", "window_max")
COLORS = ("#0072B2", "#D55E00", "#00865F")
FAMILIES = ("Ridge", "HistGradientBoosting", "TemporalConvNet", "LightGBM", "Nonlinear median ensemble")
FAMILY_NAMES = ("Ridge", "Histogram boosting", "Temporal convolution", "LightGBM", "Median ensemble")
MARKERS = ("o", "s", "^", "D", "P", "X")
C = "\N{DEGREE SIGN}C"


def read(output, name):
    return pd.read_csv(output / "tables" / name)


def estimate(ax, row, y, color, marker, label=None):
    ax.plot([row.lo28, row.hi28], [y, y], color=color, lw=1.15, solid_capstyle="round")
    ax.plot(row.gain, y, marker=marker, color=color, ms=4.5, ls="none", label=label)


def setup_axes(ax, xlabel=None):
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    if xlabel:
        ax.set_xlabel(xlabel)


def family_figure(output):
    table = read(output, "model_family_scores.csv").query("scope == 'within' and stratum == 'all'")
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 4.5), sharey=True, layout="constrained")
    lim = np.nanmax(np.abs(table[["lo28", "hi28"]].to_numpy())) * 1.08
    for ax, target in zip(axes, TARGETS):
        ax.axvline(0, color=".42", lw=.8, ls="--")
        for j, (farm, color) in enumerate(zip(FARMS, COLORS)):
            for i, (family, marker) in enumerate(zip(FAMILIES, MARKERS)):
                row, = table.query("farm == @farm and target == @target and family == @family").itertuples(index=False)
                estimate(ax, row, j + (i - 2) * .115, color, marker)
        ax.set(yticks=np.arange(3), yticklabels=[LABELS[k] for k in FARMS], xlim=(-lim, lim),
               ylim=(2.48, -.48), title=LABELS[target])
        ax.grid(axis="x", color=".9")
        setup_axes(ax, f"Direct minus anchored MAE ({C})")
    handles = [Line2D([], [], marker=s, ls="none", color=".26", label=n, ms=5)
               for s, n in zip(MARKERS, FAMILY_NAMES)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def mechanisms_figure(output):
    peak = read(output, "peak_bias_controls.csv")
    attr = read(output, "forcing_attribution.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 4.15), layout="constrained", gridspec_kw={"width_ratios": [1.18, 1]})
    factors = ("Wind level", "Constant wind shift", "Wind shape", "Observed electrical load", "Residual heat")
    palette = ("#3C7BA5", "#A9CEE5", "#005077", "#C67437", "#A8A9A9")
    y = np.arange(6)
    a = attr.pivot(index=["farm", "target"], columns="factor", values="gain").reindex(
        pd.MultiIndex.from_product([FARMS, TARGETS], names=["farm", "target"]))
    for i, (factor, color) in enumerate(zip(factors, palette)):
        previous = a[list(factors[:i])]
        current = a[factor]
        stack = np.where(current.ge(0), previous.clip(lower=0).sum(axis=1), previous.clip(upper=0).sum(axis=1))
        left.barh(y, current, left=stack, height=.59,
                  label=factor, color=color, edgecolor="white", linewidth=.35)
    names = [f"{LABELS[f]} / {'24 h' if t == 'endpoint' else 'max'}" for f in FARMS for t in TARGETS]
    left.set(yticks=range(6), yticklabels=names, ylim=(5.55, -.55), title="a  Heating-forcing attribution")
    left.legend(frameon=False, fontsize=7.6, loc="upper center", bbox_to_anchor=(.50, -.20), ncol=2)
    setup_axes(left, f"Allocated MAE reduction ({C})")
    for i, (farm, color) in enumerate(zip(FARMS, COLORS)):
        for j, (adjustment, marker) in enumerate([("No correction", "o"), ("Rolling median residual", "s")]):
            row, = peak.query("farm == @farm and adjustment == @adjustment").itertuples(index=False)
            estimate(right, row, i + (j - .5) * .23, color, marker)
    right.axvline(0, color=".42", lw=.8, ls="--")
    right.set(yticks=range(3), yticklabels=[LABELS[f] for f in FARMS], ylim=(2.45, -.45), title="b  Peak aggregation")
    right.legend(handles=[Line2D([], [], marker=s, ls="none", color=".3", label=n)
                          for s, n in [("o", "No correction"), ("s", "Rolling median correction")]],
                 loc="upper center", bbox_to_anchor=(.5, -.20), frameon=False, fontsize=7.6)
    setup_axes(right, f"MAE gain over maximum of mean path ({C})")
    return fig


def operations_figure(output):
    ramp = read(output, "six_hour_ramps.csv")
    intervals = read(output, "interval_conditional_scores.csv").query("target == 'endpoint' and stratum == 'frozen hot tail'")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.1, 3.75), layout="constrained")
    ax_labels = ["Persistence", "Uncalibrated RC trajectory", "Direct trajectory", "Thermal residual trajectory"]
    palette = ("#C6C8CB", "#70A4BA", "#C67437", "#165984")
    for q, (model, color) in enumerate(zip(ax_labels, palette)):
        val = []
        for farm in FARMS:
            if q == 3:
                val.append(ramp.loc[ramp.farm.eq(farm), "candidate"].unique().item())
            else:
                val.append(ramp.loc[ramp.farm.eq(farm) & ramp.reference_model.eq(model), "reference"].item())
        left.bar(np.arange(3) + (q - 1.5) * .19, val, .18, label=model, color=color)
    left.set(xticks=range(3), xticklabels=[LABELS[f] for f in FARMS], title="a  Six-hour ramp", ylabel=f"MAE ({C})")
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, frameon=False, fontsize=7.4)
    for farm, color in zip(FARMS, COLORS):
        for method, label, marker in [("Uncalibrated scenario quantiles", "Raw", "o"),
                                      ("Scenario risk-group CQR", "Risk CQR", "s"),
                                      ("Scenario upper-tail guard", "Upper guard", "^")]:
            row, = intervals.query("farm == @farm and method == @method").itertuples(index=False)
            right.scatter(row.width, 100 * row.covered, color=color, marker=marker, s=34, zorder=3)
    right.axhline(90, color=".55", lw=.9, ls="--")
    right.set(title="b  Realized hot endpoints", ylabel="Empirical coverage (%)", xlabel=f"Mean interval width ({C})")
    method = [Line2D([], [], marker=m, ls="none", color=".32", label=n, ms=5)
              for m, n in [("o", "Raw"), ("s", "Risk CQR"), ("^", "Upper guard")]]
    colors = [Line2D([], [], marker="o", ls="none", color=c, label=LABELS[f], ms=4)
              for f, c in zip(FARMS, COLORS)]
    right.legend(handles=colors + method, loc="upper center", bbox_to_anchor=(.5, -.20), ncol=3, frameon=False, fontsize=7.4)
    setup_axes(left)
    setup_axes(right)
    return fig


def excursion_figure(output):
    alarm = read(output, "excursion_alarm_scores.csv").query("threshold == 'P95'")
    reliability = read(output, "excursion_interval_strata.csv").query("method == 'Risk-group CQR'")
    fig, axes = plt.subplots(2, 3, figsize=(8.3, 5.75), layout="constrained",
                             gridspec_kw={"height_ratios": [1, .77]})
    wanted = list(POLICIES.values())
    colors = ("#82878c", "#a25a28", "#0072B2", "#222222", "#00865F", "#8459A2")
    ax_limit = alarm.loc[alarm.policy.isin(wanted), [f"regret_{r}" for r in RATIOS]].max().max()
    for c, farm in enumerate(FARMS):
        a, b = axes[:, c]
        score = alarm.loc[alarm.farm.eq(farm)].set_index("policy").loc[wanted]
        for i, (label, values) in enumerate(score.iterrows()):
            a.plot(RATIOS, values[[f"regret_{r}" for r in RATIOS]].to_numpy(dtype=float), label=label,
                   color=colors[i], marker=MARKERS[i], ms=4, lw=1.35, ls="-" if i >= 3 else "--")
        a.set(title=LABELS[farm], xticks=RATIOS, ylim=(0, ax_limit*1.07))
        a.grid(axis="y", color=".9", linewidth=.6)
        setup_axes(a, "Miss-to-false-alarm cost ratio")
        if c == 0:
            a.set_ylabel("P95 alarm regret per 100 cases")
        else:
            a.tick_params(labelleft=False)
        sites = reliability.loc[reliability.farm.eq(farm)]
        grid = sites.set_index(["wind", "temperature"]).reindex(pd.MultiIndex.from_product([WIND_LABELS, TEMP_LABELS]))
        matrix = grid.covered.to_numpy().reshape(len(WIND_LABELS), len(TEMP_LABELS))
        sample_sizes = grid.pairs.to_numpy().reshape(matrix.shape)
        cm = matplotlib.colormaps["YlGnBu"].with_extremes(bad="#e6e6e6")
        mesh = b.pcolormesh(np.arange(len(TEMP_LABELS)+1)-.5, np.arange(len(WIND_LABELS)+1)-.5,
                            100*matrix, vmin=0, vmax=100, cmap=cm)
        b.invert_yaxis()
        for (i, j), value in np.ndenumerate(matrix):
            pct = f"{100*value:.0f}%" if np.isfinite(value) else "NA"
            b.text(j, i, f"{pct}\nn={sample_sizes[i, j]}", va="center", ha="center",
                   color="white" if value >= .65 else "#20252a", fontsize=7.7, linespacing=1.0)
        b.set(xticks=range(3), xticklabels=("<P90", "P90-<P95", ">=P95"), yticks=range(4),
              yticklabels=WIND_LABELS if c == 0 else [], xlabel="Realized temperature")
        if c == 0:
            b.set_ylabel("Wind at issue (m/s)")
    cb = fig.colorbar(mesh, ax=axes[1, :], fraction=.04, pad=.025, ticks=[0, 50, 100])
    cb.solids.set_rasterized(False)
    cb.set_label("CQR coverage (%)", size=8)
    ordered = axes[0, 0].get_legend_handles_labels()
    fig.legend(*ordered, loc="outside lower center", frameon=False, ncol=3, fontsize=8)
    return fig


def transfer_figure(output):
    rows = read(output, "model_family_scores.csv").query("scope == 'transfer' and stratum == 'all'")
    ext = read(output, "held_extension_scores.csv").query("stratum == 'all'")
    rows = pd.concat([rows, ext], ignore_index=True)
    names = (*FAMILY_NAMES, "Dense neural")
    codes = (*FAMILIES, "Dense neural head")
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.85), layout="constrained", sharey=True)
    for ax, target in zip(axes, TARGETS):
        scores = rows[rows.target.eq(target)]
        present = [name for name in codes if name in set(scores.family)]
        ax.axvline(0, color=".42", ls="--", lw=.8)
        for j, (farm, color) in enumerate(zip(FARMS, COLORS)):
            for i, family in enumerate(present):
                row, = scores.query("farm == @farm and family == @family").itertuples(index=False)
                estimate(ax, row, j+(i-(len(present)-1)/2)*.105, color, MARKERS[codes.index(family)])
        ax.set(yticks=range(3), yticklabels=[LABELS[f] for f in FARMS], ylim=(2.46, -.46),
               title=LABELS[target])
        ax.grid(axis="x", color=".9")
        setup_axes(ax, f"Direct minus anchored MAE ({C})")
    legend = [Line2D([], [], marker=m, ls="none", color=".26", label=n, ms=5)
              for m, n in zip(MARKERS, names)]
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    return fig


def evidence_figure(output):
    meps = read(output, "barug_meps_robustness.csv")
    edp = read(output, "edp_phase_boundary.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.15, 4.2), layout="constrained")
    ix = [(cycle, clock) for cycle in ("00Z", "06Z", "18Z") for clock in ("Europe/Oslo", "Etc/GMT-1", "UTC")]
    for i, (cycle, clock) in enumerate(ix):
        for j, (target, color) in enumerate(zip(("HV", "LV"), COLORS[:2])):
            row, = meps.query("cycle == @cycle and clock == @clock and target == @target").itertuples(index=False)
            left.plot([row.lo, row.hi], [i+(j-.5)*.25]*2, color=color, lw=1.05)
            left.plot(row.mean, i+(j-.5)*.25, "o" if j == 0 else "s", color=color, ms=4,
                      label=target if i == 0 else None)
    left.axvline(0, color=".42", ls="--", lw=.8)
    left.set(yticks=range(9), yticklabels=[f"{a} / {b}" for a,b in ix], ylim=(8.5, -.5),
             title="a  Barug optical winding measurements")
    left.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2, frameon=False, fontsize=8)
    setup_axes(left, f"MAE gain with weather-informed current ({C})")
    right.axhline(0, color=".42", ls="--", lw=.8)
    for i, row in enumerate(edp.itertuples(index=False)):
        right.scatter(row.current_MAE_reduction_A, row.phase_temperature_MAE_reduction_C,
                      color=COLORS[i % 3], marker=MARKERS[i], s=39)
        right.annotate(row.asset, (row.current_MAE_reduction_A, row.phase_temperature_MAE_reduction_C),
                       xytext=(5, 4), textcoords="offset points", fontsize=8.2)
    right.margins(x=.22, y=.24)
    right.set(title="b  EDP phase-temperature boundary", ylabel=f"Phase-temperature MAE gain ({C})")
    setup_axes(right, "Phase-current MAE gain (A)")
    return fig


def protocol_figure(_output):
    fig, ax = plt.subplots(figsize=(8.1, 3.5), layout="constrained")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, label, accent=False):
        ax.text(x, y, label, ha="center", va="center", linespacing=1.35, fontsize=9,
                bbox=dict(boxstyle="round,pad=.55", fc="#eaf5fa" if accent else "white",
                          ec="#5d7483", lw=.8))

    def arrow(start, end):
        ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color="#406070", lw=1.05))

    ax.text(.04, .93, "Available by issue time", weight="bold", color="#23455a")
    ax.text(.687, .93, "Issued at 12 UTC", weight="bold", color="#23455a")
    ax.axvline(.644, ymin=.44, ymax=.86, color="#A3B3BC", linestyle=":", lw=1)
    box(.132, .74, "00 UTC GFS\nvalid-hour paths")
    box(.132, .49, "SCADA completed\nby 12 UTC")
    box(.425, .615, "Issue-time feature set\nHeating paths and RC states\nScenario summaries", True)
    box(.79, .74, "Direct readout\nIssue temperature + correction")
    box(.79, .49, "Anchored readout\nScenario anchor + correction", True)
    for y in (.74, .49):
        arrow((.233, y), (.312, .615))
        arrow((.542, .615), (.64, y))
    ax.plot([.05, .96], [.344, .344], color="#C3CDD3", lw=.8)
    ax.text(.05, .258, "Before fold cutoff", color="#23455a", weight="bold")
    ax.text(.05, .112, "Fit with matured labels and scenario donors.\nHeld turbine excluded from all temperature-label fits.", va="center")
    ax.text(.568, .258, "After issue time", color="#23455a", weight="bold")
    ax.text(.568, .112, "Observe hours 1 to 24 for evaluation.\nMature residuals enter later calibration only.", va="center")
    return fig


def episodes_figure(output):
    rows = read(output, "hot_episode_forecasts.csv")
    for col in ("end_time", "origin", "center_issue"):
        rows[col] = pd.to_datetime(rows[col])
    fig, axes = plt.subplots(3, 1, figsize=(8.1, 6.6), layout="constrained")
    for ax, farm, color in zip(axes, FARMS, COLORS):
        d = rows.loc[rows.farm.eq(farm)].sort_values("end_time")
        ax.fill_between(d.end_time, d.scenario_guard_lower, d.scenario_guard_upper, alpha=.16,
                        color=color, label="Upper-guard interval")
        for side in ("lower", "upper"):
            ax.plot(d.end_time, d["raw_"+side], ls=":", color=color, lw=1,
                    label="Raw quantile bounds" if side == "lower" else None)
        ax.plot(d.end_time, d.anchored, color=color, lw=1.45, label="Anchored point")
        ax.plot(d.end_time, d.direct, color=".40", ls="--", lw=1.05, label="Direct point")
        ax.plot(d.end_time, d.actual, color=".16", lw=1.2, ms=3, marker="o", label="Observed")
        ax.axvline(d.loc[d.origin.eq(d.center_issue), "end_time"].item(), color=".55", lw=.65, zorder=0)
        ax.set(title=f"{LABELS[farm]}  |  {d.asset.iloc[0]}", ylabel=f"{C}")
        ax.xaxis.set_major_locator(DayLocator(interval=3))
        ax.xaxis.set_major_formatter(DateFormatter("%d %b %Y"))
        setup_axes(ax)
    axes[-1].set_xlabel("Valid date at 12 UTC (issued one day earlier)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    return fig


FIGURES = {
    "figure_protocol": protocol_figure,
    "figure_1_model_families": family_figure,
    "figure_2_mechanisms": mechanisms_figure,
    "figure_3_operations": operations_figure,
    "figure_hot_episodes": episodes_figure,
    "figure_excursion_utility": excursion_figure,
    "figure_4_held_turbine": transfer_figure,
    "figure_5_cross_asset": evidence_figure,
}


def run(output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                         "axes.linewidth": .75, "axes.unicode_minus": False, "pdf.fonttype": 42,
                         "savefig.facecolor": "white"})
    files = []
    for name, draw in FIGURES.items():
        fig = draw(output)
        for ext in ("pdf", "png"):
            path = output / "figures" / f"{name}.{ext}"
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=.10)
            files.append(path)
        plt.close(fig)
    record(output, "figures", files, [Path(__file__).name, "uk_pub_q2_alarms.py"], ("statistics", "held_extension", "editor_audit", "alarms"),
           design={"figures": list(FIGURES), "export": "Vector PDF and 300 DPI PNG", "intervals": "28 day bootstrap bars for UK"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
