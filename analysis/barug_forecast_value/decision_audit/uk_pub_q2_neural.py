"""Source-only interventions for the archived held-turbine neural endpoint heads."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from torch import nn

from uk_pub_q2_common import CASE, FROZEN, KEY, OUTPUT, exact_match, record, table
from uk_pub_q2_held import dense_forecast
from uk_pub_q2_models import (BATCH, EPOCHS, SEEDS, SequenceHead, align_test, configure_worker,
                              fit_mask, forcing, prior_scaling, train_sequence)
from uk_pub_q2_stats import dm_calendar, holm, monthly_score
from uk_rnd_v2_common import day_mean, point_summary
from uk_rnd_v3_states import KNOTS
from uk_rnd_v3_transfer import inputs, pooled_geometry


FARMS = ("kelmarsh", "penmanshiel")
FAMILIES = ("TemporalConvNet", "Dense neural head")
ARMS = ("direct", "uncentered", "pooled_offset", "conditional_offset", "decoupled", "bounded")
CONTRASTS = [("direct", arm) for arm in ARMS[1:]] + [("uncentered", arm) for arm in ARMS[2:]]


def source_offsets(raw_shift, residual, query):
    """Keep the MAE-optimal source intercept and allow it to vary with issued heating."""
    pooled = float(np.median(residual))
    cuts = np.quantile(raw_shift, [1 / 3, 2 / 3])
    bins = np.searchsorted(cuts, raw_shift, side="right")
    offsets = np.full(3, pooled)
    counts = np.bincount(bins, minlength=3)
    for group in np.flatnonzero(counts):
        offsets[group] = np.median(residual[bins == group])
    assigned = offsets[np.searchsorted(cuts, query, side="right")]
    return assigned, pooled, cuts, offsets, counts


def feature_pair(base, blocks, context, dist, sequence):
    """Catalog explicit endpoint locations while retaining forcing, states and scenario spread."""
    neutral = context.copy()
    neutral[:, [len(KNOTS) - 1, 2 * len(KNOTS) - 1, -2, -1]] = 0.
    spread = dist - dist[:, [1]]
    normal = np.column_stack([base, blocks, context, dist]).astype("float32")
    decoupled = np.column_stack([base, blocks, neutral, spread]).astype("float32")
    if sequence.shape[0] != len(normal):
        raise ValueError("Forcing sequences and endpoint features differ")
    return normal, decoupled


def bounded_forecast(x, sequence, fit, use, response, family, bound):
    """Apply a smooth symmetric correction cap during both fitting and prediction."""
    temporal = family == FAMILIES[0]
    a, b = (torch.from_numpy(v) for v in prior_scaling(x[fit], x[use]))
    if temporal:
        p, q = (torch.from_numpy(v) for v in prior_scaling(sequence[fit], sequence[use]))
    center, scale = float(np.median(response)), max(float(np.std(response)), 1.)
    y = torch.from_numpy(response.astype("float32"))
    estimates = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        order = torch.Generator().manual_seed(seed)
        head = (SequenceHead(x.shape[1]) if temporal else
                nn.Sequential(nn.Linear(x.shape[1], 40), nn.SiLU(), nn.Linear(40, 24),
                              nn.SiLU(), nn.Linear(24, 1)))
        optimizer = torch.optim.AdamW(head.parameters(), lr=.0025, weight_decay=.008)
        for _ in range(EPOCHS):
            for batch in torch.randperm(len(y), generator=order).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                z = head(a[batch], p[batch]) if temporal else head(a[batch]).flatten()
                delta = bound * torch.tanh((center + scale * z) / bound)
                loss = nn.functional.l1_loss(delta, y[batch]) / scale
                loss.backward()
                optimizer.step()
        with torch.inference_mode():
            head.eval()
            z = head(b, q) if temporal else head(b).flatten()
            estimates.append((bound * torch.tanh((center + scale * z) / bound)).numpy())
    return np.mean(estimates, axis=0)


def standard_forecast(x, sequence, fit, use, response, family):
    if family == FAMILIES[1]:
        return dense_forecast(x[fit], x[use], response)
    a, b = prior_scaling(x[fit], x[use])
    p, q = prior_scaling(sequence[fit], sequence[use])
    return train_sequence(a, p, response)(b, q)


def held_neural(output, farm, asset):
    with threadpool_limits(limits=1):
        return held_neural_one(output, farm, asset)


def held_neural_one(output, farm, asset):
    data, base, blocks, history, wind, heat, fan, shuffled, store, legacy = inputs(FROZEN, farm)
    context, point, dist, _, thermal_log = pooled_geometry(data, history, wind, heat, fan, shuffled, store, legacy, asset)
    for row in thermal_log:
        assert asset not in row["source_assets"].split(",")
        assert row["max_train_end_utc"] < row["fit_cutoff_utc"] <= row["first_issue_utc"]
    anchor = .5 * (point + dist[:, 1])
    actual, t0 = data.endpoint.to_numpy(), data.T0.to_numpy()
    sequence = forcing(data)
    normal, decoupled = feature_pair(base, blocks, context, dist, sequence)
    fields = [*CASE, "actual", "direct", "anchored"]
    filters = [("farm", "=", farm), ("asset", "=", asset), ("scope", "=", "transfer"), ("target", "=", "endpoint")]
    old = {}
    for name, file in zip(FAMILIES, ("model_predictions.parquet", "held_extension_predictions.parquet"), strict=True):
        old[name] = pd.read_parquet(output / "tables" / file, columns=fields,
                                    filters=filters + [("family", "=", name)])
    exact_match(*old.values(), CASE)
    rows, folds = [], []
    for year in sorted(old[FAMILIES[0]].origin.dt.year.unique()):
        cutoff = pd.Timestamp(int(year), 1, 1)
        test_panel = old[FAMILIES[0]].loc[lambda d: d.origin.dt.year.eq(year)]
        use = align_test(data, test_panel)
        fit = fit_mask(data, cutoff, "endpoint", asset)
        source = data.loc[fit, ["asset", "origin", "end_time"]]
        assert source.asset.ne(asset).all()
        assert source.end_time.max() < cutoff <= data.loc[use, "origin"].min()
        assert data.loc[use, "asset"].eq(asset).all()
        exact_match(test_panel, data.loc[use, KEY + ["endpoint"]].rename(columns={"endpoint": "actual"}), KEY)
        bounds = np.quantile((actual-t0)[fit], [.002, .998]) + [-4., 4.]
        residual = (actual-anchor)[fit]
        fit_offsets, pooled, cuts, offsets, counts = source_offsets((anchor-t0)[fit], residual, anchor-t0)
        calibrated = anchor + fit_offsets
        cap = max(float(np.quantile(np.abs(residual), .90)), 1.)
        for family in FAMILIES:
            is_dense = family == FAMILIES[1]
            x = np.column_stack([normal, sequence.reshape(len(data), -1)]) if is_dense else normal
            masked = np.column_stack([decoupled, sequence.reshape(len(data), -1)]) if is_dense else decoupled
            scored = data.loc[use, KEY + ["end_time"]].assign(target="endpoint", actual=actual[use], family=family,
                                                               issue_temperature=t0[use], raw_anchor=anchor[use],
                                                               applied_source_offset=fit_offsets[use])
            ref = scored[KEY].merge(old[family], on=KEY, validate="one_to_one")

            def predict(delta, uses_anchor):
                return np.clip(uses_anchor[use] + delta, t0[use] + bounds[0], t0[use] + bounds[1])

            base_delta = standard_forecast(x, sequence, fit, use, residual, family)
            replay = predict(base_delta, anchor)
            np.testing.assert_allclose(replay, ref.anchored, atol=1e-4, rtol=0)
            # Centering the residual response by its source median removes a constant intercept.
            np.testing.assert_allclose(residual - np.median(residual),
                                       residual - pooled - np.median(residual - pooled), atol=1e-10, rtol=0)
            scalar = predict(base_delta.astype("float64") - pooled, anchor + pooled)
            np.testing.assert_allclose(scalar, replay, atol=1e-10, rtol=0)
            scored["direct"] = ref.direct.to_numpy()
            scored["uncentered"] = ref.anchored.to_numpy()
            scored["pooled_offset"] = ref.anchored.to_numpy()
            scored["conditional_offset"] = predict(standard_forecast(x, sequence, fit, use,
                                                                       (actual-calibrated)[fit], family), calibrated)
            scored["decoupled"] = predict(standard_forecast(masked, sequence, fit, use, residual, family), anchor)
            scored["bounded"] = predict(bounded_forecast(x, sequence, fit, use, residual, family, cap), anchor)
            rows.append(scored)
            folds.append(dict(farm=farm, held_asset=asset, family=family, cutoff=cutoff,
                              latest_fit_end=source.end_time.max(), first_issue=scored.origin.min(),
                              fit_cases=len(source), scored_cases=len(scored), held_labels_fitted=int(source.asset.eq(asset).sum()),
                              source_assets=",".join(sorted(source.asset.unique())), seeds=",".join(map(str, SEEDS)),
                              epochs=EPOCHS, pooled_offset=pooled, lower_cut=cuts[0], upper_cut=cuts[1],
                              low_offset=offsets[0], middle_offset=offsets[1], high_offset=offsets[2],
                              low_fit_cases=counts[0], middle_fit_cases=counts[1], high_fit_cases=counts[2],
                              residual_cap=cap, max_anchor_replay_error=float(np.max(np.abs(replay-ref.anchored)))))
    print(f"Neural diagnostic {farm}/{asset}: {sum(len(r) for r in rows)} family-case rows", flush=True)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(folds)


def scores(panel):
    results, tests = [], []
    for (farm, family), d in panel.groupby(["farm", "family"]):
        for reference, candidate in CONTRASTS:
            info = dict(farm=farm, family=family, reference_arm=reference, candidate_arm=candidate)
            err0, err1 = d[reference]-d.actual, d[candidate]-d.actual
            over = np.maximum(err1, 0)-np.maximum(err0, 0)
            under = np.maximum(-err1, 0)-np.maximum(-err0, 0)
            comparison = point_summary(d, d.actual, d[reference], d[candidate])
            results.append(dict(info, **comparison, reference_bias=monthly_score(d, err0),
                                candidate_bias=monthly_score(d, err1), added_over=monthly_score(d, over),
                                added_under=monthly_score(d, under)))
            for name, delta in (("absolute", abs(err0)-abs(err1)), ("squared", err0**2-err1**2)):
                stat, p = dm_calendar(day_mean(d, delta), 28)
                tests.append(dict(info, loss=name, hac_days=28, dm=stat, p_value=p))
    tests = pd.DataFrame(tests)
    tests["p_holm"] = tests.groupby("loss").p_value.transform(holm)
    return pd.DataFrame(results), tests


def run(output, workers):
    assets = pd.read_parquet(FROZEN / "transfer_daily.parquet", columns=["farm", "asset"])
    assets = assets.loc[assets.farm.isin(FARMS)].drop_duplicates().sort_values(["farm", "asset"])
    with ProcessPoolExecutor(max_workers=workers, initializer=configure_worker) as pool:
        tasks = [pool.submit(held_neural, output, farm, asset) for farm, asset in assets.itertuples(index=False)]
        results, folds = zip(*(t.result() for t in tasks), strict=True)
    d = pd.concat(results, ignore_index=True).sort_values([*KEY, "family"], ignore_index=True)
    f = pd.concat(folds, ignore_index=True).sort_values(["farm", "held_asset", "cutoff", "family"], ignore_index=True)
    paired, dm = scores(d)
    paths = [table(output, "neural_ablation_predictions.parquet", d), table(output, "neural_ablation_folds.csv", f),
             table(output, "neural_ablation_scores.csv", paired), table(output, "neural_ablation_dm.csv", dm)]
    record(output, "neural", paths, [Path(__file__).name, "uk_pub_q2_models.py", "uk_pub_q2_held.py",
                                       "uk_pub_q2_stats.py", "uk_rnd_v3_transfer.py", "uk_rnd_v2_common.py"],
           parents=("models", "held_extension"), design=dict(
               design="All arms use the frozen held endpoint keys and annual expanding source folds. The original direct and anchored outputs are copied, and the standard anchored arm is replayed as a control. The pooled offset is evaluated using the exact median-centering identity.",
               conditional="Estimate a median residual within source-only terciles of issued anchor minus issue temperature, then refit the correction.",
               decoupled="Neutralize four explicit absolute endpoint locations and express scenario summaries relative to the scenario median. Keep all input dimensions and nonlocation features.",
               bounded="Use the source P90 absolute anchor error as a symmetric tanh cap during training and inference.",
               inference="The two fixed seeds and 14 epochs are retained. Holm families include all site, architecture and arm comparisons for each loss at lag 28. CIs are pointwise paired calendar-block intervals."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run(args.output, args.workers)
