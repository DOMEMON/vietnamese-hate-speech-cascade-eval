"""P24: paired contrasts conditional on the fitted models; no data access."""
import statistics
import numpy as np

from tools.analyze_aux_ablation import sign_flip_diagnostic
from tools.analyze_vicorpreviews_native import group_design, draw_group_weights, score_matrices
from tools.evaluate_cascade_online_e2e_v2_20261123 import extended_metrics


def paired_cluster_bootstrap_4metrics(
    gold: np.ndarray,
    groups: list[str],
    cand_probs: dict[int, np.ndarray],
    ctrl_probs: dict[int, np.ndarray],
    replicates: int,
    seed: int,
) -> dict:
    """P20 paired cluster bootstrap; vary only the seed dimension, not classes."""
    seeds = sorted(cand_probs)
    n_seeds = len(seeds)
    if n_seeds < 2 or seeds != sorted(ctrl_probs) or replicates < 1:
        raise ValueError("Paired seeds and positive replicate count required")
    for arm in (cand_probs, ctrl_probs):
        for p in arm.values():
            if (p.shape != (len(gold), 3) or not np.isfinite(p).all() or (p < 0).any()
                    or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0)):
                raise ValueError("Expected valid three-class probabilities")
    inverse, members, strata = group_design(gold, groups)
    n_groups = len(members)
    cells = np.zeros((2, n_seeds, n_groups, 9), dtype=np.int64)
    ece_stats = np.zeros((2, n_seeds, n_groups, 15, 3), dtype=np.float64)
    # Per-group sums of [count, sum_brier, sum_nll]
    proper_stats = np.zeros((2, n_seeds, n_groups, 3), dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)[gold]

    for ai, pdict in enumerate((ctrl_probs, cand_probs)):
        for si, s in enumerate(seeds):
            p = np.asarray(pdict[s], dtype=np.float64)
            pred = p.argmax(axis=1)
            conf = p.max(axis=1)
            corr = (pred == gold).astype(np.float64)
            bins = np.minimum((conf * 15).astype(int), 14)
            brier_i = np.square(p - eye3).sum(axis=1)
            nll_i = -np.log(np.clip(p[np.arange(len(gold)), gold], 1e-12, 1.0))

            np.add.at(cells[ai, si], (inverse, 3 * gold + pred), 1)
            np.add.at(ece_stats[ai, si, :, :, 0], (inverse, bins), 1.0)
            np.add.at(ece_stats[ai, si, :, :, 1], (inverse, bins), conf)
            np.add.at(ece_stats[ai, si, :, :, 2], (inverse, bins), corr)
            np.add.at(proper_stats[ai, si, :, 0], inverse, 1.0)
            np.add.at(proper_stats[ai, si, :, 1], inverse, brier_i)
            np.add.at(proper_stats[ai, si, :, 2], inverse, nll_i)

    rng = np.random.default_rng(seed)
    f1_d = np.empty((replicates, n_seeds), dtype=np.float64)
    ece_d = np.empty((replicates, n_seeds), dtype=np.float64)
    brier_d = np.empty((replicates, n_seeds), dtype=np.float64)
    nll_d = np.empty((replicates, n_seeds), dtype=np.float64)

    cells_mat = cells.transpose(2, 0, 1, 3).reshape(n_groups, -1).astype(np.float64)
    ece_mat = ece_stats.transpose(2, 0, 1, 3, 4).reshape(n_groups, -1)
    prop_mat = proper_stats.transpose(2, 0, 1, 3).reshape(n_groups, -1)

    for r in range(replicates):
        w = draw_group_weights(strata, n_groups, rng).astype(np.float64)
        cm = (w @ cells_mat).reshape(2, n_seeds, 3, 3)
        f1_d[r] = score_matrices(cm)[1, :, 0] - score_matrices(cm)[0, :, 0]

        b_tot = (w @ ece_mat).reshape(2, n_seeds, 15, 3)
        tot_n = b_tot[..., 0].sum(axis=-1).clip(min=1.0)
        ece_v = np.abs(b_tot[..., 2] - b_tot[..., 1]).sum(axis=-1) / tot_n
        ece_d[r] = ece_v[1] - ece_v[0]

        p_tot = (w @ prop_mat).reshape(2, n_seeds, 3)
        denom = p_tot[..., 0].clip(min=1.0)
        brier_v = p_tot[..., 1] / denom
        nll_v = p_tot[..., 2] / denom
        brier_d[r] = brier_v[1] - brier_v[0]
        nll_d[r] = nll_v[1] - nll_v[0]

    cand_ms = [extended_metrics(gold, cand_probs[s]) for s in seeds]
    ctrl_ms = [extended_metrics(gold, ctrl_probs[s]) for s in seeds]
    df1 = [c["macro_f1"] - b["macro_f1"] for c, b in zip(cand_ms, ctrl_ms)]
    dece = [c["ece_15_bins"] - b["ece_15_bins"] for c, b in zip(cand_ms, ctrl_ms)]
    dbrier = [c["brier"] - b["brier"] for c, b in zip(cand_ms, ctrl_ms)]
    dnll = [c["nll"] - b["nll"] for c, b in zip(cand_ms, ctrl_ms)]

    return {
        "mean_delta_macro_f1": round(statistics.mean(df1), 6),
        "sd_delta_macro_f1": round(statistics.stdev(df1), 6),
        "f1_improved_seeds": sum(v > 0 for v in df1),
        "ci95_macro_f1": [round(float(x), 6) for x in np.quantile(f1_d.mean(axis=1), [0.025, 0.975])],
        "mean_delta_ece_15": round(statistics.mean(dece), 6),
        "sd_delta_ece_15": round(statistics.stdev(dece), 6),
        "ece_improved_seeds": sum(v < 0 for v in dece),
        "ci95_ece_15": [round(float(x), 6) for x in np.quantile(ece_d.mean(axis=1), [0.025, 0.975])],
        "mean_delta_brier": round(statistics.mean(dbrier), 6),
        "sd_delta_brier": round(statistics.stdev(dbrier), 6),
        "brier_improved_seeds": sum(v < 0 for v in dbrier),
        "ci95_brier": [round(float(x), 6) for x in np.quantile(brier_d.mean(axis=1), [0.025, 0.975])],
        "mean_delta_nll": round(statistics.mean(dnll), 6),
        "sd_delta_nll": round(statistics.stdev(dnll), 6),
        "nll_improved_seeds": sum(v < 0 for v in dnll),
        "ci95_nll": [round(float(x), 6) for x in np.quantile(nll_d.mean(axis=1), [0.025, 0.975])],
        "sign_flip_brier_descriptive": sign_flip_diagnostic(dbrier),
        "sign_flip_nll_descriptive": sign_flip_diagnostic(dnll),
    }
