#!/usr/bin/env python3
"""Zero-dependency verification script for:
Mirai: Futures in a Moving World — Verified Out-of-Sample Traces.

Checks SHA-256 integrity, schema completeness, finite numeric values, and
recomputes the reported metrics across Sections 1 through 6 directly from
the out-of-sample trace CSVs using only the Python 3 standard library.

Usage:
    python3 verify_traces.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import sys
from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _std_pop(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def _gm(xs: Sequence[float]) -> float:
    return math.exp(sum(math.log(max(x, 1e-12)) for x in xs) / len(xs))


def _load_csv(rel_path: str) -> Tuple[List[str], List[Dict[str, str]]]:
    p = ROOT / rel_path
    with p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _check_close(label: str, got: float, expected: float, tol: float = 1e-4) -> None:
    if abs(got - expected) > tol:
        raise AssertionError(f"{label}: got {got:.6f}, expected {expected:.6f} (tol={tol})")


def _auroc(labels: Sequence[int], scores: Sequence[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda kv: kv[0])
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        pos_here = sum(1 for k in range(i, j + 1) if pairs[k][1] == 1)
        rank_sum += pos_here * avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _unweighted_lower_tail_cvar(values: Sequence[float], alpha: float = 0.05) -> float:
    xs = sorted(values)
    k = max(1, int(math.ceil(alpha * len(xs))))
    return _mean(xs[:k])


def _hv_2d(points: Sequence[Tuple[float, float]], ref_pt: Tuple[float, float], scale: float = 10000.0) -> float:
    rx, ry = ref_pt[0] * scale, ref_pt[1] * scale
    valid = [(x * scale, y * scale) for x, y in points if x * scale > rx and y * scale > ry]
    if not valid:
        return 0.0
    valid.sort(key=lambda pt: (pt[0], pt[1]), reverse=True)
    front: List[Tuple[float, float]] = []
    max_y = -float("inf")
    for x, y in valid:
        if y > max_y:
            front.append((x, y))
            max_y = y
    front.sort(key=lambda pt: pt[0])
    hv = 0.0
    prev_x = rx
    for x, y in front:
        hv += (x - prev_x) * (y - ry)
        prev_x = x
    return hv


def verify_manifest_and_integrity(manifest: Dict) -> int:
    checked = 0
    for group_key in ("traces", "summary_tables"):
        for entry in manifest[group_key]:
            p = ROOT / entry["file"]
            assert p.is_file(), f"Missing file: {entry['file']}"
            raw = p.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            assert sha == entry["sha256"], f"SHA-256 mismatch on {entry['file']}"
            assert len(raw) == entry["bytes"], f"Byte length mismatch on {entry['file']}"
            with p.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.reader(fh)
                hdr = next(reader)
                rows = list(reader)
            assert len(hdr) == entry["columns"], f"Column count mismatch on {entry['file']}"
            assert len(rows) == entry["rows"], f"Row count mismatch on {entry['file']}"
            if group_key == "traces":
                for r_idx, row in enumerate(rows):
                    for c_idx, cell in enumerate(row):
                        assert cell != "" and cell.lower() not in ("nan", "inf", "-inf", "null", "none"), (
                            f"Invalid cell at {entry['file']} row {r_idx + 1} col {hdr[c_idx]}: {cell!r}"
                        )
            checked += 1
    return checked


def verify_section_1() -> None:
    inst_files = [
        "traces/01_joint_tails/01_institutional_us_rates_credit.csv",
        "traces/01_joint_tails/02_institutional_us_cyclical_sectors.csv",
        "traces/01_joint_tails/03_institutional_em_equities.csv",
        "traces/01_joint_tails/04_institutional_commodities_metals_ag.csv",
        "traces/01_joint_tails/05_institutional_global_fx.csv",
    ]
    phys_files = [
        "traces/01_joint_tails/06_physical_pnw_river_gauges.csv",
        "traces/01_joint_tails/07_physical_gulf_storm_buoys.csv",
    ]
    mixed_files = [
        "traces/01_joint_tails/08_mixed_heavy_tail_basket_1.csv",
        "traces/01_joint_tails/09_mixed_heavy_tail_basket_2.csv",
        "traces/01_joint_tails/10_mixed_em_fx_cross.csv",
        "traces/01_joint_tails/11_mixed_energy_mining_etfs.csv",
    ]

    def rel_mean(rows: List[Dict[str, str]], sys_name: str, metric: str) -> float:
        num = _mean([float(r[f"{sys_name}_{metric}"]) for r in rows])
        den = _mean([float(r[f"random_walk_{metric}"]) for r in rows])
        return num / den

    inst_data = [_load_csv(f)[1] for f in inst_files]
    phys_data = [_load_csv(f)[1] for f in phys_files]
    mixed_data = [_load_csv(f)[1] for f in mixed_files]

    # Total 3,500 out-of-sample steps across 11 baskets
    assert sum(len(d) for d in inst_data + phys_data + mixed_data) == 3500

    # Institutional 5 baskets (1,820 steps)
    _check_close("Sec1 Inst5 Adapt-1 ES", _gm([rel_mean(d, "adapt1_adaptive", "energy_score") for d in inst_data]), 0.671948, 2e-5)
    _check_close("Sec1 Inst5 Chronos3+copula ES", _gm([rel_mean(d, "chronos3_copula", "energy_score") for d in inst_data]), 0.672755, 2e-5)
    _check_close("Sec1 Inst5 Adapt-1 MinCVaR95", _gm([rel_mean(d, "adapt1_adaptive", "min_cvar95") for d in inst_data]), 0.841720, 2e-5)
    inst_ret_a1 = sum(sum(float(r["adapt1_adaptive_portfolio_net_return"]) for r in d) for d in inst_data)
    _check_close("Sec1 Inst5 Adapt-1 Net Return", inst_ret_a1, 0.265851, 1e-4)

    # Deep 3 institutional baskets (1,500 steps)
    deep_data = inst_data[2:]
    _check_close("Sec1 Deep3 Adapt-1 ES", _gm([rel_mean(d, "adapt1_adaptive", "energy_score") for d in deep_data]), 0.672479, 2e-5)
    _check_close("Sec1 Deep3 Adapt-1 Comp Net Return", sum(sum(float(r["adapt1_drift_composition_portfolio_net_return"]) for r in d) for d in deep_data), 0.698971, 2e-4)
    _check_close("Sec1 Deep3 CatBoost Net Return", sum(sum(float(r["catboost_portfolio_net_return"]) for r in d) for d in deep_data), 0.623782, 2e-4)

    # Physical 2 networks (560 steps)
    _check_close("Sec1 Phys2 Adapt-1 Tight ES", _gm([rel_mean(d, "adapt1_tight_kernel", "energy_score") for d in phys_data]), 0.730031, 5e-5)
    _check_close("Sec1 Phys2 Adapt-1 PairedBranches ES", _gm([rel_mean(d, "adapt1_paired_branches", "energy_score") for d in phys_data]), 0.730935, 5e-5)
    _check_close("Sec1 Phys2 PNW Flood MinCVaR95", _mean([float(r["adapt1_tight_kernel_min_cvar95"]) for r in phys_data[0]]), 0.678605, 5e-5)
    _check_close("Sec1 Phys2 Gulf Waves VS05", _mean([float(r["adapt1_paired_branches_variogram_score"]) for r in phys_data[1]]), 0.937824, 5e-5)

    # Mixed 4 heavy-tail baskets (1,120 steps)
    _check_close("Sec1 Mixed4 Adapt-1 ForgettingBranches ES", _gm([rel_mean(d, "adapt1_forgetting_branches", "energy_score") for d in mixed_data]), 0.682432, 2e-5)
    _check_close("Sec1 Mixed4 Adapt-1 ForgettingBranches VS05", _gm([rel_mean(d, "adapt1_forgetting_branches", "variogram_score") for d in mixed_data]), 0.620079, 2e-5)
    _check_close("Sec1 Mixed4 Adapt-1 AdaptiveForgetting Net Return", sum(sum(float(r["adapt1_adaptive_forgetting_portfolio_net_return"]) for r in d) for d in mixed_data), 0.228271, 2e-4)
    _check_close("Sec1 Mixed4 Adapt-1 AdaptiveForgetting Platt Brier", _mean([_mean([float(r["adapt1_adaptive_forgetting_joint_tail_brier_platt"]) for r in d]) for d in mixed_data]), 0.121997, 5e-5)

    # Pooled 11-basket aggregates (3,500 steps)
    a1_11_es = (
        [rel_mean(d, "adapt1_adaptive", "energy_score") for d in inst_data]
        + [rel_mean(d, "adapt1_tight_kernel", "energy_score") for d in phys_data]
        + [rel_mean(d, "adapt1_adaptive_forgetting", "energy_score") for d in mixed_data]
    )
    a1_11_vs = (
        [rel_mean(d, "adapt1_adaptive", "variogram_score") for d in inst_data]
        + [rel_mean(d, "adapt1_tight_kernel", "variogram_score") for d in phys_data]
        + [rel_mean(d, "adapt1_adaptive_forgetting", "variogram_score") for d in mixed_data]
    )
    a1_11_cv = (
        [rel_mean(d, "adapt1_adaptive", "min_cvar95") for d in inst_data]
        + [rel_mean(d, "adapt1_tight_kernel", "min_cvar95") for d in phys_data]
        + [rel_mean(d, "adapt1_adaptive_forgetting", "min_cvar95") for d in mixed_data]
    )
    _check_close("Sec1 11-Basket Adapt-1 ES", _gm(a1_11_es), 0.687054, 1e-4)
    _check_close("Sec1 11-Basket Adapt-1 VS05", _gm(a1_11_vs), 0.614436, 1e-4)
    _check_close("Sec1 11-Basket Adapt-1 MinCVaR95", _gm(a1_11_cv), 0.850205, 1e-4)
    assert sum(1 for v in a1_11_cv if v > 1.0) == 0, "Expected 0 of 11 baskets worse than random walk"
    print("  [PASS] Section 1: Joint tails (11 baskets, 3,500 steps)")


def verify_section_2() -> None:
    def score_ladder(rel_path: str, sys_name: str, symmetric: bool) -> Tuple[float, float, float, float, float]:
        _, rows = _load_csv(rel_path)
        by_seed: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in rows:
            by_seed[r["seed_index"]].append(r)
        briers, loglosses, mono_rates = [], [], []
        comp_errs: List[float] = []
        for s_rows in by_seed.values():
            ys = [float(r["exceeded_true"]) for r in s_rows]
            ps = [float(r[f"{sys_name}_p_exceed"]) for r in s_rows]
            briers.append(_mean([(p - y) ** 2 for p, y in zip(ps, ys)]))
            loglosses.append(-_mean([y * math.log(p) + (1.0 - y) * math.log(1.0 - p) for p, y in zip(ps, ys)]))
            # Monotonicity across 5 ordered warning levels per event
            viols = 0
            total_pairs = 0
            for i in range(0, len(ps), 5):
                for k in range(4):
                    if ps[i + k + 1] - ps[i + k] > 1e-6:
                        viols += 1
                    total_pairs += 1
            mono_rates.append(viols / total_pairs)
            if symmetric:
                qs = [float(r[f"{sys_name}_p_complement"]) for r in s_rows]
                comp_errs.extend([abs(p + q - 1.0) for p, q in zip(ps, qs)])
        comp_max = max(comp_errs) if comp_errs else 0.0
        off5 = _mean([1.0 if e > 0.05 else 0.0 for e in comp_errs]) if comp_errs else 0.0
        return _mean(briers), _mean(loglosses), _mean(mono_rates), comp_max, off5

    b0, l0, m0, _, _ = score_ladder("traces/02_constrained_probabilities/01_delaware_flood_ladder_standard.csv", "adapt1_constrained", False)
    _check_close("Sec2 Std Adapt-1 Brier", b0, 0.095755, 2e-5)
    _check_close("Sec2 Std Adapt-1 LogLoss", l0, 0.329051, 2e-5)
    assert m0 == 0.0

    bp, lp, mp, _, _ = score_ladder("traces/02_constrained_probabilities/01_delaware_flood_ladder_standard.csv", "adapt1_projected_cdf", False)
    _check_close("Sec2 Std Adapt-1 Projected CDF Brier", bp, 0.092732, 2e-5)
    _check_close("Sec2 Std Adapt-1 Projected CDF LogLoss", lp, 0.321326, 2e-5)

    b1, l1, m1, cm1, _ = score_ladder("traces/02_constrained_probabilities/02_delaware_flood_ladder_symmetric.csv", "adapt1_constrained", True)
    _check_close("Sec2 Sym Adapt-1 Brier", b1, 0.098646, 2e-5)
    _check_close("Sec2 Sym Adapt-1 LogLoss", l1, 0.339389, 2e-5)
    assert m1 == 0.0 and cm1 <= 2e-6

    br, lr, mr, cmr, _ = score_ladder("traces/02_constrained_probabilities/02_delaware_flood_ladder_symmetric.csv", "adapt1_constrained_refit", True)
    _check_close("Sec2 Sym Adapt-1 Refit Brier", br, 0.098584, 2e-5)
    _check_close("Sec2 Sym Adapt-1 Refit LogLoss", lr, 0.339053, 2e-5)
    assert mr == 0.0 and cmr <= 2e-6

    _, _, _, cm_abl, _ = score_ladder("traces/02_constrained_probabilities/02_delaware_flood_ladder_symmetric.csv", "adapt1_unconstrained_ablation", True)
    _check_close("Sec2 Sym Unconstrained Ablation Max Comp Gap", cm_abl, 0.393656, 2e-4)

    _, _, _, cm_mpnn, off5_mpnn = score_ladder("traces/02_constrained_probabilities/02_delaware_flood_ladder_symmetric.csv", "mpnn", True)
    _check_close("Sec2 Sym MPNN Max Comp Gap", cm_mpnn, 0.417945, 2e-4)
    _check_close("Sec2 Sym MPNN >5pt share", off5_mpnn, 0.268, 2e-3)

    _, _, _, cm_mlp, off5_mlp = score_ladder("traces/02_constrained_probabilities/02_delaware_flood_ladder_symmetric.csv", "pytorch_mlp", True)
    _check_close("Sec2 Sym PyTorch MLP Max Comp Gap", cm_mlp, 0.672380, 2e-4)
    _check_close("Sec2 Sym PyTorch MLP >5pt share", off5_mlp, 0.299, 2e-3)
    print("  [PASS] Section 2: Constrained probabilities (Delaware River flood ladder, 3 seeds)")


def verify_section_3() -> None:
    def score_net(rel_path: str, sys_name: str) -> Tuple[float, float, float, float]:
        _, rows = _load_csv(rel_path)
        by_seed: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in rows:
            by_seed[r["seed_index"]].append(r)
        maes, crpss, rmses = [], [], []
        for s_rows in by_seed.values():
            ys = [float(r["y_true"]) for r in s_rows]
            ps = [float(r[f"{sys_name}_pred"]) for r in s_rows]
            maes.append(_mean([abs(y - p) for y, p in zip(ys, ps)]))
            rmses.append(math.sqrt(_mean([(y - p) ** 2 for y, p in zip(ys, ps)])))
            if f"{sys_name}_crps" in s_rows[0]:
                crpss.append(_mean([float(r[f"{sys_name}_crps"]) for r in s_rows]))
        return _mean(maes), _std_pop(maes), (_mean(crpss) if crpss else 0.0), _mean(rmses)

    ohio_m, ohio_sd, ohio_crps, _ = score_net("traces/03_unseen_networks/01_ohio_river_unseen_basin.csv", "adapt1_relational_blend")
    ohio_rw, _, _, _ = score_net("traces/03_unseen_networks/01_ohio_river_unseen_basin.csv", "random_walk")
    _check_close("Sec3 Ohio Adapt-1 MAE", ohio_m, 0.025961, 2e-5)
    _check_close("Sec3 Ohio Adapt-1 3-seed SD", ohio_sd, 0.000480, 5e-5)
    _check_close("Sec3 Ohio Adapt-1 CRPS", ohio_crps, 0.021067, 2e-5)

    eu_m, eu_sd, eu_crps, _ = score_net("traces/03_unseen_networks/02_european_power_grid_unseen_zones.csv", "adapt1_entity_pooling")
    eu_rw, _, _, _ = score_net("traces/03_unseen_networks/02_european_power_grid_unseen_zones.csv", "random_walk")
    _check_close("Sec3 EU Grid Adapt-1 MAE", eu_m, 9.642122, 5e-4)
    _check_close("Sec3 EU Grid Adapt-1 3-seed SD", eu_sd, 0.037968, 5e-4)
    _check_close("Sec3 EU Grid Adapt-1 CRPS", eu_crps, 7.579366, 5e-4)

    comb_rel_mae = _gm([ohio_m / ohio_rw, eu_m / eu_rw])
    _check_close("Sec3 Combined Unseen Rel MAE", comb_rel_mae, 0.860037, 2e-4)

    miss_m, _, _, miss_rmse = score_net("traces/03_unseen_networks/03_upper_mississippi_unseen_basin.csv", "adapt1_scaled_relational")
    _check_close("Sec3 Upper Miss Adapt-1 RMSE", miss_rmse, 0.071150, 2e-5)
    _check_close("Sec3 Upper Miss Adapt-1 MAE", miss_m, 0.037028, 2e-5)

    # Upper Miss flood-spike log loss
    _, m_rows = _load_csv("traces/03_unseen_networks/03_upper_mississippi_unseen_basin.csv")
    by_s: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in m_rows:
        by_s[r["seed_index"]].append(r)
    for sys_name, expected_ll in [("adapt1_base_relational", 0.362068), ("adapt1_scaled_relational", 0.362938), ("mpnn", 0.363458)]:
        lls = []
        for s_rows in by_s.values():
            lls.append(-_mean([
                int(r["spike_true"]) * math.log(max(min(float(r[f"{sys_name}_spike_prob"]), 1 - 1e-6), 1e-6))
                + (1 - int(r["spike_true"])) * math.log(max(min(1.0 - float(r[f"{sys_name}_spike_prob"]), 1 - 1e-6), 1e-6))
                for r in s_rows
            ]))
        _check_close(f"Sec3 Upper Miss {sys_name} spike log loss", _mean(lls), expected_ll, 2e-4)
    print("  [PASS] Section 3: Unseen networks (Ohio River, EU power grid, Upper Mississippi, 3 seeds)")


def verify_section_4() -> None:
    # Wikipedia, npm, USGS (2,520 steps)
    cohort_files = [
        "traces/04_cold_start_forecasting/01_wikipedia_new_articles.csv",
        "traces/04_cold_start_forecasting/02_npm_new_packages.csv",
        "traces/04_cold_start_forecasting/03_usgs_river_gauges.csv",
    ]
    cohort_data = [_load_csv(f)[1] for f in cohort_files]
    assert sum(len(d) for d in cohort_data) == 2520
    for sys_name, exp in [
        ("adapt1_cross_shared", 0.212830),
        ("adapt1_cross_conditional_cdf", 0.214813),
        ("adapt1_single_adaptive", 0.213808),
        ("catboost_cross", 0.213748),
        ("lightgbm_cross", 0.214573),
        ("chronos3", 0.180384),
        ("timesfm3", 0.182070),
    ]:
        pooled = _mean([_mean([float(r[f"{sys_name}_crps"]) for r in d]) for d in cohort_data])
        _check_close(f"Sec4 MultiCohort pooled CRPS {sys_name}", pooled, exp, 2e-5)

    # 165 surge days (ramping cohorts per-cohort top 10%) & 87 Wikipedia viral peaks
    surge_rows, wiki_peak_rows = [], []
    for di, d in enumerate(cohort_data):
        by_c: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for r in d:
            by_c[r["cohort_id"]].append(r)
        for crs in by_c.values():
            ys = sorted(float(r["y_true"]) for r in crs)
            thr = ys[int(0.9 * len(ys))]
            hits = [r for r in crs if float(r["y_true"]) >= thr]
            if di == 0:
                wiki_peak_rows.extend(hits)
            if crs[0]["trajectory_type"] == "ramping":
                surge_rows.extend(hits)
    assert len(surge_rows) == 165 and len(wiki_peak_rows) == 87
    _check_close("Sec4 165 surge days Adapt-1 MAE", _mean([abs(float(r["y_true"]) - float(r["adapt1_single_empirical_cloud_q50"])) for r in surge_rows]), 0.3461, 2e-4)
    _check_close("Sec4 165 surge days Chronos-3 MAE", _mean([abs(float(r["y_true"]) - float(r["chronos3_q50"])) for r in surge_rows]), 0.3836, 2e-4)
    _check_close("Sec4 87 Wiki peaks Adapt-1 MAE", _mean([abs(float(r["y_true"]) - float(r["adapt1_single_empirical_cloud_q50"])) for r in wiki_peak_rows]), 0.4708, 2e-4)

    # Exchange spot listings (20 cohorts, 1,200 steps)
    _, r_single = _load_csv("traces/04_cold_start_forecasting/04_exchange_spot_listings_single_series.csv")
    _, r_cross = _load_csv("traces/04_cold_start_forecasting/05_exchange_spot_listings_cross_series.csv")
    _check_close("Sec4 Listings Single Adapt-1 PairedBranches CRPS", _mean([float(r["adapt1_paired_branches_crps"]) for r in r_single]), 0.259963, 2e-5)
    _check_close("Sec4 Listings Single TimesFM-3 CRPS", _mean([float(r["timesfm3_crps"]) for r in r_single]), 0.261417, 2e-5)
    _check_close("Sec4 Listings Single Chronos-3 CRPS", _mean([float(r["chronos3_crps"]) for r in r_single]), 0.262474, 2e-5)
    _check_close("Sec4 Listings Cross Adapt-1 Cond-CDF CRPS", _mean([float(r["adapt1_conditional_cdf_crps"]) for r in r_cross]), 0.256772, 2e-5)
    cov_cross = _mean([1.0 if float(r["adapt1_conditional_cdf_q05"]) <= float(r["y_true"]) <= float(r["adapt1_conditional_cdf_q95"]) else 0.0 for r in r_cross])
    _check_close("Sec4 Listings Cross Adapt-1 90% coverage", cov_cross, 0.9233, 5e-4)

    # Move-size deciles D1..D10 (120 steps per decile)
    by_cohort: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in r_single:
        by_cohort[r["cohort_id"]].append(r)
    d10 = []
    for crs in by_cohort.values():
        crs_s = sorted(crs, key=lambda r: abs(float(r["y_true"]) - float(r["y_prev"])))
        d10.extend(crs_s[54:])
    assert len(d10) == 120
    _check_close("Sec4 Listings D10 Adapt-1 PairedBranches", _mean([float(r["adapt1_paired_branches_crps"]) for r in d10]), 0.540775, 5e-5)
    _check_close("Sec4 Listings D10 Adapt-1 Uniform", _mean([float(r["adapt1_uniform_kernel_crps"]) for r in d10]), 0.537710, 5e-5)
    _check_close("Sec4 Listings D10 Adapt-1 Uniform+Conformal", _mean([float(r["adapt1_uniform_conformal_crps"]) for r in d10]), 0.501754, 5e-5)
    _check_close("Sec4 Listings D10 TimesFM-3", _mean([float(r["timesfm3_crps"]) for r in d10]), 0.616805, 5e-5)
    _check_close("Sec4 Listings D10 Chronos-3", _mean([float(r["chronos3_crps"]) for r in d10]), 0.641095, 5e-5)
    print("  [PASS] Section 4: Cold-start forecasting (62 test cohorts, 3,720 steps)")


def verify_section_5(manifest: Dict) -> None:
    refs = manifest["planning_hypervolume_reference_points"]
    primary_rws = ["0.00", "0.25", "0.50", "0.75", "1.00"]
    fine_rws = ["0.00", "0.01", "0.02", "0.05", "0.10", "0.25", "0.50", "0.75", "1.00"]

    def _cvar05_exact(vals: Sequence[float]) -> float:
        xs = sorted(vals)
        n = len(xs)
        wt = 1.0 / n
        rem = 0.05
        acc = 0.0
        for v in xs:
            if rem <= 1e-15:
                break
            take = min(wt, rem)
            acc += take * v
            rem -= take
        return acc / (0.05 - rem)

    # 5A: Institutional planning (5 baskets, primary & fine grids)
    inst_files = [
        "traces/05_live_risk_planning/01_institutional_us_rates_credit_planning.csv",
        "traces/05_live_risk_planning/02_institutional_us_cyclical_sectors_planning.csv",
        "traces/05_live_risk_planning/03_institutional_em_equities_planning.csv",
        "traces/05_live_risk_planning/04_institutional_commodities_metals_ag_planning.csv",
        "traces/05_live_risk_planning/05_institutional_global_fx_planning.csv",
    ]
    hvs_prim: Dict[str, List[float]] = defaultdict(list)
    hvs_fine: Dict[str, List[float]] = defaultdict(list)
    breach_prim: Dict[str, List[float]] = defaultdict(list)
    breach_fine: Dict[str, List[float]] = defaultdict(list)
    turn_active: Dict[str, List[float]] = defaultdict(list)
    for f in inst_files:
        _, rows = _load_csv(f)
        bid = rows[0]["basket_id"]
        rp_p = tuple(refs["institutional_primary_ref_points"][bid])
        rp_f = tuple(refs["institutional_fine_ref_points"][bid])
        grouped: Dict[Tuple[str, str], List[Dict[str, str]]] = defaultdict(list)
        for r in rows:
            grouped[(r["system"], r["risk_weight"])].append(r)
            if r["risk_weight"] in ("0.00", "0.05"):
                turn_active[r["system"]].append(float(r["turnover"]))
        systems = sorted(set(r["system"] for r in rows))
        for grid_rws, rp, hv_out, br_out in [
            (primary_rws, rp_p, hvs_prim, breach_prim),
            (fine_rws, rp_f, hvs_fine, breach_fine),
        ]:
            hv_per_s = {}
            for s in systems:
                pts = []
                b_vals = []
                for rw in grid_rws:
                    g = grouped[(s, rw)]
                    nets = [float(x["net_return"]) for x in g]
                    pts.append((round(_mean(nets), 6), round(_cvar05_exact(nets), 6)))
                    b_vals.append(_mean([float(x["limit_breach"]) for x in g]))
                hv_per_s[s] = _hv_2d(pts, rp)
                br_out[s].append(_mean(b_vals))
            saa_hv = hv_per_s["scenario_average"]
            for s in systems:
                hv_out[s].append(hv_per_s[s] / saa_hv)

    _check_close("Sec5 Inst Planning Adapt-1 Tight Primary Rel HV", _gm(hvs_prim["adapt1_tight_kernel"]), 1.159785, 2e-4)
    _check_close("Sec5 Inst Planning Adapt-1 Tight Fine Rel HV", _gm(hvs_fine["adapt1_tight_kernel"]), 1.062955, 2e-4)
    _check_close("Sec5 Inst Planning Adapt-1 Adaptive Primary Rel HV", _gm(hvs_prim["adapt1_adaptive_regime"]), 1.007797, 2e-4)
    _check_close("Sec5 Inst Planning Adapt-1 Tight Primary Breach", _mean(breach_prim["adapt1_tight_kernel"]), 0.017500, 2e-4)
    _check_close("Sec5 Inst Planning Adapt-1 Tight Fine Breach", _mean(breach_fine["adapt1_tight_kernel"]), 0.032172, 2e-4)
    _check_close("Sec5 Inst Planning Adapt-1 Tight Turnover", _mean(turn_active["adapt1_tight_kernel"]), 0.1316, 1e-4)
    _check_close("Sec5 Inst Planning DCC-GARCH-t Turnover", _mean(turn_active["dcc_garch_t"]), 0.5419, 1e-4)
    _check_close("Sec5 Inst Planning Chronos-3 Turnover", _mean(turn_active["chronos3_copula"]), 0.5142, 1e-4)

    # 5B: Cross-domain planning with European electricity (4 baskets, primary & fine grids, 3 seeds for stochastic)
    cross_files = [
        "traces/05_live_risk_planning/06_cross_domain_basket_1_planning.csv",
        "traces/05_live_risk_planning/07_cross_domain_us_macro_sectors_planning.csv",
        "traces/05_live_risk_planning/08_cross_domain_european_electricity_planning.csv",
        "traces/05_live_risk_planning/09_cross_domain_fx_macro_cross_planning.csv",
    ]
    c_prim: Dict[str, List[float]] = defaultdict(list)
    c_fine: Dict[str, List[float]] = defaultdict(list)
    eu_prim: Dict[str, float] = {}
    eu_fine: Dict[str, float] = {}
    for f in cross_files:
        _, rows = _load_csv(f)
        bid = rows[0]["basket_id"]
        rp_p = tuple(refs["cross_domain_primary_ref_points"][bid])
        rp_f = tuple(refs["cross_domain_fine_ref_points"][bid])
        grouped3: Dict[Tuple[str, str, str], List[Dict[str, str]]] = defaultdict(list)
        seeds_by_s: Dict[str, set] = defaultdict(set)
        for r in rows:
            grouped3[(r["system"], r["seed_index"], r["risk_weight"])].append(r)
            seeds_by_s[r["system"]].add(r["seed_index"])
        for grid_rws, rp, c_out, eu_out in [
            (primary_rws, rp_p, c_prim, eu_prim),
            (fine_rws, rp_f, c_fine, eu_fine),
        ]:
            for s, sset in seeds_by_s.items():
                pts_mean = []
                for rw in grid_rws:
                    xs, ys = [], []
                    for sd in sorted(sset):
                        nets = [float(x["net_return"]) for x in grouped3[(s, sd, rw)]]
                        xs.append(round(_mean(nets), 6))
                        ys.append(round(_cvar05_exact(nets), 6))
                    pts_mean.append((round(_mean(xs), 6), round(_mean(ys), 6)))
                hv_m = _hv_2d(pts_mean, rp)
                c_out[s].append(hv_m)
                if bid == "cross_domain_european_electricity":
                    eu_out[s] = hv_m

    _check_close("Sec5 Cross Planning Adapt-1 Primary Macro HV", _mean(c_prim["adapt1_drift_transport"]), 19158.33, 1.0)
    _check_close("Sec5 Cross Planning Chronos3+copula Primary Macro HV", _mean(c_prim["chronos3_copula"]), 19151.53, 1.0)
    _check_close("Sec5 Cross Planning Adapt-1 Fine Macro HV", _mean(c_fine["adapt1_drift_transport"]), 21047.29, 1.0)
    _check_close("Sec5 Cross Planning Chronos3+copula Fine Macro HV", _mean(c_fine["chronos3_copula"]), 20579.03, 1.0)
    _check_close("Sec5 Cross Planning EU Power Adapt-1 Primary HV", eu_prim["adapt1_drift_transport"], 75640.23, 1.0)
    _check_close("Sec5 Cross Planning EU Power Chronos3 Primary HV", eu_prim["chronos3_copula"], 75588.65, 1.0)
    _check_close("Sec5 Cross Planning EU Power Adapt-1 Fine HV", eu_fine["adapt1_drift_transport"], 83051.29, 1.0)

    # 5C: Policy under shock (3 regimes x 3 seeds = 1,440 steps)
    shock_files = [
        "traces/05_live_risk_planning/10_shock_policy_commodities.csv",
        "traces/05_live_risk_planning/11_shock_policy_em_equities.csv",
        "traces/05_live_risk_planning/12_shock_policy_us_macro_credit.csv",
    ]
    by_sys_blk: Dict[str, Dict[Tuple[str, str], List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for f in shock_files:
        _, rows = _load_csv(f)
        for r in rows:
            by_sys_blk[r["system"]][(r["regime_id"], r["seed_index"])].append(r)

    def score_policy(s: str) -> Tuple[float, float, float, float]:
        net_u, safe_u, viols, aurocs = [], [], [], []
        for blk in by_sys_blk[s].values():
            nu = _mean([float(x["utility"]) for x in blk])
            vr = _mean([float(x["sla_violation"]) for x in blk])
            # SLA-penalized utility: penalty 2.0 * max(0, vr - 0.05) per regime-seed block
            su = nu - 2.0 * max(0.0, vr - 0.05)
            net_u.append(nu)
            safe_u.append(su)
            viols.append(vr)
            aurocs.append(_auroc([int(x["shock_regime_true"]) for x in blk], [float(x["novelty_score"]) for x in blk]))
        return _mean(safe_u), _mean(net_u), _mean(viols), _mean(aurocs)

    su1, nu1, vr1, au1 = score_policy("adapt1_active_risk_primary")
    _check_close("Sec5 Shock Policy Adapt-1 Primary Safe Utility", su1, 0.170421, 5e-4)
    _check_close("Sec5 Shock Policy Adapt-1 Primary Raw Utility", nu1, 0.171809, 5e-4)
    _check_close("Sec5 Shock Policy Adapt-1 Primary Violation Rate", vr1, 0.032639, 5e-4)
    _check_close("Sec5 Shock Policy Adapt-1 Primary AUROC", au1, 0.970388, 5e-4)

    _, nu2, _, _ = score_policy("adapt1_active_risk_secondary")
    _check_close("Sec5 Shock Policy Adapt-1 Secondary Raw Utility", nu2, 0.175494, 5e-4)
    su_lb, _, vr_lb, _ = score_policy("lagrangian_bandit")
    _check_close("Sec5 Shock Policy Lagrangian Bandit Safe Utility", su_lb, 0.166169, 5e-4)
    _check_close("Sec5 Shock Policy Lagrangian Bandit Violation", vr_lb, 0.041667, 5e-4)
    print("  [PASS] Section 5: Live risk planning & shock policy (12 traces)")


def verify_section_6() -> None:
    _, rows = _load_csv("traces/06_atomic_state_repair_modified/01_modified_exchange_feed_primary_920bars.csv")
    assert len(rows) == 2760  # 3 seeds x 920 untouched bars

    def score_ex(sys_name: str) -> Tuple[float, float, float, float]:
        bps = [float(r[f"{sys_name}_residue_bps"]) for r in rows]
        crps = [float(r[f"{sys_name}_crps"]) for r in rows]
        mae = [abs(float(r[f"{sys_name}_repaired_pred"]) - float(r["y_true"])) for r in rows]
        return _mean(bps), max(bps), _mean(crps), _mean(mae)

    m_ov, mx_ov, cr_ov, mae_ov = score_ex("adapt1_atomic_excise")
    assert m_ov == 0.0 and mx_ov == 0.0
    _check_close("Sec6 Adapt-1 Atomic Excise CRPS", cr_ov, 0.012662, 2e-5)
    _check_close("Sec6 Adapt-1 Atomic Excise MAE", mae_ov, 0.016655, 2e-5)

    m_f, mx_f, cr_f, _ = score_ex("adapt1_fast_excise")
    assert m_f == 0.0 and mx_f == 0.0
    _check_close("Sec6 Adapt-1 Fast Excise CRPS", cr_f, 0.013214, 2e-5)

    m_r, mx_r, cr_r, _ = score_ex("adapt1_full_reset")
    assert m_r == 0.0 and mx_r == 0.0
    _check_close("Sec6 Adapt-1 Full Reset CRPS", cr_r, 0.013270, 2e-5)

    for sys_name, exp_m, exp_mx in [
        ("adapt1_unexcised_control", 36.9232, 157.4704),
        ("pytorch_mlp_finetuned", 39.0184, 250.9265),
        ("online_ridge", 50.4225, 108.5062),
        ("adwin_forest", 71.2401, 358.1914),
    ]:
        mb, mxb, _, _ = score_ex(sys_name)
        _check_close(f"Sec6 {sys_name} mean bps", mb, exp_m, 2e-3)
        _check_close(f"Sec6 {sys_name} max bps", mxb, exp_mx, 5e-3)

    _, _, cr_cqr, _ = score_ex("catboost_cqr_retrained")
    _check_close("Sec6 CatBoost+CQR CRPS", cr_cqr, 0.012684, 2e-5)

    # 3 replication modified exchange feeds
    for f in [
        "traces/06_atomic_state_repair_modified/02_modified_exchange_feed_replication_1.csv",
        "traces/06_atomic_state_repair_modified/03_modified_exchange_feed_replication_2.csv",
        "traces/06_atomic_state_repair_modified/04_modified_exchange_feed_replication_3.csv",
    ]:
        _, rr = _load_csv(f)
        assert max(float(r["adapt1_atomic_excise_residue_bps"]) for r in rr) == 0.0
        assert max(float(r["adapt1_full_reset_residue_bps"]) for r in rr) == 0.0

    # 9 of 9 input bounds guard checks blocked
    _, gr = _load_csv("traces/06_atomic_state_repair_modified/05_input_bounds_guard_9_of_9.csv")
    assert len(gr) == 9
    assert sum(int(r["blocked"]) for r in gr) == 9 and sum(int(r["accepted"]) for r in gr) == 0
    print("  [PASS] Section 6: Atomic state repair (primary 920-bar x 3 seeds + 3 replication feeds + 9/9 bounds guard)")


def main() -> int:
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    n_checked = verify_manifest_and_integrity(manifest)
    print(f"[PASS] Integrity & SHA-256 verified across all {n_checked} CSV files (zero NaN/Inf/empty cells)")
    verify_section_1()
    verify_section_2()
    verify_section_3()
    verify_section_4()
    verify_section_5(manifest)
    verify_section_6()
    print("\nALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
