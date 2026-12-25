"""Tier 3 zero-DFT ML upgrades for v11:
1. 32-element LOEO per-element MAE table (Delta-ExtraTrees vs raw MACE),
   exact two-sided binomial sign test, paired bootstrap 95% CI, and pooled R^2 diagnosis.
2. Out-of-fold (5-fold GroupKFold by composition_unordered) permutation importance
   for Delta-ExtraTrees across all 364 starts.
3. Direct ranking ablation on the 15 validation systems (n=15 and Val 2 n=11)
   comparing raw MACE, 3-model mean, weighted mean, Delta-GPR, Delta-SVR,
   Delta-ET, Pairwise ET, and Elemental-only ET.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

REPO = Path(__file__).resolve().parent.parent
A = REPO / "Supplement"
OUT = Path(__file__).resolve().parent / "ml_upgrades.json"

FEATS = [
    "dE_omat", "dE_chgnet", "dE_m3gnet", "dE_mean3", "dE_std3",
    "dE_omat_minus_chgnet", "dE_omat_minus_m3gnet", "dE_chgnet_minus_m3gnet",
    "omat_rel_min", "omat_sys_mean", "omat_sys_std",
    "chg_rel_min", "m3g_rel_min", "mean3_rel_min",
    "mace_H_M1", "mace_H_M2", "mace_H_Si", "mace_H_M_min",
    "mace_MM_clean", "mace_MM_H", "mace_dMM", "mace_is_SiH",
    "abs_mag_clean_muB", "is_magnetic_clean",
    "sum_Z", "absdiff_Z", "sum_X", "absdiff_X",
    "sum_ie", "absdiff_ie", "sum_rad", "absdiff_rad",
    "sum_d_elec", "absdiff_d_elec", "sum_group", "absdiff_group",
    "start_Si_top", "start_TM1_top", "start_TM2_top", "start_bridge",
]

ELEM_FEATS = [
    "sum_Z", "absdiff_Z", "sum_X", "absdiff_X",
    "sum_ie", "absdiff_ie", "sum_rad", "absdiff_rad",
    "sum_d_elec", "absdiff_d_elec", "sum_group", "absdiff_group",
    "start_Si_top", "start_TM1_top", "start_TM2_top", "start_bridge",
]


def top2_recovery(df: pd.DataFrame, score_col: str, near_tol: float = 0.05) -> dict:
    exact = 0
    near = 0
    gaps = []
    misses = []
    for sys_id, g in df.groupby("system"):
        g_true = g.sort_values("dE_H_eV")
        true_min = float(g_true["dE_H_eV"].iloc[0])
        top2 = g.sort_values(score_col).head(2)
        best_picked = float(top2["dE_H_eV"].min())
        gap = best_picked - true_min
        gaps.append(gap)
        if abs(gap) < 1e-9:
            exact += 1
        if gap <= near_tol + 1e-9:
            near += 1
        else:
            misses.append(sys_id)
    return {
        "n": int(len(gaps)),
        "exact": int(exact),
        "near": int(near),
        "mean_gap_eV": round(float(np.mean(gaps)), 4),
        "misses": sorted(misses),
    }


def main() -> None:
    tr = pd.read_csv(A / "train.csv")
    cp = pd.read_csv(A / "corrected_predictions.csv")
    # Combine all 364 starts (304 core + 60 validation)
    common = [c for c in ["job", "system", "composition_unordered", "dE_H_eV"] + FEATS if c in tr.columns and c in cp.columns]
    df_all = pd.concat([tr[common], cp[common]], ignore_index=True)
    # Parse elements from system name (M1_M2_Si)
    df_all["m1"] = df_all["system"].apply(lambda s: s.split("_")[0])
    df_all["m2"] = df_all["system"].apply(lambda s: s.split("_")[1])
    elements = sorted(set(df_all["m1"]).union(set(df_all["m2"])))

    # 1. Exact 32-element LOEO (predict residual y - dE_omat)
    loeo_rows = []
    oof_et = np.zeros(len(df_all))
    oof_cnt = np.zeros(len(df_all))
    for el in elements:
        is_te = (df_all["m1"] == el) | (df_all["m2"] == el)
        tr_df = df_all[~is_te]
        te_df = df_all[is_te]
        X_tr = tr_df[FEATS].fillna(tr_df[FEATS].median())
        X_te = te_df[FEATS].fillna(tr_df[FEATS].median())
        y_res_tr = tr_df["dE_H_eV"].values - tr_df["dE_omat"].values
        model = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1)
        model.fit(X_tr, y_res_tr)
        pred_te = te_df["dE_omat"].values + model.predict(X_te)
        y_te = te_df["dE_H_eV"].values
        mace_te = te_df["dE_omat"].values
        mae_et = float(mean_absolute_error(y_te, pred_te))
        mae_mace = float(mean_absolute_error(y_te, mace_te))
        loeo_rows.append({
            "element": el,
            "n_starts": int(len(te_df)),
            "n_systems": int(te_df["system"].nunique()),
            "MAE_MACE_eV": round(mae_mace, 4),
            "MAE_DeltaET_eV": round(mae_et, 4),
            "diff_ET_minus_MACE": round(mae_et - mae_mace, 4),
            "ET_wins": bool(mae_et < mae_mace),
        })
        oof_et[is_te.values] += pred_te
        oof_cnt[is_te.values] += 1

    # Pooled element-averaged predictions (each start appears twice, once per constituent element)
    y_all = df_all["dE_H_eV"].values
    mace_all = df_all["dE_omat"].values
    pred_et_all = oof_et / oof_cnt
    # Also compute flattened (pair-element) pooled metrics across all 728 held-out rows
    el_diffs = np.array([r["diff_ET_minus_MACE"] for r in loeo_rows])
    wins = sum(r["ET_wins"] for r in loeo_rows)
    sign_p = float(stats.binomtest(wins, len(loeo_rows), 0.5).pvalue)

    # Paired bootstrap 95% CI on mean(MAE_ET - MAE_MACE) across the 364 starts (grouped by system!)
    rng = np.random.default_rng(42)
    sys_ids = df_all["system"].unique()
    sys_to_idx = {s: np.where(df_all["system"].values == s)[0] for s in sys_ids}
    abs_et = np.abs(y_all - pred_et_all)
    abs_mace = np.abs(y_all - mace_all)
    boot_diffs = []
    for _ in range(5000):
        sample_sys = rng.choice(sys_ids, size=len(sys_ids), replace=True)
        idx = np.concatenate([sys_to_idx[s] for s in sample_sys])
        boot_diffs.append(float(abs_et[idx].mean() - abs_mace[idx].mean()))
    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))

    # Explain pooled raw MACE R^2 drop (val 60 vs all 364)
    y_val = cp["dE_H_eV"].values
    mace_val = cp["dE_omat"].values
    r2_diag = {
        "val_60_n": int(len(y_val)),
        "val_60_y_std": round(float(np.std(y_val)), 4),
        "val_60_MACE_MAE": round(float(mean_absolute_error(y_val, mace_val)), 4),
        "val_60_MACE_R2": round(float(r2_score(y_val, mace_val)), 4),
        "all_364_n": int(len(y_all)),
        "all_364_y_std": round(float(np.std(y_all)), 4),
        "all_364_MACE_MAE": round(float(mean_absolute_error(y_all, mace_all)), 4),
        "all_364_MACE_R2": round(float(r2_score(y_all, mace_all)), 4),
        "all_364_LOEO_ET_MAE": round(float(mean_absolute_error(y_all, pred_et_all)), 4),
        "all_364_LOEO_ET_R2": round(float(r2_score(y_all, pred_et_all)), 4),
    }

    # 2. Out-of-fold 5-fold GroupKFold permutation importance for Delta-ET on all 364 starts
    gkf = GroupKFold(n_splits=5)
    groups = df_all["composition_unordered"].values
    perm_accum = np.zeros(len(FEATS))
    for tr_i, te_i in gkf.split(df_all, groups=groups):
        X_tr = df_all.iloc[tr_i][FEATS].fillna(df_all.iloc[tr_i][FEATS].median())
        X_te = df_all.iloc[te_i][FEATS].fillna(df_all.iloc[tr_i][FEATS].median())
        y_tr = df_all.iloc[tr_i]["dE_H_eV"].values - df_all.iloc[tr_i]["dE_omat"].values
        y_te = df_all.iloc[te_i]["dE_H_eV"].values - df_all.iloc[te_i]["dE_omat"].values
        m = ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1)
        m.fit(X_tr, y_tr)
        pi = permutation_importance(m, X_te, y_te, scoring="neg_mean_absolute_error", n_repeats=15, random_state=42, n_jobs=-1)
        perm_accum += pi.importances_mean / 5.0
    perm_table = sorted(
        [{"feature": f, "oof_perm_delta_MAE_eV": round(float(v), 5)} for f, v in zip(FEATS, perm_accum)],
        key=lambda x: -x["oof_perm_delta_MAE_eV"],
    )

    # 3. Direct ranking ablation on 15 validation systems (and Val 2 n=11)
    cp_ab = cp.copy()
    cp_ab["Weighted_Mean"] = 0.6 * cp_ab["dE_omat"] + 0.3 * cp_ab["dE_m3gnet"] + 0.1 * cp_ab["dE_chgnet"]
    # Also train Elemental-only ET on 304 core and predict 60 val
    X_tr_el = tr[ELEM_FEATS].fillna(tr[ELEM_FEATS].median())
    X_te_el = cp[ELEM_FEATS].fillna(tr[ELEM_FEATS].median())
    et_el = ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.6, random_state=42, n_jobs=-1)
    et_el.fit(X_tr_el, tr["dE_H_eV"].values)
    cp_ab["Elemental_ET"] = et_el.predict(X_te_el)

    ablation_15 = {}
    ablation_v2 = {}
    val2_df = cp_ab[cp_ab["batch"] == "Batch2"]
    for col, label in [
        ("dE_omat", "Raw MACE"),
        ("dE_m3gnet", "Raw M3GNet"),
        ("dE_chgnet", "Raw CHGNet"),
        ("dE_mean3", "3-Model Mean"),
        ("Weighted_Mean", "Weighted Mean (0.6/0.3/0.1)"),
        ("Delta_ExtraTrees", "Delta-ExtraTrees"),
        ("Delta_GPR_Matern", "Delta-GPR (Matérn)"),
        ("Delta_SVR_RBF", "Delta-SVR (RBF)"),
        ("Pairwise_Rank_ET", "Pairwise ExtraTrees"),
        ("Elemental_ET", "Elemental-only ET"),
    ]:
        ablation_15[label] = top2_recovery(cp_ab, col)
        ablation_v2[label] = top2_recovery(val2_df, col)

    out = {
        "loeo_summary": {
            "n_elements": len(loeo_rows),
            "et_wins": int(wins),
            "binom_sign_test_p": round(sign_p, 5),
            "paired_boot_diff_MAE_mean": round(float(abs_et.mean() - abs_mace.mean()), 4),
            "paired_boot_95ci": [round(ci_lo, 4), round(ci_hi, 4)],
            "mean_per_el_diff": round(float(el_diffs.mean()), 4),
        },
        "loeo_per_element": loeo_rows,
        "r2_diagnosis": r2_diag,
        "oof_permutation_importance_top15": perm_table[:15],
        "oof_permutation_importance_all": perm_table,
        "ablation_val15": ablation_15,
        "ablation_val2_11": ablation_v2,
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT}")
    print("\nLOEO Summary:", out["loeo_summary"])
    print("R2 Diagnosis:", out["r2_diagnosis"])
    print("\nTop 10 OOF Permutation Importance (ΔMAE in eV):")
    for r in perm_table[:10]:
        print(f"  {r['feature']:24s} {r['oof_perm_delta_MAE_eV']:+.5f}")
    print("\nAblation Val 15 (top-2 recovery, exact / near<=0.05):")
    for k, v in ablation_15.items():
        v2 = ablation_v2[k]
        print(f"  {k:28s}: n=15 {v['exact']:2d}/{v['near']:2d} (gap {v['mean_gap_eV']:.3f}) | Val2 {v2['exact']:2d}/{v2['near']:2d}")


if __name__ == "__main__":
    main()
