from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
ROOT=Path(__file__).resolve().parent
TAB_DIR=ROOT/'recomputed'
TAB_DIR.mkdir(exist_ok=True)
COMMON_FEATS = [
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


def top2_recovery(df: pd.DataFrame, score_col: str, tol: float = 0.05) -> tuple[int, int, int]:
    """Returns (hits_w05, hits_exact, n_sys)."""
    h_w05 = h_ex = n = 0
    for _, g in df.groupby("system"):
        g_s = g.sort_values(score_col, ascending=True)
        best_dft = float(g["dE_H_eV"].min())
        picked_min = float(g_s.iloc[:2]["dE_H_eV"].min())
        gap = picked_min - best_dft
        h_w05 += int(gap <= tol)
        h_ex += int(gap < 1e-8)
        n += 1
    return h_w05, h_ex, n


def make_models(seed: int = 42):
    return {
        "Delta_Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25))),
        "Delta_GPR_Matern": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * Matern(nu=1.5) + WhiteKernel(0.05),
                n_restarts_optimizer=2,
                normalize_y=True,
                random_state=seed,
            ),
        ),
        "Delta_SVR_RBF": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), SVR(C=1.5, epsilon=0.05)),
        "Delta_ExtraTrees": make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.6, random_state=seed, n_jobs=-1),
        ),
    }


def main() -> None:

    df304=pd.read_csv(ROOT/'train.csv',float_precision='round_trip')
    test=pd.read_csv(ROOT/'test.csv',float_precision='round_trip')
    df_b1=test[test.batch=='Batch1'].reset_index(drop=True)
    df_b2=test[test.batch=='Batch2'].reset_index(drop=True)
    # Strict zero-overlap assertion
    c_tr = set(df304["composition_unordered"])
    c_b1 = set(df_b1["composition_unordered"])
    c_b2 = set(df_b2["composition_unordered"])
    assert len(c_tr & c_b1) == 0, f"Overlap train-B1: {c_tr & c_b1}"
    assert len(c_tr & c_b2) == 0, f"Overlap train-B2: {c_tr & c_b2}"
    assert len(c_b1 & c_b2) == 0, f"Overlap B1-B2: {c_b1 & c_b2}"
    print(f"DISJOINT PAIRS: 69 train comps ({len(df304)} starts) | 4 B1 comps ({len(df_b1)}) | 11 B2 comps ({len(df_b2)}) -> 84 total comps (364 starts)")

    df_p15 = pd.concat([df_b1, df_b2], ignore_index=True)

    # 4. Train on 304 -> Evaluate strictly on n=15 (60 starts)
    X_tr = df304[COMMON_FEATS].to_numpy(float)
    y_tr = df304["dE_H_eV"].to_numpy(float)
    b_tr = df304["dE_omat"].to_numpy(float)
    res_tr = y_tr - b_tr

    X_p15 = df_p15[COMMON_FEATS].to_numpy(float)
    y_p15 = df_p15["dE_H_eV"].to_numpy(float)
    b_p15 = df_p15["dE_omat"].to_numpy(float)

    res_rows = []
    def eval_pred(name: str, pred_p15: np.ndarray, note: str = ""):
        tmp = df_p15[["system", "batch", "dE_H_eV"]].copy()
        tmp["pred"] = pred_p15
        h15, ex15, n15 = top2_recovery(tmp, "pred", 0.05)
        h11, ex11, n11 = top2_recovery(tmp[tmp["batch"] == "Batch2"], "pred", 0.05)
        res_rows.append({
            "model": name,
            "n15_R2": round(float(r2_score(y_p15, pred_p15)), 4),
            "n15_MAE_eV": round(float(mean_absolute_error(y_p15, pred_p15)), 4),
            "n15_RMSE_eV": round(float(np.sqrt(mean_squared_error(y_p15, pred_p15))), 4),
            "n15_Spearman": round(float(spearmanr(y_p15, pred_p15).statistic), 4),
            "n15_Top2_w05": f"{h15}/{n15} ({100*h15/n15:.1f}%)",
            "n15_Top2_exact": f"{ex15}/{n15} ({100*ex15/n15:.1f}%)",
            "B2_Top2_w05": f"{h11}/{n11}",
        })

    # Simple baselines (Mean & Elemental-only ET matching Table 6 / Table S5)
    mean_pred = np.full_like(y_p15, float(np.mean(y_tr)), dtype=float)
    res_rows.append({
        "model": "Mean_baseline",
        "n15_R2": round(float(r2_score(y_p15, mean_pred)), 4),
        "n15_MAE_eV": round(float(mean_absolute_error(y_p15, mean_pred)), 4),
        "n15_RMSE_eV": round(float(np.sqrt(mean_squared_error(y_p15, mean_pred))), 4),
        "n15_Spearman": "—",
        "n15_Top2_w05": "—",
        "n15_Top2_exact": "—",
        "B2_Top2_w05": "—",
    })
    el_mod = make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesRegressor(n_estimators=250, min_samples_leaf=2, max_features=0.6, random_state=42, n_jobs=-1),
    )
    el_mod.fit(df304[ELEM_FEATS].to_numpy(float), y_tr)
    eval_pred("Elemental_only_ET", el_mod.predict(df_p15[ELEM_FEATS].to_numpy(float)), "elemental+start flags only")

    # Raw baselines
    eval_pred("Raw_MACE_omat_pbe", df_p15["dE_omat"].to_numpy(float), "zero-shot uMLIP")
    eval_pred("Raw_CHGNet", df_p15["dE_chgnet"].to_numpy(float), "zero-shot uMLIP")
    eval_pred("Raw_M3GNet", df_p15["dE_m3gnet"].to_numpy(float), "zero-shot uMLIP")
    eval_pred("Raw_MultiArch_3Mean", df_p15["dE_mean3"].to_numpy(float))

    # Delta-learning models (predicting dE_DFT - dE_omat)
    models = make_models(42)
    for mname, mod in models.items():
        mod.fit(X_tr, res_tr)
        pred = b_p15 + mod.predict(X_p15)
        eval_pred(mname, pred)

    # Within-system Pairwise Site Ranker (predicting y_i - y_j from x_i - x_j and base difference)
    def build_pairs(df_sub: pd.DataFrame, feat_cols: list[str]):
        Xs, ys = [], []
        for _, g in df_sub.groupby("system", sort=False):
            Xg = g[feat_cols].to_numpy(float)
            yg = g["dE_H_eV"].to_numpy(float)
            bg = g["dE_mean3"].to_numpy(float)
            k = len(g)
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    Xs.append(Xg[i] - Xg[j])
                    ys.append((yg[i] - yg[j]) - (bg[i] - bg[j]))
        return np.array(Xs, float), np.array(ys, float)

    def score_pairwise(mod, df_sub: pd.DataFrame, feat_cols: list[str]) -> np.ndarray:
        scores = np.zeros(len(df_sub), float)
        for idx_grp in df_sub.groupby("system", sort=False).groups.values():
            idx = list(idx_grp)
            Xg = df_sub.loc[idx, feat_cols].to_numpy(float)
            bg = df_sub.loc[idx, "dE_mean3"].to_numpy(float)
            k = len(idx)
            s_loc = np.zeros(k, float)
            for i in range(k):
                diffs = np.array([Xg[i] - Xg[j] for j in range(k) if j != i])
                pd_res = mod.predict(diffs)
                pd_tot = pd_res + np.array([bg[i] - bg[j] for j in range(k) if j != i])
                s_loc[i] = float(np.mean(pd_tot))
            # Shift so mean matches base mean3 for R2/MAE comparability
            s_loc += float(np.mean(bg)) - float(np.mean(s_loc))
            scores[idx] = s_loc
        return scores

    Xp_tr, yp_tr = build_pairs(df304.reset_index(drop=True), COMMON_FEATS)
    pw_et = make_pipeline(SimpleImputer(strategy="median"), ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3, max_features=0.5, random_state=42, n_jobs=-1))
    pw_et.fit(Xp_tr, yp_tr)
    eval_pred("Pairwise_Rank_ET", score_pairwise(pw_et, df_p15.reset_index(drop=True), COMMON_FEATS))

    pw_rg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(alphas=np.logspace(-1, 5, 25)))
    pw_rg.fit(Xp_tr, yp_tr)
    eval_pred("Pairwise_Rank_Ridge", score_pairwise(pw_rg, df_p15.reset_index(drop=True), COMMON_FEATS))

    df_res = pd.DataFrame(res_rows)
    out_p15 = TAB_DIR / "table_unified_n15_prospective_models.csv"
    df_res.to_csv(out_p15, index=False)
    print("\n=== COMPOSITION-DISJOINT COMPARISON (TRAIN=69 COMPS/304 -> TEST=15 UNSEEN COMPS/60) ===")
    print(df_res.to_string(index=False))

    # 5. Expanded Grouped Learning Curve on ALL 364 starts (84 unique compositions)
    df_all = pd.concat([df304, df_b1, df_b2.drop(columns=["h_x", "h_y", "h_z"])], ignore_index=True)
    assert len(df_all) == 364 and df_all["composition_unordered"].nunique() == 84

    lc_rows = []
    groups_all = df_all["composition_unordered"].to_numpy()
    for n_tr_comp in [15, 30, 45, 60, 67]:
        for model_name in ["Delta_Ridge", "Delta_GPR_Matern", "Delta_SVR_RBF", "Delta_ExtraTrees"]:
            r2s, maes, rmses, t2s = [], [], [], []
            for seed in [42, 137, 711]:
                # 5-fold group split (deterministic shuffle of 84 compositions)
                uniq = np.array(sorted(df_all["composition_unordered"].unique()))
                rng = np.random.default_rng(seed)
                rng.shuffle(uniq)
                comp_to_fold = {c: i % 5 for i, c in enumerate(uniq)}
                fold_arr = np.array([comp_to_fold[c] for c in groups_all])
                for fk in range(5):
                    val_mask = fold_arr == fk
                    avail_comps = np.unique(groups_all[~val_mask])
                    rng_f = np.random.default_rng(seed * 10 + fk)
                    rng_f.shuffle(avail_comps)
                    sel_comps = set(avail_comps[:min(n_tr_comp, len(avail_comps))])
                    tr_mask = (~val_mask) & np.array([c in sel_comps for c in groups_all])
                    assert not (set(groups_all[tr_mask]) & set(groups_all[val_mask]))
                    mod = make_models(seed)[model_name]
                    mod.fit(df_all.loc[tr_mask, COMMON_FEATS].to_numpy(float), (df_all.loc[tr_mask, "dE_H_eV"] - df_all.loc[tr_mask, "dE_omat"]).to_numpy(float))
                    pred = df_all.loc[val_mask, "dE_omat"].to_numpy(float) + mod.predict(df_all.loc[val_mask, COMMON_FEATS].to_numpy(float))
                    yv = df_all.loc[val_mask, "dE_H_eV"].to_numpy(float)
                    r2s.append(float(r2_score(yv, pred)))
                    maes.append(float(mean_absolute_error(yv, pred)))
                    rmses.append(float(np.sqrt(mean_squared_error(yv, pred))))
                    tmp = df_all.loc[val_mask, ["system", "dE_H_eV"]].copy()
                    tmp["pred"] = pred
                    h, _, n = top2_recovery(tmp, "pred", 0.05)
                    t2s.append(h / n)
            lc_rows.append({
                "model": model_name,
                "n_train_comps": n_tr_comp,
                "Val_R2_mean": round(float(np.mean(r2s)), 4),
                "Val_R2_sd": round(float(np.std(r2s)), 4),
                "Val_MAE_mean": round(float(np.mean(maes)), 4),
                "Val_RMSE_mean": round(float(np.mean(rmses)), 4),
                "Val_Top2_w05_mean": round(float(np.mean(t2s)), 4),
            })

    # Add raw MACE baseline for reference
    r2_raw = round(float(r2_score(df_all["dE_H_eV"], df_all["dE_omat"])), 4)
    mae_raw = round(float(mean_absolute_error(df_all["dE_H_eV"], df_all["dE_omat"])), 4)
    h_r, _, n_r = top2_recovery(df_all.rename(columns={"dE_omat": "pred"}), "pred", 0.05)
    df_lc = pd.DataFrame(lc_rows)
    out_lc = TAB_DIR / "table_learning_curve_364.csv"
    df_lc.to_csv(out_lc, index=False)
    print(f"\n=== EXPANDED GROUPED LEARNING CURVE (364 starts / 84 comps | Raw MACE: R2={r2_raw}, MAE={mae_raw}, Top2={h_r}/{n_r}) ===")
    print(df_lc.to_string(index=False))
    print(f"\nSaved: {out_p15}\nSaved: {out_lc}")


if __name__ == "__main__":
    main()