#!/usr/bin/env python3
"""District GIS, spatial autocorrelation, spatial regression, MGWR and BYM2 routines."""
from pathlib import Path
import os
import warnings
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy import stats, optimize, linalg
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")

SHP_PATH = Path(os.environ.get("DISTRICT_SHP", "data/districts.shp"))

def load_korea_229_gis(shp_path=SHP_PATH):
    """Load 229 Korean sigungu polygons (EPSG:5179 meters) & row-standardized Queen W (island-bridged)."""
    gdf = gpd.read_file(shp_path).copy()
    gdf["sigungu_cd"] = gdf["sigungu_cd"].astype(str).str.strip().str.zfill(5)
    gdf["sido_cd"] = gdf["sigungu_cd"].str[:2]
    gdf = gdf.sort_values("sigungu_cd").reset_index(drop=True)
    cent = gdf.geometry.centroid
    gdf["cx_km"] = cent.x.values / 1000.0
    gdf["cy_km"] = cent.y.values / 1000.0

    n = len(gdf)
    coords = np.column_stack([gdf["cx_km"].values, gdf["cy_km"].values])
    # Queen contiguity via spatial index
    sidx = gdf.sindex
    A = np.zeros((n, n), dtype=float)
    geoms = gdf.geometry.values
    for i in range(n):
        cand = list(sidx.intersection(geoms[i].bounds))
        for j in cand:
            if j <= i:
                continue
            if geoms[i].touches(geoms[j]) or geoms[i].intersects(geoms[j]):
                A[i, j] = 1.0
                A[j, i] = 1.0

    # Bridge isolated islands (Jeju/Seogwipo, Ulleungdo, Ongjin, Ganghwa, etc.) using 2 nearest neighbors
    dmat = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dmat, np.inf)
    for i in range(n):
        if A[i].sum() == 0:
            nn = np.argsort(dmat[i])[:2]
            for j in nn:
                A[i, j] = 1.0
                A[j, i] = 1.0
    # Ensure Jeju-si & Seogwipo-si are also linked to nearest mainland port (Wando/Jindo) so graph is 1 connected component
    jeju_idx = np.where(gdf["sido_cd"].values == "39")[0]
    if len(jeju_idx) > 0:
        non_jeju = np.where(gdf["sido_cd"].values != "39")[0]
        # Connect each Jeju city to its nearest mainland district
        for ji in jeju_idx:
            j_near = non_jeju[np.argmin(dmat[ji, non_jeju])]
            A[ji, j_near] = 1.0
            A[j_near, ji] = 1.0

    row_sums = A.sum(axis=1, keepdims=True)
    W = A / np.maximum(row_sums, 1.0)
    return gdf, W, A, coords


def compute_global_local_moran(y, W, n_perm=999, seed=42):
    """Global Moran's I (permutation p-value), Local Moran's I (LISA), and Getis-Ord Gi*."""
    y = np.asarray(y, dtype=float)
    n = len(y)
    z = (y - y.mean()) / (y.std(ddof=0) + 1e-12)
    Wz = W @ z
    S0 = W.sum()
    I_obs = float((n / S0) * (z @ Wz) / (z @ z))

    rng = np.random.default_rng(seed)
    I_perm = np.empty(n_perm)
    for b in range(n_perm):
        zp = rng.permutation(z)
        I_perm[b] = (n / S0) * (zp @ (W @ zp)) / (zp @ zp)
    mu_p = float(I_perm.mean())
    sd_p = float(I_perm.std(ddof=1) + 1e-12)
    z_score = (I_obs - mu_p) / sd_p
    p_perm = float((np.sum(np.abs(I_perm - mu_p) >= abs(I_obs - mu_p)) + 1) / (n_perm + 1))

    # Local Moran's I & conditional permutation p-values
    Ii = z * Wz
    Ii_perm = np.empty((n_perm, n))
    for b in range(n_perm):
        zp = rng.permutation(z)
        Ii_perm[b] = z * (W @ zp)
    p_local = (np.sum(np.abs(Ii_perm) >= np.abs(Ii)[None, :], axis=0) + 1.0) / (n_perm + 1.0)

    lisa = np.full(n, "NS", dtype=object)
    sig = p_local < 0.05
    lisa[sig & (z > 0) & (Wz > 0)] = "HH"
    lisa[sig & (z < 0) & (Wz < 0)] = "LL"
    lisa[sig & (z > 0) & (Wz < 0)] = "HL"
    lisa[sig & (z < 0) & (Wz > 0)] = "LH"

    # Getis-Ord Gi* (including self weight)
    W_star = W.copy()
    np.fill_diagonal(W_star, 1.0)
    W_star = W_star / W_star.sum(axis=1, keepdims=True)
    y_bar = y.mean()
    s_y = y.std(ddof=0) + 1e-12
    w_sum = W_star.sum(axis=1)
    w_sq = (W_star ** 2).sum(axis=1)
    gi_num = (W_star @ y) - y_bar * w_sum
    gi_den = s_y * np.sqrt(np.maximum((n * w_sq - w_sum ** 2) / (n - 1.0), 1e-12))
    gi_z = gi_num / gi_den

    return {
        "moran_i": I_obs,
        "z_score": z_score,
        "p_perm": p_perm,
        "local_i": Ii,
        "local_p": p_local,
        "lisa_cluster": lisa,
        "gi_star_z": gi_z,
        "n_hh": int(np.sum(lisa == "HH")),
        "n_ll": int(np.sum(lisa == "LL")),
        "n_hl": int(np.sum(lisa == "HL")),
        "n_lh": int(np.sum(lisa == "LH")),
    }


def _ord_eigvals(W):
    """Real parts of eigenvalues of row-standardized W (guaranteed real if W similar to symmetric)."""
    ev = np.linalg.eigvals(W)
    return np.real(ev)


def _log_det_I_rhoW(rho, eigvals):
    vals = 1.0 - rho * eigvals
    if np.any(vals <= 1e-10):
        return -1e12
    return float(np.sum(np.log(vals)))


def _fit_sar_core(y, Z, W, eigvals):
    """Concentrated Maximum Likelihood for y = rho*W*y + Z*gamma + eps."""
    n, k = Z.shape
    Wy = W @ y
    ZtZ_inv = np.linalg.pinv(Z.T @ Z)
    b0 = ZtZ_inv @ (Z.T @ y)
    bL = ZtZ_inv @ (Z.T @ Wy)
    e0 = y - Z @ b0
    eL = Wy - Z @ bL

    lam_min = float(np.min(eigvals))
    lam_max = float(np.max(eigvals))
    lo = max(-0.98, (1.0 / lam_min) + 0.01) if lam_min < 0 else -0.95
    hi = min(0.98, (1.0 / lam_max) - 0.01)

    def neg_ll(rho):
        e = e0 - rho * eL
        s2 = float((e @ e) / n)
        if s2 <= 1e-15:
            return 1e12
        ld = _log_det_I_rhoW(rho, eigvals)
        return -(ld - 0.5 * n * np.log(2.0 * np.pi * s2) - 0.5 * n)

    opt = optimize.minimize_scalar(neg_ll, bounds=(lo, hi), method="bounded")
    rho_hat = float(opt.x)
    gamma_hat = b0 - rho_hat * bL
    resid = e0 - rho_hat * eL
    s2_hat = float((resid @ resid) / n)
    ll_hat = float(-opt.fun)
    aic = 2.0 * (k + 2) - 2.0 * ll_hat

    # Asymptotic Fisher Information Matrix for [gamma, rho, sigma2] (Anselin 1988)
    A_inv = np.linalg.inv(np.eye(n) - rho_hat * W)
    G = W @ A_inv
    G_Zg = G @ (Z @ gamma_hat)
    tr_GG = float(np.trace(G @ G) + np.trace(G.T @ G))

    I_mat = np.zeros((k + 2, k + 2))
    I_mat[:k, :k] = (Z.T @ Z) / s2_hat
    I_mat[:k, k] = (Z.T @ G_Zg) / s2_hat
    I_mat[k, :k] = I_mat[:k, k]
    I_mat[k, k] = tr_GG + float((G_Zg @ G_Zg) / s2_hat)
    I_mat[k, k + 1] = float(np.trace(G)) / s2_hat
    I_mat[k + 1, k] = I_mat[k, k + 1]
    I_mat[k + 1, k + 1] = n / (2.0 * s2_hat ** 2)

    cov_full = np.linalg.pinv(I_mat)
    se_gamma = np.sqrt(np.maximum(np.diag(cov_full[:k, :k]), 1e-15))
    se_rho = float(np.sqrt(max(cov_full[k, k], 1e-15)))
    p_rho = float(2.0 * (1.0 - stats.norm.cdf(abs(rho_hat) / se_rho)))
    p_gamma = 2.0 * (1.0 - stats.norm.cdf(np.abs(gamma_hat) / se_gamma))

    # Pseudo-R2 = corr(y, y_hat)^2 where y_hat = (I - rho W)^-1 Z gamma
    y_pred = A_inv @ (Z @ gamma_hat)
    pseudo_r2 = float(np.corrcoef(y, y_pred)[0, 1] ** 2)

    return {
        "rho": rho_hat, "se_rho": se_rho, "p_rho": p_rho,
        "gamma": gamma_hat, "se_gamma": se_gamma, "p_gamma": p_gamma,
        "sigma2": s2_hat, "ll": ll_hat, "aic": aic, "pseudo_r2": pseudo_r2,
        "resid": resid, "y_pred": y_pred, "cov_gr": cov_full[:k + 1, :k + 1],
    }


def _fit_sem_core(y, X_int, W, eigvals):
    """Concentrated Maximum Likelihood for y = X*beta + u, u = lam*W*u + eps."""
    n, k = X_int.shape
    lam_min = float(np.min(eigvals))
    lam_max = float(np.max(eigvals))
    lo = max(-0.98, (1.0 / lam_min) + 0.01) if lam_min < 0 else -0.95
    hi = min(0.98, (1.0 / lam_max) - 0.01)

    def neg_ll(lam):
        B = np.eye(n) - lam * W
        y_f = B @ y
        X_f = B @ X_int
        b = np.linalg.lstsq(X_f, y_f, rcond=None)[0]
        e = y_f - X_f @ b
        s2 = float((e @ e) / n)
        if s2 <= 1e-15:
            return 1e12
        ld = _log_det_I_rhoW(lam, eigvals)
        return -(ld - 0.5 * n * np.log(2.0 * np.pi * s2) - 0.5 * n)

    opt = optimize.minimize_scalar(neg_ll, bounds=(lo, hi), method="bounded")
    lam_hat = float(opt.x)
    B = np.eye(n) - lam_hat * W
    y_f = B @ y
    X_f = B @ X_int
    beta = np.linalg.lstsq(X_f, y_f, rcond=None)[0]
    e_f = y_f - X_f @ beta
    s2 = float((e_f @ e_f) / n)
    ll = float(-opt.fun)
    aic = 2.0 * (k + 2) - 2.0 * ll

    cov_b = s2 * np.linalg.pinv(X_f.T @ X_f)
    se_b = np.sqrt(np.maximum(np.diag(cov_b), 1e-15))
    p_b = 2.0 * (1.0 - stats.norm.cdf(np.abs(beta) / se_b))

    G = W @ np.linalg.inv(B)
    tr_GG = float(np.trace(G @ G) + np.trace(G.T @ G))
    tr_G = float(np.trace(G))
    I_ls = np.array([[tr_GG, tr_G / s2], [tr_G / s2, n / (2.0 * s2 ** 2)]])
    cov_ls = np.linalg.pinv(I_ls)
    se_lam = float(np.sqrt(max(cov_ls[0, 0], 1e-15)))
    p_lam = float(2.0 * (1.0 - stats.norm.cdf(abs(lam_hat) / se_lam)))
    y_pred = X_int @ beta
    pseudo_r2 = float(np.corrcoef(y, y_pred)[0, 1] ** 2)

    return {
        "lam": lam_hat, "se_lam": se_lam, "p_lam": p_lam,
        "beta": beta, "se_beta": se_b, "p_beta": p_b,
        "sigma2": s2, "ll": ll, "aic": aic, "pseudo_r2": pseudo_r2,
        "resid_filtered": e_f, "resid_raw": y - y_pred,
    }


def fit_spatial_models(y, X, W, feature_names, n_mc=500, seed=42):
    """Fit OLS (HC3), SAR, SEM, and SDM + LeSage-Pace Direct/Indirect/Total Spillover Effects."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    X_int = np.column_stack([np.ones(n), X])
    WX = W @ X
    Z_sdm = np.column_stack([np.ones(n), X, WX])
    eigvals = _ord_eigvals(W)

    # 1. OLS with HC3 robust SEs
    XtX_inv = np.linalg.pinv(X_int.T @ X_int)
    b_ols = XtX_inv @ (X_int.T @ y)
    e_ols = y - X_int @ b_ols
    h_lev = np.sum((X_int @ XtX_inv) * X_int, axis=1)
    u_hc3 = e_ols / np.maximum(1.0 - h_lev, 0.05)
    cov_hc3 = XtX_inv @ (X_int.T @ ((u_hc3[:, None] ** 2) * X_int)) @ XtX_inv
    se_ols = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-15))
    p_ols = 2.0 * (1.0 - stats.norm.cdf(np.abs(b_ols) / se_ols))
    s2_ols = float((e_ols @ e_ols) / n)
    ll_ols = float(-0.5 * n * (np.log(2.0 * np.pi * s2_ols) + 1.0))
    aic_ols = 2.0 * (p + 2) - 2.0 * ll_ols
    r2_ols = float(1.0 - (e_ols @ e_ols) / np.sum((y - y.mean()) ** 2))
    moran_ols = compute_global_local_moran(e_ols, W, n_perm=499, seed=seed)

    # 2. SAR
    sar = _fit_sar_core(y, X_int, W, eigvals)
    moran_sar = compute_global_local_moran(sar["resid"], W, n_perm=499, seed=seed)

    # 3. SEM
    sem = _fit_sem_core(y, X_int, W, eigvals)
    moran_sem = compute_global_local_moran(sem["resid_filtered"], W, n_perm=499, seed=seed)

    # 4. SDM
    sdm = _fit_sar_core(y, Z_sdm, W, eigvals)
    moran_sdm = compute_global_local_moran(sdm["resid"], W, n_perm=499, seed=seed)

    # LR Model Selection Tests
    lr_sdm_ols = float(max(0.0, 2.0 * (sdm["ll"] - ll_ols)))
    p_lr_sdm_ols = float(1.0 - stats.chi2.cdf(lr_sdm_ols, df=p + 1))
    lr_sdm_sar = float(max(0.0, 2.0 * (sdm["ll"] - sar["ll"])))
    p_lr_sdm_sar = float(1.0 - stats.chi2.cdf(lr_sdm_sar, df=p))
    lr_sdm_sem = float(max(0.0, 2.0 * (sdm["ll"] - sem["ll"])))
    p_lr_sdm_sem = float(1.0 - stats.chi2.cdf(lr_sdm_sem, df=p))

    # LeSage-Pace Direct / Indirect / Total Effects for SDM via Monte Carlo draws
    # S_r(W) = (I - rho W)^-1 (I * beta_r + W * theta_r)
    rng = np.random.default_rng(seed)
    mu_vec = np.concatenate([sdm["gamma"], [sdm["rho"]]])
    # Ensure positive semi-definite covariance for sampling
    cov_sym = 0.5 * (sdm["cov_gr"] + sdm["cov_gr"].T)
    evals_c, evecs_c = np.linalg.eigh(cov_sym)
    cov_psd = evecs_c @ np.diag(np.maximum(evals_c, 1e-12)) @ evecs_c.T
    draws = rng.multivariate_normal(mu_vec, cov_psd, size=n_mc)

    # Filter draws inside stationarity bounds
    lam_max = float(np.max(eigvals))
    lam_min = float(np.min(eigvals))
    draws[:, -1] = np.clip(draws[:, -1], max(-0.95, 1.0 / lam_min + 0.02 if lam_min < 0 else -0.95), min(0.95, 1.0 / lam_max - 0.02))

    # point estimates
    I_n = np.eye(n)
    A_inv_pt = np.linalg.inv(I_n - sdm["rho"] * W)
    AW_pt = A_inv_pt @ W
    tr_A_pt = float(np.trace(A_inv_pt) / n)
    tr_AW_pt = float(np.trace(AW_pt) / n)
    tot_A_pt = float(A_inv_pt.sum() / n)
    tot_AW_pt = float(AW_pt.sum() / n)

    # Trace and sum statistics per draw
    tr_A_d = np.empty(n_mc)
    tr_AW_d = np.empty(n_mc)
    tot_A_d = np.empty(n_mc)
    tot_AW_d = np.empty(n_mc)
    for b in range(n_mc):
        rb = draws[b, -1]
        Ai = np.linalg.inv(I_n - rb * W)
        AWi = Ai @ W
        tr_A_d[b] = np.trace(Ai) / n
        tr_AW_d[b] = np.trace(AWi) / n
        tot_A_d[b] = Ai.sum() / n
        tot_AW_d[b] = AWi.sum() / n

    lp_rows = []
    for j, fname in enumerate(feature_names):
        bj = sdm["gamma"][1 + j]
        tj = sdm["gamma"][1 + p + j]
        dir_pt = tr_A_pt * bj + tr_AW_pt * tj
        tot_pt = tot_A_pt * bj + tot_AW_pt * tj
        ind_pt = tot_pt - dir_pt

        bj_d = draws[:, 1 + j]
        tj_d = draws[:, 1 + p + j]
        dir_d = tr_A_d * bj_d + tr_AW_d * tj_d
        tot_d = tot_A_d * bj_d + tot_AW_d * tj_d
        ind_d = tot_d - dir_d

        def _ci_p(pt, arr):
            se = float(arr.std(ddof=1) + 1e-12)
            lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
            pv = float(2.0 * (1.0 - stats.norm.cdf(abs(pt) / se)))
            return se, lo, hi, pv

        d_se, d_lo, d_hi, d_p = _ci_p(dir_pt, dir_d)
        i_se, i_lo, i_hi, i_p = _ci_p(ind_pt, ind_d)
        t_se, t_lo, t_hi, t_p = _ci_p(tot_pt, tot_d)

        lp_rows.append({
            "feature": fname,
            "ols_beta": float(b_ols[1 + j]), "ols_se": float(se_ols[1 + j]), "ols_p": float(p_ols[1 + j]),
            "sdm_beta": float(bj), "sdm_beta_p": float(sdm["p_gamma"][1 + j]),
            "sdm_theta": float(tj), "sdm_theta_p": float(sdm["p_gamma"][1 + p + j]),
            "direct": float(dir_pt), "direct_se": d_se, "direct_lo": d_lo, "direct_hi": d_hi, "direct_p": d_p,
            "indirect": float(ind_pt), "indirect_se": i_se, "indirect_lo": i_lo, "indirect_hi": i_hi, "indirect_p": i_p,
            "total": float(tot_pt), "total_se": t_se, "total_lo": t_lo, "total_hi": t_hi, "total_p": t_p,
        })

    comparison = pd.DataFrame([
        {"model": "OLS (HC3)", "spatial_param": np.nan, "spatial_p": np.nan, "log_lik": ll_ols, "aic": aic_ols, "r2": r2_ols, "resid_moran_i": moran_ols["moran_i"], "resid_moran_p": moran_ols["p_perm"]},
        {"model": "SAR (Spatial Lag)", "spatial_param": sar["rho"], "spatial_p": sar["p_rho"], "log_lik": sar["ll"], "aic": sar["aic"], "r2": sar["pseudo_r2"], "resid_moran_i": moran_sar["moran_i"], "resid_moran_p": moran_sar["p_perm"]},
        {"model": "SEM (Spatial Error)", "spatial_param": sem["lam"], "spatial_p": sem["p_lam"], "log_lik": sem["ll"], "aic": sem["aic"], "r2": sem["pseudo_r2"], "resid_moran_i": moran_sem["moran_i"], "resid_moran_p": moran_sem["p_perm"]},
        {"model": "SDM (Spatial Durbin)", "spatial_param": sdm["rho"], "spatial_p": sdm["p_rho"], "log_lik": sdm["ll"], "aic": sdm["aic"], "r2": sdm["pseudo_r2"], "resid_moran_i": moran_sdm["moran_i"], "resid_moran_p": moran_sdm["p_perm"]},
    ])

    return {
        "comparison": comparison,
        "effects": pd.DataFrame(lp_rows),
        "lr_tests": {
            "sdm_vs_ols": {"lr": lr_sdm_ols, "p": p_lr_sdm_ols, "df": p + 1},
            "sdm_vs_sar": {"lr": lr_sdm_sar, "p": p_lr_sdm_sar, "df": p},
            "sdm_vs_sem": {"lr": lr_sdm_sem, "p": p_lr_sdm_sem, "df": p},
        },
        "ols": {"beta": b_ols, "se": se_ols, "p": p_ols, "resid": e_ols, "r2": r2_ols, "aic": aic_ols},
        "sar": sar, "sem": sem, "sdm": sdm,
    }


def _bisquare_weights(dists, bw_k):
    """Adaptive bisquare kernel with bandwidth = distance to bw_k-th nearest neighbor."""
    n = len(dists)
    k = int(np.clip(round(bw_k), 15, n))
    if k >= n:
        d_max = float(np.max(dists)) * 1.001 + 1e-6
    else:
        d_max = float(np.partition(dists, k - 1)[k - 1]) + 1e-6
    u = dists / d_max
    w = np.where(u < 1.0, (1.0 - u ** 2) ** 2, 0.0)
    return w


def fit_mgwr(y, X, coords_km, feature_names, max_iter=25, tol=1e-4):
    """
    Fotheringham Multiscale Geographically Weighted Regression (MGWR) via backfitting
    with adaptive bisquare covariate-specific bandwidths selected by AICc.
    """
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    X_int = np.column_stack([np.ones(n), X])
    all_names = ["Intercept"] + list(feature_names)
    k_tot = p + 1

    dmat = np.sqrt(((coords_km[:, None, :] - coords_km[None, :, :]) ** 2).sum(axis=2))
    bw_grid = sorted(set(list(range(max(24, k_tot * 4), min(n, 160), 12)) + [min(n, 180), n]))

    # Initialize with OLS
    beta_ols = np.linalg.lstsq(X_int, y, rcond=None)[0]
    betas = np.tile(beta_ols, (n, 1))
    f_hat = betas * X_int
    resid = y - f_hat.sum(axis=1)
    bws = [n] * k_tot

    def _fit_univariate_gwr(xj, y_part, bw_k):
        bj = np.empty(n)
        tr_s = 0.0
        for i in range(n):
            w = _bisquare_weights(dmat[i], bw_k)
            wx2 = float(np.sum(w * (xj ** 2))) + 1e-10
            bj[i] = float(np.sum(w * xj * y_part)) / wx2
            tr_s += (w[i] * (xj[i] ** 2)) / wx2
        pred = bj * xj
        rss = float(np.sum((y_part - pred) ** 2))
        s2 = max(rss / n, 1e-12)
        denom = max(n - tr_s - 2.0, 1.0)
        aicc = n * np.log(s2) + n * np.log(2.0 * np.pi) + n * ((n + tr_s) / denom)
        return bj, pred, aicc, tr_s

    # Backfitting iterations
    for it in range(max_iter):
        prev_f = f_hat.copy()
        for j in range(k_tot):
            xj = X_int[:, j]
            y_part = resid + f_hat[:, j]
            best_aicc = np.inf
            best_pack = None
            for bw in bw_grid:
                bj, pred, aicc, tr_s = _fit_univariate_gwr(xj, y_part, bw)
                if aicc < best_aicc:
                    best_aicc = aicc
                    best_pack = (bw, bj, pred)
            bws[j], betas[:, j], f_hat[:, j] = best_pack
            resid = y_part - f_hat[:, j]
        soc = float(np.sqrt(np.sum((f_hat - prev_f) ** 2) / (np.sum(f_hat ** 2) + 1e-12)))
        if soc < tol:
            break

    # Final effective degrees of freedom (ENP) & global MGWR AICc
    enp = 0.0
    for j in range(k_tot):
        xj = X_int[:, j]
        for i in range(n):
            w = _bisquare_weights(dmat[i], bws[j])
            wx2 = float(np.sum(w * (xj ** 2))) + 1e-10
            enp += (w[i] * (xj[i] ** 2)) / wx2

    y_hat = f_hat.sum(axis=1)
    rss = float(np.sum((y - y_hat) ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2_mgwr = 1.0 - rss / tss
    s2 = max(rss / n, 1e-12)
    aicc_mgwr = float(n * np.log(s2) + n * np.log(2.0 * np.pi) + n * ((n + enp) / max(n - enp - 2.0, 1.0)))

    # OLS AICc for comparison
    e_ols = y - X_int @ beta_ols
    s2_ols = max(float(np.sum(e_ols ** 2) / n), 1e-12)
    aicc_ols = float(n * np.log(s2_ols) + n * np.log(2.0 * np.pi) + n * ((n + k_tot) / max(n - k_tot - 2.0, 1.0)))

    # Local R2
    local_r2 = np.empty(n)
    med_bw = int(np.median(bws))
    for i in range(n):
        w = _bisquare_weights(dmat[i], med_bw)
        y_wbar = float(np.sum(w * y) / (np.sum(w) + 1e-12))
        tss_i = float(np.sum(w * (y - y_wbar) ** 2)) + 1e-12
        rss_i = float(np.sum(w * (y - y_hat) ** 2))
        local_r2[i] = max(0.0, 1.0 - rss_i / tss_i)

    summary_rows = []
    for j, nm in enumerate(all_names):
        vals = betas[:, j]
        summary_rows.append({
            "feature": nm,
            "bandwidth_nn": int(bws[j]),
            "pct_districts": float(bws[j] / n * 100.0),
            "scale_regime": "Local" if bws[j] < n * 0.45 else ("Regional" if bws[j] < n * 0.85 else "Global"),
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=1)),
            "min": float(vals.min()),
            "p25": float(np.percentile(vals, 25)),
            "median": float(np.median(vals)),
            "p75": float(np.percentile(vals, 75)),
            "max": float(vals.max()),
            "iqr": float(np.percentile(vals, 75) - np.percentile(vals, 25)),
        })

    return {
        "summary": pd.DataFrame(summary_rows),
        "betas": pd.DataFrame(betas, columns=all_names),
        "local_r2": local_r2,
        "y_hat": y_hat,
        "resid": y - y_hat,
        "r2_mgwr": float(r2_mgwr),
        "enp": float(enp),
        "aicc_mgwr": aicc_mgwr,
        "aicc_ols": aicc_ols,
        "delta_aicc": aicc_ols - aicc_mgwr,
    }


def fit_bym2_eb(y, se_y, A):
    """
    BYM2-style Empirical Bayes spatial smoothing:
      y_i | mu_i ~ N(mu_i, se_i^2)
      mu = mu_0 + sigma * (sqrt(phi) * u_scaled + sqrt(1 - phi) * v)
    where u_scaled ~ ICAR(Q_scaled) scaled so geometric mean marginal variance = 1.
    """
    y = np.asarray(y, dtype=float)
    se2 = np.maximum(np.asarray(se_y, dtype=float) ** 2, 1e-8)
    n = len(y)
    mu0 = float(np.average(y, weights=1.0 / se2))
    yc = y - mu0

    # Build scaled ICAR covariance pseudoinverse Sigma_u
    D = np.diag(A.sum(axis=1))
    Q = D - A
    evals, evecs = np.linalg.eigh(Q)
    pos = evals > 1e-8
    Sigma_u = evecs[:, pos] @ np.diag(1.0 / evals[pos]) @ evecs[:, pos].T
    gmean_var = float(np.exp(np.mean(np.log(np.maximum(np.diag(Sigma_u), 1e-12)))))
    Sigma_u_sc = Sigma_u / gmean_var

    def neg_mll(params):
        log_s2, logit_phi = params
        s2 = np.exp(log_s2)
        phi = 1.0 / (1.0 + np.exp(-logit_phi))
        V = np.diag(se2) + s2 * (phi * Sigma_u_sc + (1.0 - phi) * np.eye(n))
        sign, logdet = np.linalg.slogdet(V)
        if sign <= 0:
            return 1e12
        try:
            sol = linalg.solve(V, yc, assume_a="pos")
        except Exception:
            return 1e12
        return 0.5 * (logdet + float(yc @ sol) + n * np.log(2.0 * np.pi))

    res = optimize.minimize(neg_mll, x0=[np.log(np.var(yc) + 1e-6), 0.5], method="Nelder-Mead")
    s2_hat = float(np.exp(res.x[0]))
    phi_hat = float(1.0 / (1.0 + np.exp(-res.x[1])))

    Sigma_prior = s2_hat * (phi_hat * Sigma_u_sc + (1.0 - phi_hat) * np.eye(n))
    V_tot = Sigma_prior + np.diag(se2)
    V_inv = np.linalg.inv(V_tot)
    post_mean = mu0 + Sigma_prior @ (V_inv @ yc)
    post_cov = Sigma_prior - Sigma_prior @ V_inv @ Sigma_prior
    post_sd = np.sqrt(np.maximum(np.diag(post_cov), 1e-12))
    exc_prob = 1.0 - stats.norm.cdf((mu0 - post_mean) / post_sd)

    return {
        "mu0": mu0, "sigma2_total": s2_hat, "phi_spatial_share": phi_hat,
        "post_mean": post_mean, "post_sd": post_sd, "exceedance_prob": exc_prob,
    }


def plot_korea_map(ax, gdf, col, title, cmap="RdYlBu_r", vmin=None, vmax=None,
                   cbar_label="", seoul_inset=True, categorical=False, cat_colors=None, cat_order=None):
    """
    Korean 229-sigungu choropleth map.
    Strictly preserves clear margins around Jeju Island (NEVER covered by legends/boxes!).
    """
    if categorical:
        plot_gdf = gdf.copy()
        for cat in (cat_order or list(cat_colors.keys())):
            sub = plot_gdf[plot_gdf[col] == cat]
            if len(sub) > 0:
                sub.plot(ax=ax, color=cat_colors[cat], edgecolor="#555555", linewidth=0.22)
    else:
        gdf.plot(
            column=col, ax=ax, cmap=cmap, vmin=vmin, vmax=vmax,
            edgecolor="#444444", linewidth=0.20,
            legend=True,
            legend_kwds={"shrink": 0.68, "pad": 0.02, "aspect": 26, "label": cbar_label}
        )

    # bounds with breathing room around Jeju (bottom) & Ulleungdo (right)
    xmin, ymin, xmax, ymax = gdf.total_bounds
    ax.set_xlim(xmin - 18000, xmax + 25000)
    ax.set_ylim(ymin - 18000, ymax + 22000)
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=10.2, fontweight="bold", pad=6)

    # Seoul 25-gu inset cleanly positioned in empty upper-right East Sea quadrant
    if seoul_inset:
        seoul = gdf[gdf["sido_cd"] == "11"]
        if len(seoul) > 0:
            axins = inset_axes(ax, width="31%", height="29%", loc="upper right", borderpad=0.6)
            if categorical:
                for cat in (cat_order or list(cat_colors.keys())):
                    sub = seoul[seoul[col] == cat]
                    if len(sub) > 0:
                        sub.plot(ax=axins, color=cat_colors[cat], edgecolor="#333333", linewidth=0.35)
            else:
                seoul.plot(column=col, ax=axins, cmap=cmap, vmin=vmin, vmax=vmax, edgecolor="#333333", linewidth=0.35)
            sxmin, symin, sxmax, symax = seoul.total_bounds
            axins.set_xlim(sxmin - 2000, sxmax + 2000)
            axins.set_ylim(symin - 2000, symax + 2000)
            axins.set_xticks([]); axins.set_yticks([])
            for sp in axins.spines.values():
                sp.set_edgecolor("#1B365D")
                sp.set_linewidth(0.9)
            axins.set_title("Seoul (25 Gu)", fontsize=7.6, fontweight="bold", pad=2, color="#1B365D")
