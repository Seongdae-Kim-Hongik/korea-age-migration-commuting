#!/usr/bin/env python3
"""
Age-specific migration and commuting across 229 Korean districts: analysis code.
Note: variables named mig5_prov_* hold the share of residents who lived in another
district (any province) five years earlier (census code 4).
"""
import sys, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import statsmodels.api as sm

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_utils as sp

import os
CENSUS_P = Path(os.environ.get("CENSUS_PARQUET", "data/census_2pct_persons.parquet"))
RES = Path("results")
RES.mkdir(parents=True, exist_ok=True)

print("=== CENSUS 2% (3.68M) OD MIGRATION GRAVITY & 229-DISTRICT COMMUTING SPATIAL ECONOMETRICS ===")

gdf, W, A, coords_km = sp.load_korea_229_gis()
gdf["area_km2"] = gdf.geometry.area.values / 1e6
sgis_set = set(gdf["sigungu_cd"])

# Provincial centroids (17 sidos) for OD gravity distance matrix
SIDO_NAMES = {
    "11": "Seoul", "21": "Busan", "22": "Daegu", "23": "Incheon", "24": "Gwangju",
    "25": "Daejeon", "26": "Ulsan", "29": "Sejong", "31": "Gyeonggi", "32": "Gangwon",
    "33": "Chungbuk", "34": "Chungnam", "35": "Jeonbuk", "36": "Jeonnam",
    "37": "Gyeongbuk", "38": "Gyeongnam", "39": "Jeju",
}
sido_cent = gdf.groupby("sido_cd")[["cx_km", "cy_km"]].mean()
# Provincial contiguity matrix from 229-district A
sido_list = sorted(SIDO_NAMES.keys())
sido_idx = {s: i for i, s in enumerate(sido_list)}
sido_adj = np.zeros((17, 17), dtype=int)
s_arr = gdf["sido_cd"].values
for i in range(len(gdf)):
    for j in range(len(gdf)):
        if A[i, j] > 0 and s_arr[i] != s_arr[j]:
            sido_adj[sido_idx[s_arr[i]], sido_idx[s_arr[j]]] = 1

# SGIS5 consolidation (250/252 non-autonomous gu -> 229 municipal districts)
SGIS_SPECIAL = {
    "23090": "23030",  # Michuhol-gu (Incheon Nam-gu renamed)
    "33041": "33010", "33042": "33010", "33043": "33010", "33044": "33010",  # Cheongju 4 gu
    "33310": "33010",  # Cheongwon-gun merged into Cheongju
    "38010": "38110", "38020": "38110", "38040": "38110",  # Masan/Changwon/Jinhae -> Changwon
    "31320": "31280",  # Yeoju-gun -> Yeoju-si
    "34390": "34080",  # Dangjin-gun -> Dangjin-si
    "34320": "29010",  # Yeongi-gun -> Sejong
    "31051": "31050", "31052": "31050", "31053": "31050",  # Bucheon 3 gu -> Bucheon-si
}
def map_sgis229(code_series):
    s = code_series.replace(SGIS_SPECIAL)
    # Any remaining non-autonomous gu (ends in 1..9 and prefix[:4]+'0' in sgis_set)
    not_in = ~s.isin(sgis_set)
    if not_in.any():
        cand = s[not_in].str[:4] + "0"
        s = s.copy()
        s.loc[not_in] = np.where(cand.isin(sgis_set), cand, s.loc[not_in])
    return s

# Stream all 19 row groups of Census 2% (3,680,665 citizens across 2005, 2010, 2015, 2020)
pf = pq.ParquetFile(CENSUS_P)
NEED_COLS = [
    "연도", "행정구역시도코드", "행정구역시군구코드", "성별코드", "만연령", "교육정도코드",
    "5년전거주지_구분코드", "5년전거주지_타시도행정구역코드", "5년전거주지_행정구역시도코드",
    "통근통학구분코드", "통근통학장소코드", "통근통학_소요분수", "통근통학_소요시간코드",
    "교통수단_도보여부", "교통수단_자전거_이용여부", "교통수단_승용차및소형승합차_이용여부",
    "교통수단_시내좌석마을버스_이용여부", "교통수단_전철지하철_이용여부", "교통수단_기차_이용여부",
    "교통수단_고속시외버스_이용여부", "인구가중값", "가중값",
]
avail = [c for c in NEED_COLS if c in pf.schema_arrow.names]

# Accumulators
od_counts = {}  # (yr, age_grp, orig_sido, dest_sido) -> weighted flow
sido_pop = {}   # (yr, age_grp, sido) -> weighted pop
# 2020 229-district accumulators
sgis_list = gdf["sigungu_cd"].tolist()
sgis_to_idx = {sc: i for i, sc in enumerate(sgis_list)}
d20 = np.zeros((229, 16), dtype=np.float64)
# d20 cols: 0:w_pop, 1:w_y20_34, 2:w_65p, 3:w_coll, 4:w_mig5_prov, 5:w_mig5_tot,
#           6:w_comm_n, 7:w_comm_min, 8:w_comm_min2, 9:w_outcomm,
#           10:w_transit, 11:w_car, 12:w_active, 13:n_raw, 14:n_comm_raw, 15:w_mig5_youth

total_rows = 0
unmatched_2020 = 0
for rg in range(pf.metadata.num_row_groups):
    d = pf.read_row_group(rg, columns=avail).to_pandas()
    total_rows += len(d)
    yr = pd.to_numeric(d["연도"], errors="coerce").fillna(0).astype(int).values
    dest_sido = pd.to_numeric(d["행정구역시도코드"], errors="coerce").fillna(0).astype(int).astype(str).str.zfill(2)
    age = pd.to_numeric(d["만연령"], errors="coerce").to_numpy(dtype=np.float64)
    # Weight: 2020/2015 uses 인구가중값, 2005/2010 uses 가중값
    w1 = pd.to_numeric(d["인구가중값"], errors="coerce").to_numpy(dtype=np.float64)
    w2 = pd.to_numeric(d["가중값"], errors="coerce").to_numpy(dtype=np.float64)
    wt = np.where(np.isfinite(w1) & (w1 > 0), w1, np.where(np.isfinite(w2) & (w2 > 0), w2, 50.0))

    # Age bands for OD Gravity: 0=All(5+), 1=Youth(20-34), 2=Prime(35-49), 3=Older(50+)
    # 5-yr prior province: 2015/2020 in 5년전거주지_타시도행정구역코드; 2005/2010 in 5년전거주지_행정구역시도코드
    o1 = pd.to_numeric(d["5년전거주지_타시도행정구역코드"], errors="coerce")
    o2 = pd.to_numeric(d["5년전거주지_행정구역시도코드"], errors="coerce")
    orig_num = np.where(np.isfinite(o1) & (o1 >= 11) & (o1 <= 39), o1,
                        np.where(np.isfinite(o2) & (o2 >= 11) & (o2 <= 39), o2, np.nan))
    orig_sido = pd.Series(orig_num, index=d.index).apply(lambda v: f"{int(v):02d}" if np.isfinite(v) else "")

    for yv in np.unique(yr):
        if yv not in (2005, 2010, 2015, 2020): continue
        my = (yr == yv)
        # Provincial population by age group
        for agrp, amask in [
            ("All", my & (age >= 5)),
            ("Youth_20_34", my & (age >= 20) & (age <= 34)),
            ("Prime_35_49", my & (age >= 35) & (age <= 49)),
            ("Older_50p", my & (age >= 50)),
        ]:
            if not np.any(amask): continue
            tmp_p = pd.DataFrame({"ds": dest_sido.values[amask], "w": wt[amask]})
            for ds, sw in tmp_p.groupby("ds")["w"].sum().items():
                if ds in SIDO_NAMES:
                    sido_pop[(yv, agrp, ds)] = sido_pop.get((yv, agrp, ds), 0.0) + float(sw)

            # Inter-provincial 5-yr migrants (orig != dest & both in SIDO_NAMES)
            os_v = orig_sido.values[amask]
            ds_v = dest_sido.values[amask]
            w_v = wt[amask]
            is_inter = (os_v != "") & (os_v != ds_v)
            if np.any(is_inter):
                tmp_od = pd.DataFrame({"o": os_v[is_inter], "d": ds_v[is_inter], "w": w_v[is_inter]})
                for (oo, dd), sw in tmp_od.groupby(["o", "d"])["w"].sum().items():
                    if oo in SIDO_NAMES and dd in SIDO_NAMES:
                        od_counts[(yv, agrp, oo, dd)] = od_counts.get((yv, agrp, oo, dd), 0.0) + float(sw)

        # 2020 229-District Commuting & Migration Aggregator
        if yv == 2020:
            sub20 = d.loc[my]
            s5_raw = (sub20["행정구역시도코드"].astype(int).astype(str).str.zfill(2) +
                      sub20["행정구역시군구코드"].astype(str).str.strip().str.zfill(3))
            s5_229 = map_sgis229(s5_raw)
            d_idx = s5_229.map(sgis_to_idx).fillna(-1).astype(int).values
            ok20 = d_idx >= 0
            unmatched_2020 += int((~ok20).sum())
            if np.any(ok20):
                di = d_idx[ok20]
                w20 = wt[my][ok20]
                a20 = age[my][ok20]
                edu20 = pd.to_numeric(sub20["교육정도코드"].values[ok20], errors="coerce")
                # College+ in 2020 Census: edu >= 5 (Junior college / Univ / Grad) among age >= 25
                is_coll = (a20 >= 25) & (edu20 >= 5)
                is_y20_34 = (a20 >= 20) & (a20 <= 34)
                is_65p = (a20 >= 65)
                # 5-yr migration (5년전거주지_구분코드: 3=other district same sido, 4=other sido)
                m5_g = pd.to_numeric(sub20["5년전거주지_구분코드"].values[ok20], errors="coerce")
                is_mig_prov = (m5_g == 4)
                is_mig_tot = (m5_g == 3) | (m5_g == 4)

                # Commuting workers/students with valid commute time > 0 (exclude home/not commuting)
                c_min = pd.to_numeric(sub20["통근통학_소요분수"].values[ok20], errors="coerce")
                c_plc = pd.to_numeric(sub20["통근통학장소코드"].values[ok20], errors="coerce")
                c_grp = pd.to_numeric(sub20["통근통학구분코드"].values[ok20], errors="coerce")
                # Workers commuting (통근통학구분코드 == 1) with valid duration 1..180 min
                is_comm = (c_grp == 1) & np.isfinite(c_min) & (c_min > 0) & (c_min <= 180)
                is_out = is_comm & (c_plc == 2)  # 2 = outside own district

                m_walk = pd.to_numeric(sub20["교통수단_도보여부"].values[ok20], errors="coerce") == 1
                m_bike = pd.to_numeric(sub20["교통수단_자전거_이용여부"].values[ok20], errors="coerce") == 1
                m_car  = pd.to_numeric(sub20["교통수단_승용차및소형승합차_이용여부"].values[ok20], errors="coerce") == 1
                m_bus  = pd.to_numeric(sub20["교통수단_시내좌석마을버스_이용여부"].values[ok20], errors="coerce") == 1
                m_sub  = pd.to_numeric(sub20["교통수단_전철지하철_이용여부"].values[ok20], errors="coerce") == 1
                m_rail = pd.to_numeric(sub20["교통수단_기차_이용여부"].values[ok20], errors="coerce") == 1
                m_ibus = pd.to_numeric(sub20["교통수단_고속시외버스_이용여부"].values[ok20], errors="coerce") == 1

                is_trans = is_comm & (m_bus | m_sub | m_rail | m_ibus)
                is_car   = is_comm & m_car
                is_act   = is_comm & (m_walk | m_bike) & (~m_car) & (~is_trans)
                cm_safe = np.where(is_comm, c_min, 0.0)

                d20[:, 0]  += np.bincount(di, weights=w20, minlength=229)
                d20[:, 1]  += np.bincount(di, weights=w20 * is_y20_34, minlength=229)
                d20[:, 2]  += np.bincount(di, weights=w20 * is_65p, minlength=229)
                d20[:, 3]  += np.bincount(di, weights=w20 * is_coll, minlength=229)
                d20[:, 4]  += np.bincount(di, weights=w20 * is_mig_prov, minlength=229)
                d20[:, 5]  += np.bincount(di, weights=w20 * is_mig_tot, minlength=229)
                d20[:, 6]  += np.bincount(di, weights=w20 * is_comm, minlength=229)
                d20[:, 7]  += np.bincount(di, weights=w20 * cm_safe, minlength=229)
                d20[:, 8]  += np.bincount(di, weights=w20 * cm_safe * cm_safe, minlength=229)
                d20[:, 9]  += np.bincount(di, weights=w20 * is_out, minlength=229)
                d20[:, 10] += np.bincount(di, weights=w20 * is_trans, minlength=229)
                d20[:, 11] += np.bincount(di, weights=w20 * is_car, minlength=229)
                d20[:, 12] += np.bincount(di, weights=w20 * is_act, minlength=229)
                d20[:, 13] += np.bincount(di, minlength=229)
                d20[:, 14] += np.bincount(di, weights=is_comm.astype(float), minlength=229)
                d20[:, 15] += np.bincount(di, weights=w20 * (is_mig_prov & is_y20_34), minlength=229)

print(f"Streamed TOTAL Census 2% records (2005-2020): N = {total_rows:,} | 2020 unmatched SGIS5 = {unmatched_2020}")
assert (d20[:, 13] > 0).all(), "Some 229 districts missing in 2020!"
print(f"2020 Exact 229/229 districts populated! Total 2020 raw N = {int(d20[:,13].sum()):,} | Commuters N = {int(d20[:,14].sum()):,}")

# ==============================================================================
# PART 1: 17x17 INTER-PROVINCIAL MIGRATION OD GRAVITY (PPML + ORIGIN/DEST FE)
# ==============================================================================
od_rows = []
for yr in [2005, 2010, 2015, 2020]:
    for agrp in ["All", "Youth_20_34", "Prime_35_49", "Older_50p"]:
        s_avail = [s for s in sido_list if sido_pop.get((yr, agrp, s), 0) > 1000]
        for o in s_avail:
            for dest in s_avail:
                if o == dest: continue
                flow = od_counts.get((yr, agrp, o, dest), 0.0)
                dist_km = float(np.hypot(sido_cent.loc[o, "cx_km"] - sido_cent.loc[dest, "cx_km"],
                                         sido_cent.loc[o, "cy_km"] - sido_cent.loc[dest, "cy_km"]))
                contig = int(sido_adj[sido_idx[o], sido_idx[dest]])
                dest_sma = int(dest in ("11", "23", "31"))
                orig_sma = int(o in ("11", "23", "31"))
                to_sma_from_prov = int((dest_sma == 1) and (orig_sma == 0))
                from_sma_to_prov = int((dest_sma == 0) and (orig_sma == 1))
                od_rows.append({
                    "year": yr, "age_grp": agrp, "orig": o, "dest": dest,
                    "orig_nm": SIDO_NAMES[o], "dest_nm": SIDO_NAMES[dest],
                    "flow": flow, "orig_pop": sido_pop[(yr, agrp, o)], "dest_pop": sido_pop[(yr, agrp, dest)],
                    "dist_km": max(dist_km, 10.0), "log_dist": np.log(max(dist_km, 10.0)),
                    "contig": contig, "to_sma": to_sma_from_prov, "from_sma": from_sma_to_prov,
                })
df_od = pd.DataFrame(od_rows)
df_od.to_csv(RES / "od_17provinces_migration_2005_2020.csv", index=False)

# Fit Santos Silva-Tenreyro (2006) PPML Gravity Models for 2020 (All, Youth, Prime, Older) & 2005 vs 2020
grav_rows = []
for yr, agrp in [(2020, "All"), (2020, "Youth_20_34"), (2020, "Prime_35_49"), (2020, "Older_50p"),
                 (2005, "All"), (2005, "Youth_20_34"), (2015, "Youth_20_34")]:
    sub = df_od[(df_od["year"] == yr) & (df_od["age_grp"] == agrp)].copy().reset_index(drop=True)
    # 1. Structural PPML with Origin FE + Destination FE (multilateral resistance)
    X_fe = pd.concat([
        sub[["log_dist", "contig", "to_sma"]],
        pd.get_dummies(sub["orig"], prefix="O", drop_first=True, dtype=float),
        pd.get_dummies(sub["dest"], prefix="D", drop_first=True, dtype=float),
    ], axis=1)
    X_fe = sm.add_constant(X_fe)
    m_ppml = sm.GLM(sub["flow"], X_fe, family=sm.families.Poisson()).fit(cov_type="HC1")
    y_hat = m_ppml.predict(X_fe)
    r2_pseudo = float(np.corrcoef(sub["flow"], y_hat)[0, 1] ** 2)
    # 2. Mass-Gravity PPML (explicit log origin/dest pop + asymmetric SMA pull)
    X_mass = sm.add_constant(pd.DataFrame({
        "log_orig_pop": np.log(sub["orig_pop"]),
        "log_dest_pop": np.log(sub["dest_pop"]),
        "log_dist": sub["log_dist"],
        "contig": sub["contig"],
        "to_sma": sub["to_sma"],
        "from_sma": sub["from_sma"],
    }))
    m_mass = sm.GLM(sub["flow"], X_mass, family=sm.families.Poisson()).fit(cov_type="HC1")
    grav_rows.append({
        "year": yr, "cohort": agrp, "n_pairs": len(sub), "total_flow_k": sub["flow"].sum() / 1e3,
        "fe_log_dist": float(m_ppml.params["log_dist"]), "fe_log_dist_se": float(m_ppml.bse["log_dist"]),
        "fe_contig": float(m_ppml.params["contig"]), "fe_contig_se": float(m_ppml.bse["contig"]),
        "fe_to_sma": float(m_ppml.params["to_sma"]), "fe_to_sma_se": float(m_ppml.bse["to_sma"]),
        "fe_to_sma_p": float(m_ppml.pvalues["to_sma"]), "fe_pseudo_r2": r2_pseudo,
        "mass_orig_elas": float(m_mass.params["log_orig_pop"]), "mass_dest_elas": float(m_mass.params["log_dest_pop"]),
        "mass_to_sma": float(m_mass.params["to_sma"]), "mass_from_sma": float(m_mass.params["from_sma"]),
        "sma_asymmetry_irr": float(np.exp(m_mass.params["to_sma"] - m_mass.params["from_sma"])),
    })
df_grav = pd.DataFrame(grav_rows)
df_grav.to_csv(RES / "table1_ppml_od_gravity_models.csv", index=False)
print("\n--- TABLE 1: SANTOS SILVA-TENREYRO PPML INTER-PROVINCIAL GRAVITY (ORIGIN+DEST FE) ---")
print(df_grav[["year", "cohort", "total_flow_k", "fe_log_dist", "fe_contig", "fe_to_sma", "fe_to_sma_p", "sma_asymmetry_irr", "fe_pseudo_r2"]].to_string(index=False))

# Provincial Net Migration Balance (2020 Youth vs Older 50+)
net_rows = []
for s in sido_list:
    rec = {"sido_cd": s, "province": SIDO_NAMES[s]}
    for agrp in ["All", "Youth_20_34", "Older_50p"]:
        sub = df_od[(df_od["year"] == 2020) & (df_od["age_grp"] == agrp)]
        inflow = sub.loc[sub["dest"] == s, "flow"].sum()
        outflow = sub.loc[sub["orig"] == s, "flow"].sum()
        pop_s = sido_pop.get((2020, agrp, s), 1.0)
        rec[f"in_{agrp}"] = inflow; rec[f"out_{agrp}"] = outflow
        rec[f"net_{agrp}"] = inflow - outflow
        rec[f"net_rate_{agrp}_pct"] = (inflow - outflow) / pop_s * 100.0
    net_rows.append(rec)
df_net = pd.DataFrame(net_rows).sort_values("net_rate_Youth_20_34_pct", ascending=False).reset_index(drop=True)
df_net.to_csv(RES / "table_s1_provincial_net_migration_2020.csv", index=False)
print("\n--- 2020 PROVINCIAL NET MIGRATION RATE (%): YOUTH (20-34) vs OLDER (50+) ---")
print(df_net[["province", "net_Youth_20_34", "net_rate_Youth_20_34_pct", "net_Older_50p", "net_rate_Older_50p_pct"]].to_string(index=False))

# ==============================================================================
# PART 2: 2020 SUPER-RESOLUTION 229-DISTRICT COMMUTING & MIGRATION SPATIAL MODELS
# ==============================================================================
df229 = gdf[["sigungu_cd", "sido_cd", "sigungu_nm", "region", "area_km2", "cx_km", "cy_km"]].copy()
w_pop = np.maximum(d20[:, 0], 1.0)
w_cm = np.maximum(d20[:, 6], 1.0)
df229["pop_2020"] = w_pop
df229["log_pop_dens"] = np.log1p(w_pop / df229["area_km2"])
df229["youth_pct"] = d20[:, 1] / w_pop * 100.0
df229["aging65_pct"] = d20[:, 2] / w_pop * 100.0
df229["college_pct"] = d20[:, 3] / w_pop * 100.0
df229["mig5_prov_pct"] = d20[:, 4] / w_pop * 100.0
df229["mig5_tot_pct"] = d20[:, 5] / w_pop * 100.0
df229["mig5_youth_pct"] = d20[:, 15] / np.maximum(d20[:, 1], 1.0) * 100.0
df229["comm_min"] = d20[:, 7] / w_cm
df229["comm_sd"] = np.sqrt(np.maximum(d20[:, 8] / w_cm - df229["comm_min"] ** 2, 0.0))
df229["comm_se"] = df229["comm_sd"] / np.sqrt(np.maximum(d20[:, 14], 1.0))
df229["outcomm_pct"] = d20[:, 9] / w_cm * 100.0
df229["transit_pct"] = d20[:, 10] / w_cm * 100.0
df229["car_pct"] = d20[:, 11] / w_cm * 100.0
df229["active_pct"] = d20[:, 12] / w_cm * 100.0
df229["is_seoul"] = (df229["sido_cd"] == "11").astype(float)
df229["is_ring"] = df229["sido_cd"].isin(["23", "31"]).astype(float)
df229["mig5_se"] = np.sqrt(np.maximum(df229["mig5_prov_pct"] * (100.0 - df229["mig5_prov_pct"]) / np.maximum(d20[:, 13], 1.0), 1e-5))

# Moran's I, LISA, Gi*, BYM2
mor_rows = []
for col, lbl in [
    ("comm_min", "2020 Mean Commute Time (min)"),
    ("outcomm_pct", "2020 Cross-District Out-Commuting (%)"),
    ("transit_pct", "2020 Public Transit Mode Share (%)"),
    ("mig5_prov_pct", "2020 5-Yr Inter-Provincial In-Migration (%)"),
    ("youth_pct", "2020 Youth (20–34) Population Share (%)"),
]:
    m = sp.compute_global_local_moran(df229[col].values, W, n_perm=999, seed=42)
    mor_rows.append({
        "variable": lbl, "col": col, "mean": float(df229[col].mean()), "sd": float(df229[col].std()),
        "min": float(df229[col].min()), "max": float(df229[col].max()),
        "moran_i": m["moran_i"], "z_score": m["z_score"], "p_perm": m["p_perm"],
        "n_hh": m["n_hh"], "n_ll": m["n_ll"], "n_hl": m["n_hl"], "n_lh": m["n_lh"],
    })
    df229[f"lisa_{col}"] = m["lisa_cluster"]
    print(f"  {lbl:44s}: I={m['moran_i']:.4f} (z={m['z_score']:.2f}, P={m['p_perm']:.4f}) | HH={m['n_hh']}, LL={m['n_ll']}")
pd.DataFrame(mor_rows).to_csv(RES / "spatial_autocorrelation_lisa_229.csv", index=False)

bym_comm = sp.fit_bym2_eb(df229["comm_min"].values, df229["comm_se"].values, A)
bym_mig = sp.fit_bym2_eb(df229["mig5_prov_pct"].values, df229["mig5_se"].values, A)
df229["bym2_comm"] = bym_comm["post_mean"]
df229["bym2_mig"] = bym_mig["post_mean"]
print(f"  BYM2 Commute: phi={bym_comm['phi_spatial_share']:.3f} | BYM2 In-Migration: phi={bym_mig['phi_spatial_share']:.3f}")

# Spatial Econometrics Suite (OLS, SAR, SEM, SDM)
# Model A: 2020 Mean Commute Time (min)
feats_A = ["outcomm_pct", "transit_pct", "log_pop_dens", "college_pct", "is_seoul", "is_ring"]
sp_A = sp.fit_spatial_models(df229["comm_min"].values, df229[feats_A].values, W, feats_A, n_mc=600, seed=42)
sp_A["comparison"].to_csv(RES / "table2a_modelA_commute_comparison.csv", index=False)
sp_A["effects"].to_csv(RES / "table2b_modelA_commute_sdm_effects.csv", index=False)
print("\n--- MODEL A (2020 MEAN COMMUTE TIME min) ---")
print(sp_A["comparison"].to_string(index=False))
print("  LR tests A:", sp_A["lr_tests"])
print(sp_A["effects"][["feature", "ols_beta", "direct", "direct_p", "indirect", "indirect_p", "total", "total_p"]].to_string(index=False))

# Model B: 2020 5-Year Inter-Provincial In-Migration Share (%)
feats_B = ["youth_pct", "college_pct", "outcomm_pct", "transit_pct", "log_pop_dens", "is_seoul", "is_ring"]
sp_B = sp.fit_spatial_models(df229["mig5_prov_pct"].values, df229[feats_B].values, W, feats_B, n_mc=600, seed=42)
sp_B["comparison"].to_csv(RES / "table3a_modelB_inmig_comparison.csv", index=False)
sp_B["effects"].to_csv(RES / "table3b_modelB_inmig_sdm_effects.csv", index=False)
print("\n--- MODEL B (2020 5-YR IN-MIGRATION SHARE %) ---")
print(sp_B["comparison"].to_string(index=False))
print("  LR tests B:", sp_B["lr_tests"])
print(sp_B["effects"][["feature", "ols_beta", "direct", "direct_p", "indirect", "indirect_p", "total", "total_p"]].to_string(index=False))

# MGWR on 229 Districts (Standardized continuous covariates)
feats_mA = ["outcomm_pct", "transit_pct", "log_pop_dens", "college_pct"]
X_mA = (df229[feats_mA].values - df229[feats_mA].values.mean(0)) / (df229[feats_mA].values.std(0) + 1e-12)
mgwr_A = sp.fit_mgwr(df229["comm_min"].values, X_mA, coords_km, feats_mA)
mgwr_A["summary"].to_csv(RES / "table4a_mgwr_commute.csv", index=False)

feats_mB = ["youth_pct", "college_pct", "outcomm_pct", "transit_pct", "log_pop_dens"]
X_mB = (df229[feats_mB].values - df229[feats_mB].values.mean(0)) / (df229[feats_mB].values.std(0) + 1e-12)
mgwr_B = sp.fit_mgwr(df229["mig5_prov_pct"].values, X_mB, coords_km, feats_mB)
mgwr_B["summary"].to_csv(RES / "table4b_mgwr_inmig.csv", index=False)
print(f"\n  MGWR Commute: R2={mgwr_A['r2_mgwr']:.4f}, Delta AICc={mgwr_A['delta_aicc']:+.1f}")
print(mgwr_A["summary"][["feature", "bandwidth_nn", "scale_regime", "mean", "sd", "min", "max"]].to_string(index=False))
print(f"\n  MGWR In-Mig : R2={mgwr_B['r2_mgwr']:.4f}, Delta AICc={mgwr_B['delta_aicc']:+.1f}")
print(mgwr_B["summary"][["feature", "bandwidth_nn", "scale_regime", "mean", "sd", "min", "max"]].to_string(index=False))

df229["mgwrA_local_r2"] = mgwr_A["local_r2"]
df229["mgwrA_b_outcomm"] = mgwr_A["betas"]["outcomm_pct"].values
df229["mgwrA_b_transit"] = mgwr_A["betas"]["transit_pct"].values
df229["mgwrB_local_r2"] = mgwr_B["local_r2"]
df229["mgwrB_b_youth"] = mgwr_B["betas"]["youth_pct"].values
df229["mgwrB_b_coll"] = mgwr_B["betas"]["college_pct"].values
df229.to_csv(RES / "districts_229_2020_commute_mig_master.csv", index=False)

summary = {
    "total_census_rows_2005_2020": int(total_rows),
    "n_2020_raw": int(d20[:, 13].sum()),
    "n_2020_commuters": int(d20[:, 14].sum()),
    "unmatched_2020": int(unmatched_2020),
    "bym2_comm_phi": bym_comm["phi_spatial_share"],
    "bym2_mig_phi": bym_mig["phi_spatial_share"],
    "lr_tests_A": sp_A["lr_tests"], "lr_tests_B": sp_B["lr_tests"],
    "mgwr_A_r2": mgwr_A["r2_mgwr"], "mgwr_A_delta_aicc": mgwr_A["delta_aicc"],
    "mgwr_B_r2": mgwr_B["r2_mgwr"], "mgwr_B_delta_aicc": mgwr_B["delta_aicc"],
}
(RES / "p8_03_summary.json").write_text(json.dumps(summary, indent=2))
print("\n=== ANALYSIS COMPLETE ===")
