"""
app.py
「波智浮」鹹潮模擬、實測佈點與雙能源評估系統（單一檔案整合版）

執行方式：
  1. 啟動互動網頁版（Streamlit）：
       pip install numpy pandas matplotlib streamlit
       streamlit run app.py

  2. 命令列執行核心數值驗證報告（無需安裝 Streamlit / Matplotlib）：
       python app.py --cli

  3. 作為 Python 模組匯入使用核心函式：
       from app import pss78_salinity, simulate_estuary, evaluate_power_budget
"""

from __future__ import annotations
import math
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ==================================================================
# 一、UNESCO PSS-78 (P = 0 dbar) 鹽度換算、溫度補償與氯離子估算
# ==================================================================
C_COEF = (0.6766097, 2.00564e-2, 1.104259e-4, -6.9698e-7, 1.0031e-9)
A_COEF = (0.0080, -0.1692, 25.3851, 14.0941, -7.0261, 2.7081)
B_COEF = (0.0005, -0.0056, -0.0066, -0.0375, 0.0636, -0.0144)
K_PSS = 0.0162
C_35_15_0 = 42.914  # mS/cm (S=35, T=15°C, P=0 dbar)


def r_t(temp_c: float) -> float:
    return sum(c * (temp_c ** i) for i, c in enumerate(C_COEF))


def ec_to_ec25(ec_ms_cm: float, temp_c: float) -> float:
    """將實測電導率折算至 25°C 標準溫度 EC25 (mS/cm)。"""
    return ec_ms_cm * (r_t(25.0) / r_t(temp_c))


def pss78_salinity(ec_ms_cm: float, temp_c: float) -> float:
    """
    計算實用鹽度 S (PSU)。
    注意：標準 PSS-78 官方適用範圍為 2 <= S <= 42 PSU；
    低鹽度 (<2 PSU) 以 0 點與 S=2 PSU 邊界平滑歸零，
    嚴謹淡水/低鹽研究請搭配當地 KCl 標準液標定修正。
    """
    if ec_ms_cm <= 0.0:
        return 0.0
    rt = ec_ms_cm / (C_35_15_0 * r_t(temp_c))
    sq = math.sqrt(max(rt, 0.0))
    s1 = sum(a * (sq ** i) for i, a in enumerate(A_COEF))
    s2 = sum(b * (sq ** i) for i, b in enumerate(B_COEF))
    s_raw = s1 + ((temp_c - 15.0) / (1.0 + K_PSS * (temp_c - 15.0))) * s2
    if s_raw < 2.0:
        s0 = A_COEF[0] + ((temp_c - 15.0) / (1.0 + K_PSS * (temp_c - 15.0))) * B_COEF[0]
        return max(0.0, (s_raw - s0) * (2.0 / max(2.0 - s0, 1e-9)))
    return s_raw


def salinity_to_chloride_mg_l(salinity_psu: float) -> float:
    """Knudsen 海水離子比例近似換算：S ≈ 1.80655 × Cl(‰)。"""
    return max(0.0, salinity_psu * 1000.0 / 1.80655)


def chloride_to_salinity_psu(cl_mg_l: float) -> float:
    return max(0.0, cl_mg_l * 1.80655 / 1000.0)


def invert_ec25_for_salinity(target_psu: float, temp_c: float = 25.0) -> float:
    lo, hi = 0.0, 80.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if pss78_salinity(mid, temp_c) < target_psu:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def build_calibration_table() -> pd.DataFrame:
    """產生常見標準液／參考點對照表 (25°C)。"""
    points = [
        ("純淡水參考", 0.0),
        ("KCl 低鹽參考 (0.80 mS/cm)", 0.8),
        ("KCl 標準液 1.413 mS/cm", 1.413),
        ("鹹淡交界參考 (5.0 mS/cm)", 5.0),
        ("KCl 標準液 12.88 mS/cm", 12.88),
        ("中鹽河口參考 (30.0 mS/cm)", 30.0),
        ("標準海水參考 (S=35 PSU)", 53.065),
    ]
    rows = []
    for name, ec25 in points:
        s = pss78_salinity(ec25, 25.0)
        rows.append({
            "參考點": name,
            "EC25 (mS/cm)": round(ec25, 3),
            "鹽度 (PSU)": round(s, 3),
            "估算 Cl⁻ (mg/L)": round(salinity_to_chloride_mg_l(s), 1),
        })
    return pd.DataFrame(rows)


# ==================================================================
# 二、一維鹹潮混合模擬（參數化情境模型）與誤差擬合
# ==================================================================
def simulate_estuary(
    hours: int = 72,
    dt_min: int = 30,
    max_x_km: float = 50.0,
    dx_km: float = 0.5,
    tide_amp_m: float = 1.2,
    m2_period_h: float = 12.42,
    k1_period_h: float = 23.93,
    k1_ratio: float = 0.35,
    river_discharge_m3s: float = 1200.0,
    q_ref_m3s: float = 1500.0,
    l_base_km: float = 14.0,
    q_exponent: float = 0.38,
    excursion_km: float = 7.5,
    phase_lag_h: float = 1.0,
    s_sea: float = 30.0,
    s_river: float = 0.08,
    profile_exp: float = 1.25,
) -> Dict:
    t_h = np.arange(0.0, hours + dt_min / 60.0, dt_min / 60.0)
    x_grid = np.arange(0.0, max_x_km + dx_km, dx_km)

    norm_factor = 1.0 + k1_ratio
    eta = tide_amp_m * (
        np.sin(2.0 * np.pi * t_h / m2_period_h)
        + k1_ratio * np.sin(2.0 * np.pi * t_h / k1_period_h + 0.6)
    ) / norm_factor

    deta_dt = np.gradient(eta, t_h)
    tide_state = np.where(
        np.abs(deta_dt) < 0.05 * tide_amp_m,
        np.where(eta >= 0.0, "高潮前後", "低潮前後"),
        np.where(deta_dt > 0.0, "漲潮階段", "退潮階段"),
    )

    eta_lag = tide_amp_m * (
        np.sin(2.0 * np.pi * (t_h - phase_lag_h) / m2_period_h)
        + k1_ratio * np.sin(2.0 * np.pi * (t_h - phase_lag_h) / k1_period_h + 0.6)
    ) / norm_factor
    xi_km = excursion_km * (eta_lag / max(tide_amp_m, 1e-6))

    l_mix = l_base_km * ((q_ref_m3s / max(river_discharge_m3s, 50.0)) ** q_exponent)
    x_eff = np.maximum(0.0, x_grid[None, :] - xi_km[:, None])
    s_mat = s_river + (s_sea - s_river) * np.exp(-((x_eff / l_mix) ** profile_exp))

    return {
        "t_h": t_h,
        "eta_m": eta,
        "deta_dt": deta_dt,
        "tide_state": tide_state,
        "x_km": x_grid,
        "s_psu": s_mat,
        "cl_mg_l": s_mat * 1000.0 / 1.80655,
        "l_mix_km": float(l_mix),
    }


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"RMSE": float("nan"), "MAE": float("nan"), "R2": float("nan")}
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def fit_estuary_params(
    obs_t_h: np.ndarray,
    obs_s_psu: np.ndarray,
    station_x_km: float,
    river_discharge_m3s: float = 1200.0,
    tide_amp_m: float = 1.2,
    s_sea: float = 30.0,
    l_range: Tuple[float, float, int] = (6.0, 26.0, 41),
    exc_range: Tuple[float, float, int] = (2.0, 14.0, 25),
) -> Dict:
    """以網格搜尋將 l_base_km 與 excursion_km 擬合至實測時間序列 CSV。"""
    obs_t_h = np.asarray(obs_t_h, dtype=float)
    obs_s_psu = np.asarray(obs_s_psu, dtype=float)
    max_t = int(np.ceil(np.max(obs_t_h))) + 2
    best = {"RMSE": float("inf")}

    for l_base in np.linspace(*l_range):
        for exc in np.linspace(*exc_range):
            sim = simulate_estuary(
                hours=max_t,
                dt_min=15,
                max_x_km=max(50.0, station_x_km + 1.0),
                dx_km=0.5,
                tide_amp_m=tide_amp_m,
                river_discharge_m3s=river_discharge_m3s,
                l_base_km=float(l_base),
                excursion_km=float(exc),
                s_sea=s_sea,
            )
            idx_x = int(np.argmin(np.abs(sim["x_km"] - station_x_km)))
            pred = np.interp(obs_t_h, sim["t_h"], sim["s_psu"][:, idx_x])
            m = calc_metrics(obs_s_psu, pred)
            if m["RMSE"] < best["RMSE"]:
                best = {
                    "l_base_km": round(float(l_base), 2),
                    "excursion_km": round(float(exc), 2),
                    "RMSE": round(m["RMSE"], 3),
                    "MAE": round(m["MAE"], 3),
                    "R2": round(m["R2"], 4),
                    "pred_psu": pred,
                }
    return best


# ==================================================================
# 三、實測佈點選址評估（混合擺幅驗證點 vs. 飲用水臨界預警點）
# ==================================================================
def evaluate_deployment_sites(sim: Dict, cl_threshold_mg_l: float = 250.0) -> pd.DataFrame:
    s_mat = sim["s_psu"]
    x_grid = sim["x_km"]
    thresh_psu = chloride_to_salinity_psu(cl_threshold_mg_l)

    rows: List[Dict] = []
    for i, x in enumerate(x_grid):
        col = s_mat[:, i]
        s_min, s_max, s_mean = float(col.min()), float(col.max()), float(col.mean())
        delta_s = s_max - s_min
        exceed_pct = float(np.mean(col >= thresh_psu)) * 100.0
        crossings = int(np.sum(np.diff((col >= thresh_psu).astype(int)) != 0))
        rows.append({
            "距離河口_km": float(x),
            "最低鹽度_PSU": s_min,
            "最高鹽度_PSU": s_max,
            "平均鹽度_PSU": s_mean,
            "擺幅_dS_PSU": delta_s,
            "超標時間比例_%": exceed_pct,
            "閾值穿越次數": crossings,
        })

    df = pd.DataFrame(rows)
    ds_norm = df["擺幅_dS_PSU"] / max(df["擺幅_dS_PSU"].max(), 1e-6)
    balance = 1.0 - np.abs(df["超標時間比例_%"] / 100.0 - 0.5) * 2.0
    cross_norm = df["閾值穿越次數"] / max(df["閾值穿越次數"].max(), 1)
    front_score = 0.5 * balance + 0.5 * cross_norm
    range_ok = np.where(
        (df["最高鹽度_PSU"] >= 1.5) & (df["最低鹽度_PSU"] <= 15.0),
        1.0,
        np.where(df["最高鹽度_PSU"] >= 0.5, 0.5, 0.1),
    )

    df["混合擺幅分數"] = (0.75 * ds_norm + 0.25 * range_ok) * 100.0
    df["臨界預警分數"] = (0.85 * front_score + 0.15 * ds_norm) * 100.0
    df["綜合推薦分數"] = (0.45 * ds_norm + 0.35 * front_score + 0.20 * range_ok) * 100.0
    return df


# ==================================================================
# 四、雙能源（太陽能＋水波能）電力預算與 7 日 SOC 壓力測試
# ==================================================================
COMM_SPECS = {
    "LoRa":   {"tx_mw": 396.0,  "tx_s": 0.2},  # 3.3V × 120mA
    "NB-IoT": {"tx_mw": 684.0,  "tx_s": 3.0},  # 3.8V × 180mA
    "4G":     {"tx_mw": 1140.0, "tx_s": 5.0},  # 3.8V × 300mA
    "Wi-Fi":  {"tx_mw": 594.0,  "tx_s": 2.0},  # 3.3V × 180mA
}
UPLOAD_RATIOS = {"all": 1.0, "rule": 0.35, "ai": 0.15}
UPLOAD_LABELS = {
    "all": "全部上傳 (100%)",
    "rule": "規則篩查上傳 (35%)",
    "ai": "AI 判斷上傳 (15%)",
}


def evaluate_power_budget(
    solar_w: float = 5.0,
    peak_sun_h: float = 2.5,
    solar_derating: float = 0.50,
    wave_avg_mw: float = 60.0,
    wave_eff: float = 0.70,
    batt_v: float = 3.2,
    batt_ah: float = 6.0,
    batt_usable_frac: float = 0.80,
    sleep_mw: float = 0.5,
    sample_interval_min: int = 10,
    sensor_power_mw: float = 150.0,
    sensor_on_s: float = 3.0,
    sensor_always_on: bool = False,
    comm_mode: str = "LoRa",
    upload_mode: str = "rule",
    conv_eff: float = 0.80,
    init_soc: float = 0.80,
) -> Dict:
    samples_per_day = 1440.0 / max(sample_interval_min, 1)
    tx_per_day = samples_per_day * UPLOAD_RATIOS[upload_mode]
    spec = COMM_SPECS[comm_mode]

    sleep_mwh = sleep_mw * 24.0
    sensor_mwh = (
        sensor_power_mw * 24.0
        if sensor_always_on
        else samples_per_day * (sensor_on_s / 3600.0) * sensor_power_mw
    )
    comm_mwh = tx_per_day * (spec["tx_s"] / 3600.0) * spec["tx_mw"]
    load_gross_wh = ((sleep_mwh + sensor_mwh + comm_mwh) / conv_eff) / 1000.0

    solar_wh = solar_w * peak_sun_h * solar_derating
    wave_wh = (wave_avg_mw / 1000.0) * 24.0 * wave_eff
    batt_total_wh = batt_v * batt_ah
    batt_usable_wh = batt_total_wh * batt_usable_frac

    # Day 1-2 正常；Day 3-5 連續 3 日陰雨無浪壓力測試；Day 6-7 恢復
    weather = [
        (1.0, 1.0), (1.0, 1.0),
        (0.15, 0.20), (0.15, 0.20), (0.15, 0.20),
        (1.0, 1.0), (1.0, 1.0),
    ]
    soc = init_soc
    soc_curve = [round(soc * 100.0, 1)]
    for sf, wf in weather:
        delta_wh = solar_wh * sf + wave_wh * wf - load_gross_wh
        soc = min(1.0, max(0.0, soc + delta_wh / batt_total_wh))
        soc_curve.append(round(soc * 100.0, 1))

    autonomy_days = batt_usable_wh / load_gross_wh if load_gross_wh > 0 else float("inf")
    return {
        "comm_mode": comm_mode,
        "upload_mode": upload_mode,
        "sensor_always_on": sensor_always_on,
        "sleep_mWh": round(sleep_mwh, 2),
        "sensor_mWh": round(sensor_mwh, 2),
        "comm_mWh": round(comm_mwh, 2),
        "load_gross_Wh": round(load_gross_wh, 4),
        "solar_Wh": round(solar_wh, 3),
        "wave_Wh": round(wave_wh, 3),
        "total_in_Wh": round(solar_wh + wave_wh, 3),
        "net_margin_Wh": round(solar_wh + wave_wh - load_gross_wh, 3),
        "batt_usable_Wh": round(batt_usable_wh, 2),
        "autonomy_days": round(autonomy_days, 1),
        "min_soc_7d_%": min(soc_curve),
        "soc_curve_%": soc_curve,
    }


def export_sample_csv(path: str = "bozhifu_sim_sample.csv", station_x_km: float = 12.0) -> str:
    sim = simulate_estuary(river_discharge_m3s=1200.0)
    idx = int(np.argmin(np.abs(sim["x_km"] - station_x_km)))
    df = pd.DataFrame({
        "time_h": sim["t_h"],
        "tide_m": np.round(sim["eta_m"], 3),
        "tide_state": sim["tide_state"],
        "salinity_psu": np.round(sim["s_psu"][:, idx], 3),
        "chloride_mg_L": np.round(sim["cl_mg_l"][:, idx], 1),
    })
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


# ==================================================================
# 五、命令列驗證報告模式（python app.py --cli）
# ==================================================================
def print_cli_report() -> None:
    print("1) PSS-78 標準液對照表 (25°C)：")
    print(build_calibration_table().to_string(index=False))

    sim = simulate_estuary(river_discharge_m3s=1200.0)
    sites = evaluate_deployment_sites(sim)
    best_swing = sites.sort_values("混合擺幅分數", ascending=False).iloc[0]
    best_front = sites.sort_values("臨界預警分數", ascending=False).iloc[0]
    print(f"\n2) 枯水期 Q=1200 m³/s, 鹽水楔特徵長度 L_mix={sim['l_mix_km']:.2f} km")
    print(f"   混合擺幅最佳驗證點: {best_swing['距離河口_km']:.1f} km (擺幅 {best_swing['擺幅_dS_PSU']:.2f} PSU)")
    print(f"   飲用水閾值臨界點  : {best_front['距離河口_km']:.1f} km (穿越 250 mg/L Cl⁻ 共 {int(best_front['閾值穿越次數'])} 次, 超標 {best_front['超標時間比例_%']:.1f}%)")

    p_ok = evaluate_power_budget(comm_mode="LoRa", upload_mode="rule")
    p_bad = evaluate_power_budget(comm_mode="LoRa", upload_mode="all", sensor_always_on=True)
    print("\n3) 雙能源預算 (5W太陽能 + 60mW水波能, 3.2V 6Ah LiFePO4)：")
    print(f"   低功耗 MOSFET 斷電+LoRa 篩查: 日耗電 {p_ok['load_gross_Wh']} Wh vs 日發電 {p_ok['total_in_Wh']} Wh, 最低 SOC={p_ok['min_soc_7d_%']}%")
    print(f"   感測器常開反例 (未斷電)     : 日耗電 {p_bad['load_gross_Wh']} Wh, 最低 SOC={p_bad['min_soc_7d_%']}% (無日照無浪續航 {p_bad['autonomy_days']} 天)")


# ==================================================================
# 六、Streamlit 互動網頁介面（streamlit run app.py）
# ==================================================================
def run_streamlit_app() -> None:
    import matplotlib.pyplot as plt
    import streamlit as st

    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "PingFang TC", "Noto Sans CJK TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    st.set_page_config(page_title="波智浮｜鹹潮模擬與雙能源評估系統", layout="wide")
    st.title("🌊 波智浮｜鹹潮模擬、實測佈點與雙能源評估系統")
    st.caption("基於《波智浮》研究方案：雙能源自給自足 × 鹽度溫度補償 × 一維鹹潮模擬與佈點選址")

    with st.sidebar:
        st.header("水文情境設定")
        preset = st.selectbox("快速情境預設", ["枯水期（鹹潮偏強）", "平水期（標準參考）", "豐水期（徑流壓制）", "自訂"])
        preset_q = {"枯水期（鹹潮偏強）": 1200, "平水期（標準參考）": 2500, "豐水期（徑流壓制）": 6000}.get(preset, 1500)
        q_m3s = st.slider("上游徑流流量 Q (m³/s)", 400, 10000, preset_q, step=100)
        tide_amp = st.slider("潮汐半幅 (m)（約為潮差一半）", 0.4, 2.2, 1.2, step=0.1)
        s_sea = st.slider("河口外海水鹽度 (PSU)", 20.0, 35.0, 30.0, step=0.5)
        l_base = st.slider("基準鹽水楔尺度 L_base (km)", 6.0, 26.0, 14.0, step=0.5)
        excursion = st.slider("潮汐往返位移幅值 (km)", 2.0, 14.0, 7.5, step=0.5)
        cl_thresh = st.number_input("飲用水氯化物警示閾值 (mg/L)", min_value=50.0, value=250.0, step=10.0)

    sim = simulate_estuary(
        hours=72,
        dt_min=30,
        max_x_km=50.0,
        dx_km=0.5,
        tide_amp_m=tide_amp,
        river_discharge_m3s=q_m3s,
        l_base_km=l_base,
        excursion_km=excursion,
        s_sea=s_sea,
    )
    sites_df = evaluate_deployment_sites(sim, cl_threshold_mg_l=cl_thresh)
    thresh_psu = chloride_to_salinity_psu(cl_thresh)

    tab1, tab2, tab3, tab4 = st.tabs([
        "1️⃣ 鹹潮動態模擬與實測對比",
        "2️⃣ 實測佈點選址評估",
        "3️⃣ 鹽度換算與校準",
        "4️⃣ 雙能源自給自足評估",
    ])

    # ---------------- Tab 1 ----------------
    with tab1:
        station_x = st.slider("觀測浮球距離河口位置 x (km)", 0.0, 50.0, 12.0, step=0.5)
        idx_x = int(np.argmin(np.abs(sim["x_km"] - station_x)))
        s_series = sim["s_psu"][:, idx_x]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("特徵混合長度 L_mix", f"{sim['l_mix_km']:.2f} km")
        c2.metric("觀測點鹽度範圍", f"{s_series.min():.2f} – {s_series.max():.2f} PSU")
        c3.metric("單點鹽度擺幅 ΔS", f"{s_series.max() - s_series.min():.2f} PSU")
        c4.metric("超標時間比例", f"{np.mean(s_series >= thresh_psu) * 100:.1f}%")

        uploaded = st.file_uploader("匯入實測對比 CSV（需含欄位：time_h, salinity_psu）", type=["csv"])
        obs_df = None
        fit_curve = None
        if uploaded is not None:
            try:
                raw_df = pd.read_csv(uploaded)
                if {"time_h", "salinity_psu"}.issubset(raw_df.columns):
                    obs_df = raw_df.copy()
                    obs_df["time_h"] = pd.to_numeric(obs_df["time_h"], errors="coerce")
                    obs_df["salinity_psu"] = pd.to_numeric(obs_df["salinity_psu"], errors="coerce")
                    obs_df = obs_df.dropna(subset=["time_h", "salinity_psu"])
                    if len(obs_df) == 0:
                        st.error("CSV 中沒有有效的數值資料列。")
                        obs_df = None
                    else:
                        pred_at_obs = np.interp(obs_df["time_h"].values, sim["t_h"], s_series)
                        metrics = calc_metrics(obs_df["salinity_psu"].values, pred_at_obs)
                        st.success(
                            f"對比誤差：RMSE = {metrics['RMSE']:.3f} PSU ｜ "
                            f"MAE = {metrics['MAE']:.3f} PSU ｜ R² = {metrics['R2']:.3f}"
                        )
                        if st.button("自動擬合 L_base 與潮汐位移幅值至實測 CSV"):
                            fit = fit_estuary_params(
                                obs_df["time_h"].values,
                                obs_df["salinity_psu"].values,
                                station_x,
                                river_discharge_m3s=q_m3s,
                                tide_amp_m=tide_amp,
                                s_sea=s_sea,
                            )
                            fit_sim = simulate_estuary(
                                hours=72,
                                dt_min=30,
                                max_x_km=50.0,
                                dx_km=0.5,
                                tide_amp_m=tide_amp,
                                river_discharge_m3s=q_m3s,
                                l_base_km=fit["l_base_km"],
                                excursion_km=fit["excursion_km"],
                                s_sea=s_sea,
                            )
                            fit_curve = fit_sim["s_psu"][:, idx_x]
                            st.info(
                                f"擬合建議：L_base = {fit['l_base_km']} km, "
                                f"位移 = {fit['excursion_km']} km "
                                f"(RMSE={fit['RMSE']} PSU, R²={fit['R2']})"
                            )
                else:
                    st.error("CSV 需包含欄位 time_h 與 salinity_psu")
            except Exception as exc:
                st.error(f"讀取 CSV 失敗：{exc}")

        fig, ax1 = plt.subplots(figsize=(10, 4.2))
        ax2 = ax1.twinx()
        l1 = ax1.plot(sim["t_h"], s_series, color="#0284c7", linewidth=2, label="模擬鹽度 (PSU)")
        l2 = ax1.axhline(thresh_psu, color="#dc2626", linestyle="--", linewidth=1, label=f"閾值 {cl_thresh:.0f} mg/L Cl⁻ ({thresh_psu:.2f} PSU)")
        handles = list(l1) + [l2]
        if fit_curve is not None:
            lf = ax1.plot(sim["t_h"], fit_curve, color="#16a34a", linestyle="-.", linewidth=1.8, label="擬合後鹽度 (PSU)")
            handles.extend(lf)
        if obs_df is not None:
            sc = ax1.scatter(obs_df["time_h"], obs_df["salinity_psu"], color="#f59e0b", zorder=5, label="實測 CSV")
            handles.append(sc)
        l3 = ax2.plot(sim["t_h"], sim["eta_m"], color="#64748b", alpha=0.55, linestyle=":", label="模擬潮位 (m)")
        handles.extend(l3)
        ax1.set_xlabel("時間 (小時)")
        ax1.set_ylabel("鹽度 (PSU)", color="#0284c7")
        ax2.set_ylabel("潮位高度 (m)", color="#64748b")
        ax1.set_title(f"72 小時潮位與鹽度變化（x = {station_x:.1f} km）")
        ax1.legend(handles, [h.get_label() for h in handles], loc="upper right", fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        out_df = pd.DataFrame({
            "time_h": sim["t_h"],
            "tide_m": np.round(sim["eta_m"], 3),
            "tide_state": sim["tide_state"],
            "salinity_psu": np.round(s_series, 3),
            "chloride_mg_L": np.round(sim["cl_mg_l"][:, idx_x], 1),
        })
        st.download_button(
            "下載當前點模擬 CSV",
            out_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"bozhifu_sim_x{station_x:.1f}km.csv",
            mime="text/csv",
        )

    # ---------------- Tab 2 ----------------
    with tab2:
        best_swing = sites_df.sort_values("混合擺幅分數", ascending=False).iloc[0]
        best_front = sites_df.sort_values("臨界預警分數", ascending=False).iloc[0]
        col1, col2 = st.columns(2)
        col1.info(
            f"**雙目標佈點建議 ① 感測驗證 / 擺幅區**\n\n"
            f"建議位置：**{best_swing['距離河口_km']:.1f} km**\n\n"
            f"鹽度擺幅：**{best_swing['擺幅_dS_PSU']:.2f} PSU**（最適合驗證感測器與潮汐關聯）"
        )
        col2.warning(
            f"**雙目標佈點建議 ② 飲用水臨界預警區**\n\n"
            f"建議位置：**{best_front['距離河口_km']:.1f} km**\n\n"
            f"閾值穿越：**{int(best_front['閾值穿越次數'])} 次**｜超標比例：**{best_front['超標時間比例_%']:.1f}%**"
        )
        st.caption("提示：單憑一個浮球的鹽度讀數無法準確判斷整個河口鹹淡水交界位置，建議搭配多點或對照潮位變化分析。")

        fig2, ax = plt.subplots(figsize=(10, 4))
        line_ds = ax.plot(sites_df["距離河口_km"], sites_df["擺幅_dS_PSU"], label="鹽度擺幅 ΔS (PSU)", color="#0284c7", linewidth=2)
        ax.set_xlabel("距離河口 (km)")
        ax.set_ylabel("鹽度擺幅 ΔS (PSU)", color="#0284c7")
        ax_r = ax.twinx()
        line_fr = ax_r.plot(sites_df["距離河口_km"], sites_df["臨界預警分數"], label="臨界預警分數", color="#ea580c", linestyle="--")
        ax_r.set_ylabel("分數 (0–100)", color="#ea580c")
        ax.set_title("0–50 km 沿程鹽度擺幅與臨界預警適宜度掃描")
        lines = line_ds + line_fr
        ax.legend(lines, [l.get_label() for l in lines], loc="upper right")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

        st.dataframe(sites_df.sort_values("綜合推薦分數", ascending=False).head(15).round(2))

    # ---------------- Tab 3 ----------------
    with tab3:
        c_in1, c_in2 = st.columns(2)
        ec_in = c_in1.number_input("實測電導率 EC (mS/cm)", min_value=0.0, max_value=80.0, value=1.413, step=0.1, format="%.3f")
        temp_in = c_in2.number_input("實測水溫 T (°C)", min_value=0.0, max_value=40.0, value=22.0, step=0.5)
        ec25 = ec_to_ec25(ec_in, temp_in)
        sal = pss78_salinity(ec_in, temp_in)
        cl_est = salinity_to_chloride_mg_l(sal)
        m1, m2, m3 = st.columns(3)
        m1.metric("折算 EC25 (25°C)", f"{ec25:.3f} mS/cm")
        m2.metric("實用鹽度 (PSS-78)", f"{sal:.3f} PSU")
        m3.metric("估算氯離子 Cl⁻", f"{cl_est:.1f} mg/L")
        if sal < 2.0:
            st.caption("⚠️ 目前鹽度 < 2 PSU，低於標準 PSS-78 官方適用下限；系統已採平滑歸零估算，建議現場搭配 KCl 標準液做低鹽線性校準。")
        st.subheader("標準液與參考點對照表 (25°C)")
        st.dataframe(build_calibration_table())
        st.caption(
            f"目前警示閾值 {cl_thresh:.0f} mg/L Cl⁻ 約當 {thresh_psu:.3f} PSU"
            f"（EC25 ≈ {invert_ec25_for_salinity(thresh_psu, 25.0):.3f} mS/cm）。"
        )

    # ---------------- Tab 4 ----------------
    with tab4:
        p1, p2, p3 = st.columns(3)
        solar_w = p1.slider("太陽能板功率 (W)", 1.0, 20.0, 5.0, step=0.5)
        peak_sun = p1.slider("保守有效日照時數 (h/天)", 0.5, 5.5, 2.5, step=0.25)
        wave_mw = p2.slider("水波發電平均輸出 (mW)", 0.0, 300.0, 60.0, step=10.0)
        batt_ah = p2.slider("LiFePO4 電池容量 (Ah @ 3.2V)", 2.0, 20.0, 6.0, step=1.0)
        comm = p3.selectbox("無線通信模組", list(COMM_SPECS.keys()))
        upload = p3.selectbox("上傳策略（第二階段實驗對照）", list(UPLOAD_RATIOS.keys()), format_func=lambda k: UPLOAD_LABELS[k])
        always_on = p3.checkbox("模擬反例：感測器常開（未接 MOSFET 斷電）", value=False)

        res = evaluate_power_budget(
            solar_w=solar_w,
            peak_sun_h=peak_sun,
            wave_avg_mw=wave_mw,
            batt_ah=batt_ah,
            comm_mode=comm,
            upload_mode=upload,
            sensor_always_on=always_on,
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("日均總發電 (保守淨額)", f"{res['total_in_Wh']:.3f} Wh")
        k2.metric("日均總耗電 (含損耗)", f"{res['load_gross_Wh']:.4f} Wh")
        k3.metric("純電池續航 (無光無浪)", f"{res['autonomy_days']:.1f} 天")
        k4.metric("7 日壓力測試最低 SOC", f"{res['min_soc_7d_%']:.1f}%")

        fig4, (ax_bar, ax_soc) = plt.subplots(1, 2, figsize=(11, 3.9))
        labels = ["太陽能淨入", "水波能淨入", "系統日總耗"]
        vals = [res["solar_Wh"], res["wave_Wh"], res["load_gross_Wh"]]
        bars = ax_bar.bar(labels, vals, color=["#f59e0b", "#0284c7", "#ef4444"])
        ymax = max(vals) if max(vals) > 0 else 1.0
        ax_bar.set_ylim(0, ymax * 1.18)
        for bar, v in zip(bars, vals):
            fmt = f"{v:.4f}" if v < 0.5 else f"{v:.3f}"
            ax_bar.text(bar.get_x() + bar.get_width() / 2.0, v + ymax * 0.02, f"{fmt} Wh", ha="center", va="bottom", fontsize=8.5)
        ax_bar.set_ylabel("能量 (Wh / 天)")
        ax_bar.set_title("每日收支平衡")

        days = list(range(8))
        ax_soc.plot(days, res["soc_curve_%"], marker="o", color="#10b981", linewidth=2)
        ax_soc.axvspan(2, 5, color="#cbd5e1", alpha=0.45, label="連續 3 天陰雨無浪")
        ax_soc.set_ylim(0, 105)
        ax_soc.set_xlabel("模擬天數 (Day)")
        ax_soc.set_ylabel("電池電量 SOC (%)")
        ax_soc.set_title("7 日電量壓力測試")
        ax_soc.legend()
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close(fig4)

        st.subheader(f"{comm} 不同上傳策略耗電對照表")
        cmp_rows = []
        for mode in ["all", "rule", "ai"]:
            r = evaluate_power_budget(
                solar_w=solar_w,
                peak_sun_h=peak_sun,
                wave_avg_mw=wave_mw,
                batt_ah=batt_ah,
                comm_mode=comm,
                upload_mode=mode,
                sensor_always_on=always_on,
            )
            cmp_rows.append({
                "上傳策略": UPLOAD_LABELS[mode],
                "休眠耗電 (mWh/天)": r["sleep_mWh"],
                "感測耗電 (mWh/天)": r["sensor_mWh"],
                "通信耗電 (mWh/天)": r["comm_mWh"],
                "含損耗日總耗 (Wh/天)": r["load_gross_Wh"],
                "無光無浪續航 (天)": r["autonomy_days"],
                "7日最低 SOC (%)": r["min_soc_7d_%"],
            })
        st.dataframe(pd.DataFrame(cmp_rows))


if __name__ == "__main__":
    if "--cli" in sys.argv:
        print_cli_report()
    else:
        run_streamlit_app()
