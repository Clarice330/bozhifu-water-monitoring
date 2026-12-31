"""波智浮｜澳門河口鹹潮即時診斷、雲端串接、預測與雙能源評估系統

整合重點：
1. 保留 3 個核心分頁、寬版排版與自訂 KPI 卡片，並相容 Streamlit 1.32–1.5x+。
2. 打通完整閉環：單筆快查／上中下游多站鹹界內插／短序列與 CSV／LoRaWAN 雲端 CSV 即時串接，一鍵帶入 Tab 1 執行分級與 1–6 小時預測。
3. 水文科學嚴謹：25°C 電導率溫度補償（EC25）、PSS-78 實用鹽度與微鹹水區（<2 PSU）平滑換算、psu_to_ec25() 精確反算及單點異常跳變防誤判。
4. 硬體雙能源與模擬：無線模組動態重算功耗、TPL5110 硬體斷電門控對比，以及 30 天澳門河口混合天氣基準模擬曲線。
"""

from __future__ import annotations

import inspect
import io
import re
from datetime import timedelta
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# ---------------------------------------------------------------------------
# 頁面基礎設定與一目了然視覺樣式
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="波智浮｜澳門河口鹹潮診斷、雲端串接與雙能源系統",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1320px; }
      .hero-banner {
        border-radius: 12px; padding: 16px 22px; margin-bottom: 16px;
        border-left: 6px solid #2A82C9; background: #F8FAFC;
        border-top: 1px solid #E2E8F0; border-right: 1px solid #E2E8F0; border-bottom: 1px solid #E2E8F0;
      }
      .status-card {
        border-radius: 12px; padding: 18px 22px; margin: 10px 0 16px 0;
        color: #0F172A; border-left: 7px solid;
      }
      .kpi-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 14px 16px; height: 100%;
      }
      .kpi-label { font-size: 0.84rem; color: #64748B; font-weight: 600; margin-bottom: 4px; }
      .kpi-value { font-size: 1.50rem; font-weight: 800; color: #0F172A; line-height: 1.25; white-space: nowrap; }
      .kpi-sub { font-size: 0.80rem; color: #475569; margin-top: 4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

MODE_SINGLE = "① 單筆即時快查（輸入鹽度／電導率馬上判讀）"
MODE_MULTI = "② 多筆時序／上中下游多站分析（可直接在表格修改數據）"
MODE_SERIES = "③ 示範情境／CSV 上傳／雲端浮球數據（1–6 小時 AI 趨勢預測）"

SRC_DEMO = "內建磨刀門測試情境"
SRC_UPLOAD = "上傳本地實測 CSV"
SRC_CLOUD = "已讀取的雲端硬體數據（Tab 2）"


def _stretch_kwargs(fn) -> dict:
    """相容 Streamlit 1.32–1.5x+ 的寬度伸展參數。"""
    try:
        params = inspect.signature(fn).parameters
        if "width" in params and isinstance(params["width"].default, str):
            return {"width": "stretch"}
        if "use_container_width" in params:
            return {"use_container_width": True}
    except Exception:
        pass
    return {}


# ---------------------------------------------------------------------------
# 水文物理換算模組（EC / EC25 / PSS-78 PSU / Cl- mg/L）
# ---------------------------------------------------------------------------
ALPHA_TEMP = 0.0191  # 標準天然水電導率溫度補償係數 (per °C at 25°C, USGS)
CL_PER_PSU = 553.5   # 氯度換算係數：Cl- (mg/L) ≈ S(PSU) * 1000 / 1.80655 ≈ 553.54 * PSU


def ec_to_ec25(ec_ms_cm: float, temp_c: float) -> float:
    """將實測電導率 (mS/cm) 依 USGS 規範折算至 25°C 標準參考電導率 EC25。"""
    denom = 1.0 + ALPHA_TEMP * (float(temp_c) - 25.0)
    return max(0.0, float(ec_ms_cm) / denom) if denom > 0 else 0.0


def ec25_to_psu(ec25_ms_cm: float) -> float:
    """由 EC25 (mS/cm) 換算實用鹽度 (PSU)，並在 <2 PSU 區間採平滑連續過渡。"""
    if ec25_ms_cm <= 0:
        return 0.0
    r = float(ec25_ms_cm) / 53.065  # 25°C 標準海水 (35 PSU) 電導率約 53.065 mS/cm
    rt = max(r, 0.0)
    sq = np.sqrt(rt)
    a = [0.0080, -0.1692, 25.3851, 14.0941, -7.0261, 2.7081]
    s_pss78 = a[0] + a[1] * sq + a[2] * rt + a[3] * (rt ** 1.5) + a[4] * (rt ** 2) + a[5] * (rt ** 2.5)
    # 淡水至微鹹水（EC25 < 3.6 mS/cm ≈ 2 PSU）以過原點平滑修正，避免 PSS-78 低值截距誤差
    s_low = 0.483 * ec25_ms_cm + 0.011 * (ec25_ms_cm ** 2)
    if ec25_ms_cm < 3.6:
        weight = np.clip((ec25_ms_cm - 1.5) / 2.1, 0.0, 1.0)
        return float(max(0.0, (1.0 - weight) * s_low + weight * max(0.0, s_pss78)))
    return float(max(0.0, s_pss78))


def psu_to_ec25(psu: float) -> float:
    """由實用鹽度 (PSU) 以二分法精確反算對應之 EC25 (mS/cm)，與 ec25_to_psu 嚴格一致。"""
    target = max(0.0, float(psu))
    if target <= 0.0:
        return 0.0
    lo, hi = 0.0, max(1.0, target * 2.0)
    while ec25_to_psu(hi) < target and hi < 200.0:
        hi *= 2.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if ec25_to_psu(mid) < target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def psu_to_cl_mg_l(psu: float) -> float:
    """由實用鹽度 (PSU) 估算氯離子濃度 Cl- (mg/L)。"""
    return max(0.0, float(psu) * CL_PER_PSU)


def cl_to_psu(cl_mg_l: float) -> float:
    """由氯離子濃度 Cl- (mg/L) 反推約當實用鹽度 (PSU)。"""
    return max(0.0, float(cl_mg_l) / CL_PER_PSU)


def convert_any_input(value: float, unit: str, temp_c: float = 25.0) -> dict:
    """統一將任意輸入單位轉換為 (cl_mg_l, psu, ec25_ms_cm, below_pss78_limit)。"""
    val = max(0.0, float(value))
    if unit == "mg/L (氯化物 Cl⁻)":
        cl = val
        psu = cl_to_psu(cl)
        ec25 = psu_to_ec25(psu)
    elif unit == "PSU (實用鹽度 / ‰)":
        psu = val
        cl = psu_to_cl_mg_l(psu)
        ec25 = psu_to_ec25(psu)
    elif unit == "mS/cm (電導率 EC)":
        ec25 = ec_to_ec25(val, temp_c)
        psu = ec25_to_psu(ec25)
        cl = psu_to_cl_mg_l(psu)
    else:  # µS/cm
        ec25 = ec_to_ec25(val / 1000.0, temp_c)
        psu = ec25_to_psu(ec25)
        cl = psu_to_cl_mg_l(psu)

    return {
        "cl_mg_l": round(cl, 1),
        "psu": round(psu, 3),
        "ec25_ms_cm": round(ec25, 3),
        "below_pss78_limit": psu < 2.0,
    }


# ---------------------------------------------------------------------------
# CSV / 雲端表格欄位自動辨識與安全清洗
# ---------------------------------------------------------------------------
def _find_matching_col(columns: list[str], candidates: list[str]) -> str | None:
    norm_map = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in norm_map:
            return norm_map[cand.lower()]
    return None


def parse_salinity_dataframe(
    raw_df: pd.DataFrame,
    time_col: str | None = None,
    value_col: str | None = None,
    value_kind: str | None = None,
    temp_col: str | None = None,
    wl_col: str | None = None,
) -> tuple[pd.DataFrame | None, str]:
    """統一清洗本地 CSV 或雲端硬體 CSV，保留缺值 NaN 以便觸發品質提示。"""
    if raw_df is None or raw_df.empty:
        return None, "資料表為空。"

    cols = list(raw_df.columns)
    t_col = time_col or _find_matching_col(cols, ["timestamp", "created_at", "time", "datetime", "date", "時間", "日期時間"])
    if not t_col or t_col not in cols:
        return None, "找不到時間欄位（建議命名為 timestamp 或 created_at）。"

    work = raw_df.copy()
    work["timestamp"] = pd.to_datetime(work[t_col], errors="coerce")
    if work["timestamp"].notna().sum() == 0:
        return None, f"時間欄位「{t_col}」無法解析為有效時間格式。"

    # 溫度欄
    tc = temp_col if temp_col in cols else _find_matching_col(cols, ["temperature", "temp", "temp_c", "water_temp", "水溫", "溫度"])
    if tc:
        temp_series = pd.to_numeric(work[tc], errors="coerce").fillna(25.0)
    else:
        temp_series = pd.Series(25.0, index=work.index, dtype=float)

    # 水位／潮位欄（選填）
    wc = wl_col if wl_col in cols else _find_matching_col(cols, ["water_level", "tide", "level", "wl", "潮位", "水位"])
    out = pd.DataFrame({"timestamp": work["timestamp"]})
    if wc:
        out["water_level"] = pd.to_numeric(work[wc], errors="coerce")
    if tc:
        out["temperature"] = pd.to_numeric(work[tc], errors="coerce")

    # 鹽度／氯化物／電導率欄
    kind = value_kind
    v_col = value_col if value_col in cols else None
    if v_col is None:
        v_col = _find_matching_col(cols, ["cl_mg_l", "cl", "chloride", "chlorinity", "氯化物", "cl-", "氯離子"])
        if v_col:
            kind = "mg/L (氯化物 Cl⁻)"
    if v_col is None:
        v_col = _find_matching_col(cols, ["salinity", "psu", "sal", "鹽度", "實用鹽度"])
        if v_col:
            kind = "PSU (實用鹽度 / ‰)"
    if v_col is None:
        v_col = _find_matching_col(cols, ["ec_ms_cm", "ec25", "ec", "conductivity", "電導率"])
        if v_col:
            kind = "mS/cm (電導率 EC)"
    if v_col is None:
        v_col = _find_matching_col(cols, ["ec_us_cm", "ec_us", "us_cm"])
        if v_col:
            kind = "µS/cm (電導率 EC)"

    if v_col is None or kind is None:
        return None, "找不到鹽度／氯化物／電導率欄位（例如 cl_mg_l、salinity、ec 或手動指定欄位）。"

    vals = pd.to_numeric(work[v_col], errors="coerce")
    cl_vals = []
    for v, t in zip(vals, temp_series):
        if pd.isna(v):
            cl_vals.append(np.nan)
        else:
            cl_vals.append(convert_any_input(float(v), kind, float(t))["cl_mg_l"])
    out["cl_mg_l"] = cl_vals

    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if out.empty:
        return None, "清洗後沒有有效時間戳紀錄。"
    return out, f"已對應：時間欄「{t_col}」、數值欄「{v_col}」（{kind}）"


# ---------------------------------------------------------------------------
# 澳門水道鹹潮風險評估引擎（結合物理分級 + 潮汐趨勢 + 異常跳變保護）
# ---------------------------------------------------------------------------
def classify_saltwater_intrusion(
    cl_mg_l: float,
    cl_limit: float = 250.0,
    trend_cl_per_h: float = 0.0,
    tide_phase: str = "平潮／未知",
    is_spike: bool = False,
) -> dict:
    """輸出直觀的 4 級鹹潮診斷結果、綜合指數 (0-100) 與操作建議。"""
    if is_spike:
        return {
            "level": "待複核（數值突變）",
            "color": "#D97706",
            "bg": "#FFFBEB",
            "icon": "🟠",
            "score": 65,
            "summary": "偵測到單步劇烈跳變，疑似感測器氣泡、接觸不良或干擾，暫不直接判定嚴重鹹潮。",
            "action": "請先依五步複核流程檢查電極與連線，並以手持儀器複測確認。",
            "water_intake": "暫緩自動判定，優先人工複核",
        }

    ratio = cl_mg_l / max(cl_limit, 1.0)
    base_score = min(65.0, ratio * 55.0)
    trend_score = np.clip((trend_cl_per_h / max(cl_limit * 0.25, 10.0)) * 20.0, -5.0, 20.0)
    tide_bonus = 15.0 if "漲潮" in tide_phase else (5.0 if "高潮" in tide_phase else 0.0)
    score = int(np.clip(round(base_score + max(0.0, trend_score) + tide_bonus), 0, 100))

    if cl_mg_l >= cl_limit * 2.0:
        return {
            "level": "嚴重鹹潮入侵（紅色警報）",
            "color": "#DC2626",
            "bg": "#FEF2F2",
            "icon": "🔴",
            "score": max(score, 85),
            "summary": f"氯化物達 {cl_mg_l:.1f} mg/L（超過 {cl_limit:.0f} mg/L 國標限值 {ratio:.1f} 倍），該水道處於強烈鹹水入侵狀態。",
            "action": "縮短浮球採樣至 5 分鐘，通知管理人員複核；若屬取水口水道，依現場規程評估搶淡或調度水庫儲水。",
            "water_intake": "不適宜直接取淡（高度超標）",
        }
    if cl_mg_l >= cl_limit:
        return {
            "level": "鹹潮超標警示（橙色警報）",
            "color": "#EA580C",
            "bg": "#FFF7ED",
            "icon": "🟠",
            "score": max(score, 68),
            "summary": f"氯化物達 {cl_mg_l:.1f} mg/L，已超過 {cl_limit:.0f} mg/L 飲用水原水氯化物參考閾值。",
            "action": "啟動高頻追蹤（5 分鐘採樣）並比對澳門海事局漲退潮時刻，把握低潮窗口評估水質回落。",
            "water_intake": "超過飲用水原水標準，需複核調度",
        }
    if cl_mg_l >= cl_limit * 0.6 or (cl_mg_l + trend_cl_per_h >= cl_limit and trend_cl_per_h > 0):
        return {
            "level": "鹹潮逼近注意（黃色注意）",
            "color": "#CA8A04",
            "bg": "#FEFCE8",
            "icon": "🟡",
            "score": max(score, 45),
            "summary": f"目前氯化物為 {cl_mg_l:.1f} mg/L（距閾值餘裕 {max(0.0, cl_limit - cl_mg_l):.1f} mg/L），結合趨勢具上溯逼近風險。",
            "action": "密切留意未來 1–6 小時漲潮推升變化，建議開啟端側異常即時上報模式。",
            "water_intake": "尚可取水，但需提防漲潮超標",
        }
    return {
        "level": "淡水／低鹹度正常（綠色安全）",
        "color": "#16A34A",
        "bg": "#F0FDF4",
        "icon": "🟢",
        "score": min(score, 35),
        "summary": f"目前氯化物為 {cl_mg_l:.1f} mg/L，遠低於 {cl_limit:.0f} mg/L 限值，水道維持良好淡水狀態。",
        "action": "維持常規省電模式（15 分鐘採樣、定時打包上傳）即可，節省浮球儲能。",
        "water_intake": "適宜常規取水與監測",
    }


def estimate_salinity_front_km(df_st: pd.DataFrame, cl_limit: float) -> tuple[float | None, str]:
    """依上中下游測站資料線性內插估算鹹界（達 cl_limit 位置）距河口距離 (km)。"""
    clean = df_st.dropna(subset=["距河口距離 (km)", "實測氯化物 Cl⁻ (mg/L)"]).copy()
    clean["dist"] = pd.to_numeric(clean["距河口距離 (km)"], errors="coerce")
    clean["cl"] = pd.to_numeric(clean["實測氯化物 Cl⁻ (mg/L)"], errors="coerce")
    clean = clean.dropna(subset=["dist", "cl"]).sort_values("dist").reset_index(drop=True)
    if len(clean) < 2:
        return None, "測站少於 2 個，無法內插鹹界位置"
    if (clean["cl"] >= cl_limit).all():
        return None, f"鹹界已超過最上游測站（>{clean['dist'].iloc[-1]:.1f} km）"
    if (clean["cl"] < cl_limit).all():
        return None, f"全線測站低於 {cl_limit:.0f} mg/L（鹹界位於河口外側）"

    crossings = []
    for i in range(len(clean) - 1):
        d1, c1 = float(clean["dist"].iloc[i]), float(clean["cl"].iloc[i])
        d2, c2 = float(clean["dist"].iloc[i + 1]), float(clean["cl"].iloc[i + 1])
        if (c1 >= cl_limit > c2) or (c1 < cl_limit <= c2):
            if abs(c2 - c1) > 1e-9:
                km = d1 + (cl_limit - c1) / (c2 - c1) * (d2 - d1)
                crossings.append(km)
    if not crossings:
        return None, "目前分佈未出現單調穿越閾值區間"
    front_km = max(crossings)
    return round(front_km, 1), f"推估鹹界約距河口 {front_km:.1f} km（線性內插）"


# ---------------------------------------------------------------------------
# 時序預測引擎（依樣本量自動切換：阻尼線性趨勢 vs Random Forest 1h 模型）
# ---------------------------------------------------------------------------
def forecast_salinity_series(df: pd.DataFrame, horizon_hours: int = 3) -> dict:
    """對含 timestamp, cl_mg_l (, water_level, temperature) 的時序輸出預測與基準比較。"""
    work = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    valid = work.dropna(subset=["cl_mg_l"]).reset_index(drop=True)
    n = len(valid)
    if n < 2:
        return {
            "mode": "單點模式（需 ≥2 筆才可推算趨勢）",
            "future_df": pd.DataFrame(),
            "trend_per_h": 0.0,
            "metrics": None,
        }

    diffs_min = valid["timestamp"].diff().dt.total_seconds().dropna() / 60.0
    dt_min = float(diffs_min.median()) if not diffs_min.empty else 15.0
    dt_min = max(1.0, dt_min)
    steps_1h = max(1, int(round(60.0 / dt_min)))

    lookback = min(n - 1, max(1, steps_1h))
    dt_h = max(0.05, (valid["timestamp"].iloc[-1] - valid["timestamp"].iloc[-1 - lookback]).total_seconds() / 3600.0)
    trend_per_h = float((valid["cl_mg_l"].iloc[-1] - valid["cl_mg_l"].iloc[-1 - lookback]) / dt_h)

    if n >= 60 and steps_1h <= 12:
        feat_df = valid.copy()
        lags = sorted(set([1, 2, 3, min(6, steps_1h), steps_1h]))
        for lg in lags:
            feat_df[f"cl_lag_{lg}"] = feat_df["cl_mg_l"].shift(lg)
            if "water_level" in feat_df.columns:
                feat_df[f"wl_lag_{lg}"] = feat_df["water_level"].shift(lg)
        mins = feat_df["timestamp"].dt.hour * 60 + feat_df["timestamp"].dt.minute
        feat_df["time_sin"] = np.sin(2 * np.pi * mins / 1440.0)
        feat_df["time_cos"] = np.cos(2 * np.pi * mins / 1440.0)
        feat_df["target_1h"] = feat_df["cl_mg_l"].shift(-steps_1h)
        fcols = [c for c in feat_df.columns if "_lag_" in c or c in ("time_sin", "time_cos")]

        train_ready = feat_df.dropna(subset=fcols + ["target_1h"])
        if len(train_ready) >= 30:
            split = int(len(train_ready) * 0.8)
            tr, te = train_ready.iloc[:split], train_ready.iloc[split:]
            rf = RandomForestRegressor(n_estimators=120, random_state=42, n_jobs=-1)
            rf.fit(tr[fcols], tr["target_1h"])
            pred_te = rf.predict(te[fcols])
            mae_rf = float(mean_absolute_error(te["target_1h"], pred_te))
            mae_base = float(mean_absolute_error(te["target_1h"], te["cl_mg_l"]))
            imp = ((mae_base - mae_rf) / mae_base * 100.0) if mae_base > 1e-6 else 0.0
            metrics = {
                "model_mae": round(mae_rf, 2),
                "baseline_mae": round(mae_base, 2),
                "improvement_pct": round(imp, 1),
            }
            latest_x = feat_df.iloc[[-1]][fcols]
            if not latest_x.isna().any().any():
                pred_1h = float(rf.predict(latest_x)[0])
                last_t = valid["timestamp"].iloc[-1]
                last_v = float(valid["cl_mg_l"].iloc[-1])
                f_rows = [{"timestamp": last_t + timedelta(hours=1), "pred_cl_mg_l": round(max(0.0, pred_1h), 1)}]
                delta_1h = pred_1h - last_v
                for h in range(2, horizon_hours + 1):
                    damped = f_rows[-1]["pred_cl_mg_l"] + delta_1h * (0.65 ** (h - 1))
                    f_rows.append({"timestamp": last_t + timedelta(hours=h), "pred_cl_mg_l": round(max(0.0, damped), 1)})
                return {
                    "mode": f"Random Forest 機器學習時序預測（樣本數 n={n}）",
                    "future_df": pd.DataFrame(f_rows),
                    "trend_per_h": round(pred_1h - last_v, 2),
                    "metrics": metrics,
                }

    last_t = valid["timestamp"].iloc[-1]
    last_v = float(valid["cl_mg_l"].iloc[-1])
    f_rows = []
    cur = last_v
    for h in range(1, horizon_hours + 1):
        cur = max(0.0, cur + trend_per_h * (0.75 ** (h - 1)))
        f_rows.append({"timestamp": last_t + timedelta(hours=h), "pred_cl_mg_l": round(cur, 1)})
    return {
        "mode": f"即時阻尼趨勢外推（短序列 n={n}，累積 ≥60 筆自動切換 Random Forest）",
        "future_df": pd.DataFrame(f_rows),
        "trend_per_h": round(trend_per_h, 2),
        "metrics": None,
    }


# ---------------------------------------------------------------------------
# 內建澳門磨刀門水道演示情境
# ---------------------------------------------------------------------------
def build_demo_scenario(scenario: str) -> pd.DataFrame:
    """生成 4 種澳門磨刀門水道情境 CSV（每 10 分鐘一筆，共 24 小時 = 144 筆）。"""
    rng = np.random.default_rng(42)
    n = 144
    now = pd.Timestamp.now().floor("10min")
    times = pd.date_range(end=now, periods=n, freq="10min")
    t_h = np.arange(n) / 6.0
    tide = 1.55 + 0.72 * np.sin(2 * np.pi * t_h / 12.42) + 0.25 * np.sin(2 * np.pi * t_h / 23.93)
    temp = 21.0 + 0.9 * np.sin(2 * np.pi * (t_h - 8) / 24.0)

    if scenario == "情境 1：平水期正常（低鹹度安全）":
        cl = 38.0 + 18.0 * np.sin(2 * np.pi * (t_h - 0.8) / 12.42) + rng.normal(0, 2.5, n)
    elif scenario == "情境 2：枯水期大潮鹹潮逼近（即將超標）":
        cl = 120.0 + 85.0 * np.sin(2 * np.pi * (t_h - 1.0) / 12.42) + 1.1 * t_h + rng.normal(0, 5.0, n)
    elif scenario == "情境 3：嚴重鹹潮上溯（超過 250 mg/L 警報）":
        cl = 260.0 + 210.0 * np.sin(2 * np.pi * (t_h - 0.9) / 12.42) + 6.5 * t_h + rng.normal(0, 9.0, n)
    else:
        cl = 55.0 + 20.0 * np.sin(2 * np.pi * (t_h - 0.8) / 12.42) + rng.normal(0, 3.0, n)
        cl[-1] = 890.0
        cl[-12:-10] = np.nan

    return pd.DataFrame({
        "timestamp": times,
        "cl_mg_l": np.round(np.clip(cl, 5.0, 5000.0), 1),
        "water_level": np.round(tide, 2),
        "temperature": np.round(temp, 1),
    })


# ---------------------------------------------------------------------------
# 官方公開數據與硬體雲端 CSV 安全抓取
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_macao_raw_water_salinity() -> dict:
    """抓取澳門海事及水務局原水鹹度公告，支援跨行正則解析。"""
    url = "https://www.marine.gov.mo/subpage.aspx?a_id=1706254888"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        text = re.sub(r"<[^>]+>", " ", resp.text)
        text = re.sub(r"\s+", " ", text)
        m = re.search(r"原水鹹度為\s*(\d+(?:\.\d+)?)\s*[-–至~]\s*(\d+(?:\.\d+)?)\s*毫克/升", text)
        if not m:
            m = re.search(r"(\d+(?:\.\d+)?)\s*[-–至~]\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L)", text)
        if m:
            low, high = float(m.group(1)), float(m.group(2))
            return {"ok": True, "low": low, "high": high, "excerpt": m.group(0), "url": url}
        return {"ok": False, "error": "已連線官網，但頁面文字格式變更，請點擊官方連結核對。", "url": url}
    except Exception as exc:
        return {"ok": False, "error": f"暫無法連線澳門海事局官網（{type(exc).__name__}），可改用手動輸入或情境測試。", "url": url}


@st.cache_data(ttl=300, show_spinner=False)
def fetch_hko_tide() -> pd.DataFrame:
    """抓取香港天文台實時潮汐 CSV（珠江口東側參考）。"""
    url = "https://data.weather.gov.hk/weatherAPI/hko_data/tide/ALL_tc.csv"
    try:
        resp = requests.get(url, timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        resp.raise_for_status()
        resp.encoding = resp.apparent_encoding or "utf-8"
        return pd.read_csv(io.StringIO(resp.text))
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_cloud_csv(url: str) -> dict:
    """安全讀取 LoRaWAN/TTN 寫入之公開雲端 CSV（ThingSpeak / Supabase 等）。"""
    clean_url = url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "error": "請輸入有效的 http:// 或 https:// 公開 CSV 網址。"}
    try:
        resp = requests.get(clean_url, timeout=8, headers={"User-Agent": "BoZhiFu-WebApp/2.0"})
        resp.raise_for_status()
        if len(resp.content) > 5 * 1024 * 1024:
            return {"ok": False, "error": "回應檔案超過 5 MB 上限，請縮小查詢筆數（如 results=144）。"}
        resp.encoding = resp.apparent_encoding or "utf-8"
        df = pd.read_csv(io.StringIO(resp.text))
        if df.empty:
            return {"ok": False, "error": "已連線，但回傳的 CSV 沒有任何資料列。"}
        return {"ok": True, "df": df, "url": clean_url}
    except Exception as exc:
        return {"ok": False, "error": f"暫無法讀取該雲端連結（{type(exc).__name__}），請確認 URL 公開權限或網路連線。"}


# ---------------------------------------------------------------------------
# 雙能源動態功耗計算與 30 天混合天氣模擬（對齊 run_30day_simulation.py）
# ---------------------------------------------------------------------------
RADIO_PROFILES = {
    "BLE 低功耗藍牙 (近岸 / 泳池)": {"tx_ma": 22.0, "tx_s": 0.25, "idle_note": "極低功耗，適合近岸中繼或泳池"},
    "LoRaWAN (河口遠距首選)": {"tx_ma": 120.0, "tx_s": 0.45, "idle_note": "遠距低功耗，最適合磨刀門等開闊河口"},
    "NB-IoT (蜂巢物聯網)": {"tx_ma": 210.0, "tx_s": 2.20, "idle_note": "無須自建閘道器，但連線握手較耗電"},
    "4G LTE (高耗電對照)": {"tx_ma": 450.0, "tx_s": 4.50, "idle_note": "頻寬大但能耗極高，需搭配大面積太陽能"},
    "Wi-Fi (近距離對照)": {"tx_ma": 180.0, "tx_s": 1.80, "idle_note": "峰值電流高，須搭配超級電容緩衝"},
}


def compute_power_table(
    module_name: str,
    sample_interval_min: int,
    use_power_gating: bool,
    voltage_v: float = 3.3,
) -> pd.DataFrame:
    """根據選擇的無線模組動態重算 A/B/C 三種上傳策略的真實日耗電（mWh 與 J）。"""
    prof = RADIO_PROFILES[module_name]
    samples_per_day = int(1440 / sample_interval_min)
    standby_ma = 0.000035 if use_power_gating else 0.500
    standby_mwh = standby_ma * voltage_v * 24.0
    sense_active_mwh = samples_per_day * (45.0 * voltage_v * 1.2 / 3600.0)
    if not use_power_gating:
        sense_active_mwh += 15.0 * voltage_v * 24.0

    policies = [
        ("A 組：全部即時上傳 (100%)", 1.00),
        ("B 組：規則篩查＋定時打包 (35%)", 0.35),
        ("C 組：端側精篩／事件觸發 (15%)", 0.15),
    ]
    rows = []
    for label, ratio in policies:
        tx_count = max(1, int(round(samples_per_day * ratio)))
        tx_mwh = tx_count * (prof["tx_ma"] * voltage_v * prof["tx_s"] / 3600.0)
        total_mwh = (standby_mwh + sense_active_mwh + tx_mwh) * 1.15
        rows.append({
            "上傳策略": label,
            "每日發送次數": tx_count,
            "休眠待機 (mWh)": round(standby_mwh, 3),
            "感測採樣 (mWh)": round(sense_active_mwh, 2),
            "無線通信 (mWh)": round(tx_mwh, 2),
            "日總耗電 (mWh)": round(total_mwh, 2),
            "日總耗電 (J)": round(total_mwh * 3.6, 2),
        })
    return pd.DataFrame(rows)


def _daily_wave_mwh(h_m: float, rel_ratio: float, deadband_m: float, eta_total: float, active_h: float = 16.0) -> float:
    rho, g, buoy_d, t_wave = 1010.0, 9.81, 0.16, 2.5
    area_w = np.pi * (buoy_d / 2.0) ** 2
    eff = max(0.0, h_m - deadband_m)
    if eff <= 0.0:
        return 0.0
    stroke = rel_ratio * eff
    avg_f = 0.5 * rho * g * area_w * (stroke / 2.0)
    p_elec_w = (avg_f * stroke / t_wave) * eta_total
    return p_elec_w * 1000.0 * active_h


@st.cache_data(show_spinner=False)
def run_30day_benchmark_simulation() -> pd.DataFrame:
    """重現專案 30 天澳門河口混合天氣基準模擬（V1.0 / V1.1 / V2.0）。"""
    rng = np.random.default_rng(2026)
    load_v10, load_v11, load_v20 = 59.47, 5.22, 12.39
    cap_v10, cap_v11, cap_v20 = 1850.0, 120.0, 7400.0
    e_v10, e_v11, e_v20 = cap_v10 * 0.80, cap_v11 * 0.80, cap_v20 * 0.80

    rows = [{"day": 0, "regime": "初始狀態", "v10_soc_pct": 80.0, "v11_soc_pct": 80.0, "v20_soc_pct": 80.0}]
    for d in range(1, 31):
        if d <= 8:
            wave_cm, psh, regime = rng.uniform(8.5, 13.5), rng.uniform(2.0, 3.2), "常規風浪期"
        elif d <= 12:
            wave_cm, psh, regime = rng.uniform(2.0, 3.8), rng.uniform(2.6, 3.6), "無浪平靜期"
        elif d <= 16:
            wave_cm, psh, regime = rng.uniform(18.0, 25.0), rng.uniform(0.2, 0.5), "陰雨大浪期"
        else:
            wave_cm, psh, regime = rng.uniform(6.5, 15.0), rng.uniform(1.6, 3.0), "枯水大小潮期"

        h_m = wave_cm / 100.0
        gen_v10 = _daily_wave_mwh(h_m, 0.05, 0.10, 0.03)
        gen_v11 = _daily_wave_mwh(h_m, 0.55, 0.035, 0.118)
        gen_v20 = gen_v11 + 0.5 * 1000.0 * psh * 0.45

        e_v10 = float(np.clip(e_v10 + gen_v10 - load_v10, 0.0, cap_v10))
        e_v11 = float(np.clip(e_v11 + gen_v11 - load_v11, 0.0, cap_v11))
        e_v20 = float(np.clip(e_v20 + gen_v20 - load_v20, 0.0, cap_v20))
        rows.append({
            "day": d,
            "regime": regime,
            "v10_soc_pct": round(e_v10 / cap_v10 * 100.0, 1),
            "v11_soc_pct": round(e_v11 / cap_v11 * 100.0, 1),
            "v20_soc_pct": round(e_v20 / cap_v20 * 100.0, 1),
        })
    return pd.DataFrame(rows)


def render_kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{value}</div>
          <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _apply_single_to_tab1(cl_val: float, note: str) -> None:
    st.session_state["tab1_mode"] = MODE_SINGLE
    st.session_state["single_unit"] = "mg/L (氯化物 Cl⁻)"
    st.session_state["single_val_in"] = float(cl_val)
    st.session_state["import_banner"] = note


def _apply_cloud_to_tab1() -> None:
    st.session_state["tab1_mode"] = MODE_SERIES
    st.session_state["series_source"] = SRC_CLOUD
    st.session_state["import_banner"] = "已切換至 Tab 2 讀取的雲端硬體數據，請檢視下方診斷與趨勢預測。"


# ---------------------------------------------------------------------------
# 側邊欄（精簡全域設定）
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ 鹹潮警戒標準設定")
    cl_threshold = st.number_input(
        "飲用水原水氯化物限值 (mg/L)",
        min_value=20.0,
        max_value=2000.0,
        value=250.0,
        step=10.0,
        help="澳門與國家《生活飲用水衛生標準》及 WHO 建議氯化物限值為 250 mg/L。",
    )
    eq_psu = cl_to_psu(cl_threshold)
    eq_ec25 = psu_to_ec25(eq_psu)
    st.caption(f"等效實用鹽度：**{eq_psu:.3f} PSU**（EC25 ≈ **{eq_ec25:.3f} mS/cm**）")

    st.divider()
    with st.expander("🔗 官方公開數據來源（參考連結）", expanded=False):
        st.markdown(
            """
- [澳門海事局｜供澳原水鹹度](https://www.marine.gov.mo/subpage.aspx?a_id=1706254888)
- [澳門海事局｜實況潮汐圖](https://m.marine.gov.mo/seawayScheduled/Tide/PredictedActual.aspx)
- [澳門自來水｜每日水質報告](https://www.macaowater.com/about-macao-water/daily-water-quality-report)
- [香港天文台｜實時潮汐 CSV](https://data.weather.gov.hk/weatherAPI/hko_data/tide/ALL_tc.csv)
- [香港環保署｜歷史水質開放數據](https://data.gov.hk/tc-data/dataset/hk-epd-waterteam-marine-water-quality-historical-data-tc)
            """
        )
    st.info("📌 **系統責任邊界**：本平台僅供水質監測與提醒人員複核，不自動執行停水、閘門或消毒控制。")


# ---------------------------------------------------------------------------
# 主頁標題
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
      <h2 style="margin:0;color:#0F172A;">🌊 波智浮｜澳門河口鹹潮診斷與雙能源平台</h2>
      <div style="color:#475569;font-size:0.92rem;margin-top:4px;">
        輸入鹽度／電導率或串接 LoRaWAN 雲端資料，3 秒完成水道鹹潮分級與 AI 預測 ｜ 硬體穩態 GM = +5.47 cm・浮力儲備 2.32×
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🎯 1. 鹹潮即時診斷與預測（核心）",
    "📡 2. 官方數據與硬體雲端串接",
    "⚡ 3. 波智浮雙能源與省電評估",
])

# ===========================================================================
# TAB 1: 核心閉環 — 輸入鹽度數據／雲端數據 → 立即分析水道鹹潮情況
# ===========================================================================
with tab1:
    if st.session_state.get("import_banner"):
        st.info(f"ℹ️ {st.session_state.pop('import_banner')}")

    input_mode = st.radio(
        "選擇資料輸入方式（支援單筆快查、多測點／時序貼入、CSV 或雲端浮球數據）：",
        [MODE_SINGLE, MODE_MULTI, MODE_SERIES],
        horizontal=True,
        key="tab1_mode",
    )

    # ---------------- 模式 1：單筆即時快查 ----------------
    if input_mode == MODE_SINGLE:
        c_in1, c_in2, c_in3, c_in4 = st.columns([1.3, 1.1, 1.0, 1.1])
        with c_in1:
            unit = st.selectbox(
                "輸入指標與單位",
                ["mg/L (氯化物 Cl⁻)", "PSU (實用鹽度 / ‰)", "mS/cm (電導率 EC)", "µS/cm (電導率 EC)"],
                key="single_unit",
            )
        with c_in2:
            if "single_val_in" not in st.session_state:
                st.session_state["single_val_in"] = 45.0
            val_in = st.number_input("實測數值", min_value=0.0, step=0.1, format="%.3f", key="single_val_in")
        with c_in3:
            temp_in = st.number_input("水溫 (°C)", min_value=0.0, max_value=45.0, value=22.0, step=0.5)
        with c_in4:
            tide_in = st.selectbox("目前潮汐階段（選填）", ["漲潮階段（海水上溯）", "高潮轉折前後", "退潮階段（淡水稀釋）", "平潮／未知"])

        conv = convert_any_input(val_in, unit, temp_in)
        diag = classify_saltwater_intrusion(
            cl_mg_l=conv["cl_mg_l"],
            cl_limit=cl_threshold,
            trend_cl_per_h=0.0,
            tide_phase=tide_in,
        )

        st.markdown(
            f"""
            <div class="status-card" style="background:{diag['bg']};border-left-color:{diag['color']};">
              <div style="font-size:1.25rem;font-weight:800;color:{diag['color']};">
                {diag['icon']} {diag['level']} ｜ 鹹潮綜合風險指數：{diag['score']} / 100
              </div>
              <div style="margin-top:6px;font-size:0.98rem;">{diag['summary']}</div>
              <div style="margin-top:6px;font-size:0.92rem;color:#334155;">
                <strong>取水評估：</strong>{diag['water_intake']} ｜ <strong>建議措施：</strong>{diag['action']}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        render_kpi(k1, "估算氯離子 Cl⁻", f"{conv['cl_mg_l']:.1f} mg/L", f"警示閾值：{cl_threshold:.0f} mg/L")
        render_kpi(k2, "實用鹽度 (PSS-78)", f"{conv['psu']:.3f} PSU", "低於 2 PSU 採微鹹水修正" if conv["below_pss78_limit"] else "標準 PSS-78 區間")
        render_kpi(k3, "25°C 標準電導率 EC25", f"{conv['ec25_ms_cm']:.3f} mS/cm", f"實測水溫 {temp_in:.1f}°C 已補償")
        render_kpi(k4, "距超標安全餘裕", f"{cl_threshold - conv['cl_mg_l']:+.1f} mg/L", "正值安全 / 負值已超標")

        st.caption("⚠️ 科學提醒：單點單次讀數僅反映該測點當下鹹淡程度；若要判斷整條水道「鹹潮上溯速度與空間界線」，請切換上方模式 ② 或 ③。")

    # ---------------- 模式 2：多筆時序／上中下游多站分析 ----------------
    elif input_mode == MODE_MULTI:
        sub_type = st.radio(
            "分析維度：",
            ["水道縱向多站剖析（下游→上游鹹界）", "單站多筆連續輸入（即時計算上升速率與預測）"],
            horizontal=True,
        )
        if sub_type.startswith("水道縱向"):
            st.caption("可直接修改下方表格中各取水口／測站的實測氯化物濃度，即時估算鹹界位置（km）：")
            default_stations = pd.DataFrame({
                "測站名稱": ["河口外圍（下游）", "廣昌泵站（中下游）", "平崗泵站（中游）", "竹洲頭泵站（上游）"],
                "距河口距離 (km)": [2.0, 12.0, 26.0, 42.0],
                "實測氯化物 Cl⁻ (mg/L)": [680.0, 310.0, 145.0, 42.0],
            })
            edited_st = st.data_editor(default_stations, num_rows="dynamic", **_stretch_kwargs(st.data_editor))
            valid_st = edited_st.dropna(subset=["距河口距離 (km)", "實測氯化物 Cl⁻ (mg/L)"])
            if len(valid_st) > 0:
                valid_st = valid_st.sort_values("距河口距離 (km)")
                max_row = valid_st.loc[valid_st["實測氯化物 Cl⁻ (mg/L)"].idxmax()]
                over_cnt = int((valid_st["實測氯化物 Cl⁻ (mg/L)"] >= cl_threshold).sum())
                front_km, front_msg = estimate_salinity_front_km(valid_st, cl_threshold)
                diag = classify_saltwater_intrusion(float(max_row["實測氯化物 Cl⁻ (mg/L)"]), cl_limit=cl_threshold)

                st.markdown(
                    f"""
                    <div class="status-card" style="background:{diag['bg']};border-left-color:{diag['color']};">
                      <div style="font-size:1.15rem;font-weight:800;color:{diag['color']};">
                        {diag['icon']} 水道多站縱向診斷：{over_cnt} / {len(valid_st)} 站達限值（最高：{max_row['測站名稱']} {max_row['實測氯化物 Cl⁻ (mg/L)']:.1f} mg/L）
                      </div>
                      <div style="margin-top:4px;font-size:0.93rem;"><strong>鹹界評估：</strong>{front_msg} ｜ {diag['action']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                fig_sp = go.Figure()
                fig_sp.add_trace(go.Scatter(
                    x=valid_st["距河口距離 (km)"],
                    y=valid_st["實測氯化物 Cl⁻ (mg/L)"],
                    mode="lines+markers+text",
                    text=valid_st["測站名稱"],
                    textposition="top center",
                    line=dict(color="#2A82C9", width=3),
                    marker=dict(size=10),
                    name="實測氯化物",
                ))
                fig_sp.add_hline(y=cl_threshold, line_dash="dash", line_color="#DC2626", annotation_text=f"飲水原水限值 ({cl_threshold:.0f} mg/L)")
                if front_km is not None:
                    fig_sp.add_vline(x=front_km, line_dash="dot", line_color="#D97706", annotation_text=f"推估鹹界 {front_km:.1f} km")
                fig_sp.update_layout(height=360, xaxis_title="距河口距離（km，越右越靠上游）", yaxis_title="氯化物 Cl⁻ (mg/L)", margin=dict(t=30, b=40))
                st.plotly_chart(fig_sp, **_stretch_kwargs(st.plotly_chart))
        else:
            st.caption("直接修改或貼入最近幾筆監測紀錄（至少 2 筆），系統將自動推算每小時上升速率與未來趨勢：")
            now_ts = pd.Timestamp.now().floor("30min")
            default_ts = pd.DataFrame({
                "timestamp": [now_ts - timedelta(minutes=30 * i) for i in reversed(range(6))],
                "cl_mg_l": [85.0, 110.0, 145.0, 185.0, 220.0, 258.0],
            })
            edited_ts = st.data_editor(default_ts, num_rows="dynamic", **_stretch_kwargs(st.data_editor))
            edited_ts["timestamp"] = pd.to_datetime(edited_ts["timestamp"], errors="coerce")
            edited_ts["cl_mg_l"] = pd.to_numeric(edited_ts["cl_mg_l"], errors="coerce")
            edited_ts = edited_ts.dropna(subset=["timestamp", "cl_mg_l"]).sort_values("timestamp")
            if len(edited_ts) >= 2:
                horizon_m2 = st.slider("趨勢預測時長（小時）", 1, 6, 3, key="horizon_m2")
                fc = forecast_salinity_series(edited_ts, horizon_hours=horizon_m2)
                latest_cl = float(edited_ts["cl_mg_l"].iloc[-1])
                diag = classify_saltwater_intrusion(latest_cl, cl_limit=cl_threshold, trend_cl_per_h=fc["trend_per_h"])
                st.markdown(
                    f"""
                    <div class="status-card" style="background:{diag['bg']};border-left-color:{diag['color']};">
                      <div style="font-size:1.18rem;font-weight:800;color:{diag['color']};">
                        {diag['icon']} {diag['level']} ｜ 變化速率：{fc['trend_per_h']:+.1f} mg/L·h
                      </div>
                      <div style="margin-top:4px;font-size:0.93rem;">{diag['summary']} （{fc['mode']}）</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                fig_t = go.Figure()
                fig_t.add_trace(go.Scatter(x=edited_ts["timestamp"], y=edited_ts["cl_mg_l"], mode="lines+markers", name="輸入實測值", line=dict(color="#2A82C9", width=2.5)))
                if not fc["future_df"].empty:
                    conn_x = [edited_ts["timestamp"].iloc[-1]] + list(fc["future_df"]["timestamp"])
                    conn_y = [latest_cl] + list(fc["future_df"]["pred_cl_mg_l"])
                    fig_t.add_trace(go.Scatter(x=conn_x, y=conn_y, mode="lines+markers", name=f"未來 {horizon_m2} 小時趨勢預測", line=dict(color="#E67E22", dash="dash", width=2.5)))
                fig_t.add_hline(y=cl_threshold, line_dash="dot", line_color="#DC2626", annotation_text=f"警戒閾值 ({cl_threshold:.0f} mg/L)")
                fig_t.update_layout(height=340, xaxis_title="時間", yaxis_title="氯化物 Cl⁻ (mg/L)", margin=dict(t=25, b=35))
                st.plotly_chart(fig_t, **_stretch_kwargs(st.plotly_chart))

    # ---------------- 模式 3：情境演示／CSV 上傳／雲端浮球數據 ----------------
    else:
        avail_sources = [SRC_DEMO, SRC_UPLOAD]
        if "cloud_parsed_df" in st.session_state and st.session_state["cloud_parsed_df"] is not None:
            avail_sources.append(SRC_CLOUD)
        if st.session_state.get("series_source") not in avail_sources:
            st.session_state["series_source"] = SRC_DEMO

        c_src1, c_src2, c_src3 = st.columns([1.15, 1.35, 0.85])
        with c_src1:
            src_choice = st.selectbox("資料來源", avail_sources, key="series_source")
        with c_src3:
            horizon_h = st.slider("預測時長 (小時)", min_value=1, max_value=6, value=3, key="horizon_m3")

        df_ts = None
        if src_choice == SRC_DEMO:
            with c_src2:
                scenario = st.selectbox(
                    "一鍵切換磨刀門水道測試情境",
                    [
                        "情境 1：平水期正常（低鹹度安全）",
                        "情境 2：枯水期大潮鹹潮逼近（即將超標）",
                        "情境 3：嚴重鹹潮上溯（超過 250 mg/L 警報）",
                        "情境 4：感測器異常單點跳變與缺值保護測試",
                    ],
                    index=1,
                )
            df_ts = build_demo_scenario(scenario)
        elif src_choice == SRC_UPLOAD:
            with c_src2:
                up_csv = st.file_uploader("上傳實測 CSV（含 timestamp 與 cl_mg_l / salinity / ec）", type=["csv"])
            if up_csv is not None:
                try:
                    raw_df = pd.read_csv(up_csv)
                    parsed, msg = parse_salinity_dataframe(raw_df)
                    if parsed is not None:
                        df_ts = parsed
                        st.caption(f"✅ {msg}")
                    else:
                        st.error(f"CSV 格式錯誤：{msg}")
                except Exception as exc:
                    st.error(f"無法讀取 CSV（{type(exc).__name__}），請確認檔案編碼與欄位格式。")
            else:
                st.info("請上傳 CSV 檔案，或切換至「內建磨刀門測試情境」／先到 Tab 2 讀取雲端硬體數據。")
        else:
            with c_src2:
                st.caption(f"目前使用雲端資料：{st.session_state.get('cloud_parse_msg', '')}")
            df_ts = st.session_state["cloud_parsed_df"]

        if df_ts is not None and not df_ts.empty:
            na_cnt = int(df_ts["cl_mg_l"].isna().sum())
            if na_cnt > 0:
                st.warning(f"⚠️ 資料品質提醒：偵測到 **{na_cnt} 筆缺漏值**，系統已保留標記而不以插值偽造讀數。")

            valid_cl = df_ts["cl_mg_l"].dropna()
            if valid_cl.empty:
                st.error("此資料集所有氯化物／鹽度數值皆為缺值，無法執行診斷與預測。")
            else:
                is_spike = len(valid_cl) >= 2 and abs(float(valid_cl.iloc[-1] - valid_cl.iloc[-2])) >= max(250.0, cl_threshold)
                fc = forecast_salinity_series(df_ts, horizon_hours=horizon_h)
                latest_cl = float(valid_cl.iloc[-1])
                pred_1h = float(fc["future_df"]["pred_cl_mg_l"].iloc[0]) if not fc["future_df"].empty else latest_cl

                tide_phase = "平潮／未知"
                if "water_level" in df_ts.columns and len(df_ts["water_level"].dropna()) >= 4:
                    wl_clean = df_ts["water_level"].dropna()
                    wl_diff = float(wl_clean.iloc[-1] - wl_clean.iloc[-4])
                    tide_phase = "漲潮階段" if wl_diff > 0.04 else ("退潮階段" if wl_diff < -0.04 else "高／低潮轉折前後")

                diag = classify_saltwater_intrusion(
                    latest_cl,
                    cl_limit=cl_threshold,
                    trend_cl_per_h=fc["trend_per_h"],
                    tide_phase=tide_phase,
                    is_spike=is_spike,
                )

                st.markdown(
                    f"""
                    <div class="status-card" style="background:{diag['bg']};border-left-color:{diag['color']};">
                      <div style="font-size:1.22rem;font-weight:800;color:{diag['color']};">
                        {diag['icon']} {diag['level']} ｜ 綜合風險指數：{diag['score']} / 100
                      </div>
                      <div style="margin-top:6px;font-size:0.96rem;">{diag['summary']}</div>
                      <div style="margin-top:6px;font-size:0.90rem;color:#334155;">
                        <strong>取水評估：</strong>{diag['water_intake']} ｜ <strong>處置建議：</strong>{diag['action']}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                k1, k2, k3, k4 = st.columns(4)
                render_kpi(k1, "最新實測氯化物 Cl⁻", f"{latest_cl:.1f} mg/L", f"約當鹽度 {cl_to_psu(latest_cl):.3f} PSU")
                render_kpi(k2, "未來 1 小時預測值", f"{pred_1h:.1f} mg/L", f"變化速率 {fc['trend_per_h']:+.1f} mg/L·h")
                render_kpi(k3, "目前潮汐相位", tide_phase, "結合潮位變化率判讀")
                if fc["metrics"]:
                    m = fc["metrics"]
                    render_kpi(k4, "AI 預測精度驗證", f"誤差降 {m['improvement_pct']:+.1f}%", f"RF MAE {m['model_mae']} vs 基準 {m['baseline_mae']}")
                else:
                    render_kpi(k4, "預測引擎模式", "即時趨勢模式", "累積 ≥60 筆啟用 Random Forest")

                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df_ts["timestamp"], y=df_ts["cl_mg_l"], mode="lines", name="歷史實測氯化物 (mg/L)", line=dict(color="#2A82C9", width=2.4)))
                if is_spike:
                    last_valid_idx = df_ts["cl_mg_l"].last_valid_index()
                    fig.add_trace(go.Scatter(
                        x=[df_ts.loc[last_valid_idx, "timestamp"]],
                        y=[latest_cl],
                        mode="markers",
                        name="異常突變點（待複核）",
                        marker=dict(color="#D97706", size=12, symbol="diamond"),
                    ))
                elif not fc["future_df"].empty:
                    cx = [df_ts["timestamp"].iloc[-1]] + list(fc["future_df"]["timestamp"])
                    cy = [latest_cl] + list(fc["future_df"]["pred_cl_mg_l"])
                    fig.add_trace(go.Scatter(
                        x=cx, y=cy, mode="lines+markers",
                        name=f"未來 1–{horizon_h} 小時預測",
                        line=dict(color="#E67E22", dash="dash", width=2.6),
                        marker=dict(size=8),
                    ))
                fig.add_hline(y=cl_threshold, line_dash="dot", line_color="#DC2626", annotation_text=f"飲水原水限值 ({cl_threshold:.0f} mg/L)")
                fig.add_hline(y=cl_threshold * 0.6, line_dash="dot", line_color="#CA8A04", annotation_text=f"注意門檻 ({cl_threshold * 0.6:.0f} mg/L)")
                fig.update_layout(height=360, xaxis_title="時間", yaxis_title="氯化物 Cl⁻ (mg/L)", legend=dict(orientation="h", y=1.12), margin=dict(t=35, b=35))
                st.plotly_chart(fig, **_stretch_kwargs(st.plotly_chart))

                dl1, dl2 = st.columns(2)
                with dl1:
                    st.download_button(
                        "⬇️ 下載目前輸入／範例 CSV",
                        data=df_ts.to_csv(index=False).encode("utf-8-sig"),
                        file_name="bozhifu_salinity_data.csv",
                        mime="text/csv",
                        **_stretch_kwargs(st.download_button),
                    )
                with dl2:
                    if not fc["future_df"].empty and not is_spike:
                        st.download_button(
                            f"⬇️ 下載未來 {horizon_h} 小時預測 CSV",
                            data=fc["future_df"].to_csv(index=False).encode("utf-8-sig"),
                            file_name="bozhifu_forecast.csv",
                            mime="text/csv",
                            **_stretch_kwargs(st.download_button),
                        )

    with st.expander("📋 查看警報後五步人工複核標準流程（SOP）", expanded=False):
        st.markdown(
            """
1. **檢查資料品質**：確認感測器是否斷線、缺值、低電量或單點突然跳值。
2. **儀器複核讀數**：以附近感測器或手持校準電導率／鹽度計複測，必要時人工採樣。
3. **比對環境背景**：對照澳門海事及水務局同期潮位表、上游降雨與徑流資訊。
4. **依用途分級通報**：若涉及取水口、養殖或生態區，通知管理人員依現場程序處置。
5. **記錄複核結果**：登錄警報時間、實測值與是否誤報，作為後續模型校準依據。
            """
        )

# ===========================================================================
# TAB 2: 官方實時數據與硬體雲端即時串接
# ===========================================================================
with tab2:
    st.subheader("澳門供澳原水鹹度與珠江口參考潮汐（官方公開來源）")
    st.caption("說明：香港天文台實時潮汐位於珠江口東側，僅作區域天文潮相位參考，不可直接等同澳門磨刀門西側潮高基準。")

    col_m1, col_m2 = st.columns([1.2, 1.0])
    with col_m1:
        st.markdown("#### 1. 澳門海事及水務局｜供澳原水鹹度即時擷取")
        macao = fetch_macao_raw_water_salinity()
        if macao["ok"]:
            diag_m = classify_saltwater_intrusion(macao["high"], cl_limit=cl_threshold)
            st.success(f"✅ 已成功解析官網公告：**{macao['excerpt']}**（上限約當 {cl_to_psu(macao['high']):.3f} PSU）")
            st.markdown(f"當前對照 {cl_threshold:.0f} mg/L 閾值狀態：**{diag_m['icon']} {diag_m['level']}**")
            st.button(
                "➡️ 將此公告上限帶入 Tab 1 單筆診斷",
                on_click=_apply_single_to_tab1,
                args=(macao["high"], f"已由 Tab 2 帶入澳門海事局公告上限：{macao['high']:.1f} mg/L"),
            )
        else:
            st.info(f"ℹ️ {macao['error']}")
        st.markdown(f"[前往澳門海事及水務局原水鹹度官網核對]({macao['url']})")

    with col_m2:
        st.markdown("#### 2. 標準液 25°C 換算速查參考")
        ref_samples = [
            ("純淡水參考", 0.0, "mg/L (氯化物 Cl⁻)"),
            ("澳門原水限值 (250 mg/L)", 250.0, "mg/L (氯化物 Cl⁻)"),
            ("常見校準液 (1413 µS/cm)", 1.413, "mS/cm (電導率 EC)"),
            ("河口微鹹水邊界 (2.0 PSU)", 2.0, "PSU (實用鹽度 / ‰)"),
            ("標準海水參考 (35.0 PSU)", 35.0, "PSU (實用鹽度 / ‰)"),
        ]
        ref_rows = []
        for label, val, unit_s in ref_samples:
            c = convert_any_input(val, unit_s, 25.0)
            ref_rows.append({
                "參考水樣 (25°C)": label,
                "EC25 (mS/cm)": c["ec25_ms_cm"],
                "實用鹽度 (PSU)": c["psu"],
                "氯化物 Cl⁻ (mg/L)": c["cl_mg_l"],
            })
        st.dataframe(pd.DataFrame(ref_rows), hide_index=True, **_stretch_kwargs(st.dataframe))

    st.divider()
    st.markdown("#### 3. 波智浮硬體 LoRaWAN → TTN → 雲端資料庫即時串接（選填）")
    st.caption(
        "完整資料鏈路：浮球每 15 分鐘直發 LoRaWAN → 岸邊 TTN 閘道 → "
        "寫入 ThingSpeak / Supabase CSV URL → 本站自動讀取最新水質並可一鍵帶入 Tab 1 診斷預測。"
    )
    cu1, cu2 = st.columns([4.2, 1.0])
    with cu1:
        cloud_url = st.text_input(
            "貼上雲端實時 CSV 連結（例如 ThingSpeak feeds.csv 或 Supabase 公開 CSV）",
            placeholder="https://api.thingspeak.com/channels/YOUR_ID/feeds.csv?results=60",
        )
    with cu2:
        st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
        if st.button("🔄 重新抓取", **_stretch_kwargs(st.button)):
            fetch_cloud_csv.clear()

    if cloud_url.strip():
        cres = fetch_cloud_csv(cloud_url)
        if cres["ok"]:
            cdf = cres["df"]
            st.success(f"✅ 成功讀取雲端浮球數據，共 {len(cdf)} 筆！")
            st.dataframe(cdf.tail(10), hide_index=True, **_stretch_kwargs(st.dataframe))

            parsed_auto, parse_msg = parse_salinity_dataframe(cdf)
            if parsed_auto is None:
                st.caption("尚未自動識別出標準欄位名稱（例如 `field1`），請於下方手動指定對應欄位：")
                mc1, mc2, mc3, mc4 = st.columns(4)
                cols_list = list(cdf.columns)
                with mc1:
                    sel_t = st.selectbox("時間欄", cols_list, key="cloud_t_col")
                with mc2:
                    sel_v = st.selectbox("鹽度／電導率數值欄", cols_list, key="cloud_v_col")
                with mc3:
                    sel_k = st.selectbox(
                        "數值單位",
                        ["mg/L (氯化物 Cl⁻)", "PSU (實用鹽度 / ‰)", "mS/cm (電導率 EC)", "µS/cm (電導率 EC)"],
                        key="cloud_v_kind",
                    )
                with mc4:
                    temp_opts = ["（無，預設 25°C）"] + cols_list
                    sel_temp = st.selectbox("水溫欄（選填）", temp_opts, key="cloud_temp_col")
                tc_use = None if sel_temp == "（無，預設 25°C）" else sel_temp
                parsed_auto, parse_msg = parse_salinity_dataframe(cdf, sel_t, sel_v, sel_k, tc_use)

            if parsed_auto is not None:
                st.session_state["cloud_parsed_df"] = parsed_auto
                st.session_state["cloud_parse_msg"] = parse_msg
                st.caption(f"🔗 {parse_msg}")
                st.button("➡️ 帶入 Tab 1 執行鹹潮診斷與 AI 趨勢預測", on_click=_apply_cloud_to_tab1)
            else:
                st.warning(f"欄位解析提示：{parse_msg}")
        else:
            st.warning(cres["error"])

    st.divider()
    st.markdown("#### 4. 香港天文台實時潮汐快照（珠江口東側參考）")
    hko_df = fetch_hko_tide()
    if not hko_df.empty:
        st.dataframe(hko_df, hide_index=True, **_stretch_kwargs(st.dataframe))
    else:
        st.info("目前無外部網路連線或官方端點暫無回應（離線環境下不影響 Tab 1 與 Tab 3 完整運作）。")

# ===========================================================================
# TAB 3: 波智浮雙能源與省電評估
# ===========================================================================
with tab3:
    st.subheader("波智浮 雙能源（波浪＋太陽能）、LiFePO4 電池與靜水力穩性評估")
    st.caption(
        "硬體配置：採用耐高溫 LiFePO4 3.2V 直驅＋BQ25570 低壓升壓＋TPL5110 15 分鐘直發 LoRa（11.41 mWh/天），"
        "並以閉孔 EVA 浮力圈＋150g 阻尼盤配重達成 GM = +5.47 cm 不倒翁穩態。"
    )

    e1, e2, e3 = st.columns(3)
    with e1:
        radio_mod = st.selectbox("無線通信模組", list(RADIO_PROFILES.keys()), index=1)
        sample_min = st.select_slider("採樣間隔（分鐘）", options=[5, 10, 15, 30, 60], value=15)
        use_gating = st.toggle("啟用 TPL5110 / MOSFET 硬體斷電門控", value=True, help="關閉此項可觀察一般 ESP32 開發板未斷電常耗反例。")
    with e2:
        wave_mw = st.number_input("水波發電平均輸出 (mW)", min_value=0.0, max_value=200.0, value=3.0, step=0.5, help="V1.1 阻尼盤於 10 cm 波高模擬約 3.0 mW。")
        wave_hrs = st.slider("每日有效波浪時長 (h)", 0, 24, 16)
        elec_eff = st.slider("整流穩壓充電效率", 0.30, 0.90, 0.70, 0.05)
    with e3:
        solar_w = st.number_input("輔助太陽能板額定功率 (W，0=純波能)", min_value=0.0, max_value=10.0, value=0.5, step=0.1)
        psh = st.slider("有效等效日照時數 (h/天)", 0.0, 6.0, 1.5, 0.25)
        batt_mah = st.number_input("儲能電池／電容等效容量 (mAh @ 3.7V)", min_value=50, max_value=10000, value=2000, step=100)

    wave_mwh = wave_mw * wave_hrs * elec_eff
    solar_mwh = solar_w * 1000.0 * psh * 0.50
    total_gen_mwh = wave_mwh + solar_mwh

    pwr_df = compute_power_table(radio_mod, sample_min, use_gating)
    b_load_mwh = float(pwr_df.iloc[1]["日總耗電 (mWh)"])
    margin_mwh = total_gen_mwh - b_load_mwh
    autonomy_days = (batt_mah * 3.7) / max(b_load_mwh, 0.01)

    pk1, pk2, pk3, pk4 = st.columns(4)
    render_kpi(pk1, "日均總發電 (保守淨額)", f"{total_gen_mwh:.1f} mWh", f"波能 {wave_mwh:.1f} + 光能 {solar_mwh:.1f}")
    render_kpi(pk2, "B 組策略日均耗電", f"{b_load_mwh:.1f} mWh", f"約 {b_load_mwh * 3.6:.1f} J/天")
    render_kpi(pk3, "每日能量淨餘裕", f"{margin_mwh:+.1f} mWh", "✅ 可達成能源自給" if margin_mwh >= 0 else "⚠️ 需降採樣或加輔助能源")
    render_kpi(pk4, "無波無光純電池續航", f"{autonomy_days:.1f} 天", f"模組：{radio_mod.split(' ')[0]}")

    st.markdown(f"#### {radio_mod} — 三種上傳策略動態耗電對照表（隨上方模組與門控即時重算）")
    st.dataframe(pwr_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    fig_p = go.Figure()
    fig_p.add_trace(go.Bar(x=pwr_df["上傳策略"], y=pwr_df["日總耗電 (mWh)"], name="日總耗電 (mWh)", marker_color=["#94A3B8", "#2A82C9", "#45A29E"]))
    fig_p.add_hline(y=total_gen_mwh, line_dash="dash", line_color="#16A34A", annotation_text=f"日均淨發電 ({total_gen_mwh:.1f} mWh)")
    fig_p.update_layout(height=300, yaxis_title="能量 (mWh/天)", margin=dict(t=30, b=30))
    st.plotly_chart(fig_p, **_stretch_kwargs(st.plotly_chart))

    st.divider()
    st.markdown("#### 30 天澳門河口混合天氣基準模擬（V1.0 → V1.1 → 波光互補＋LoRaWAN 迭代對比）")
    st.caption("依專案 `run_30day_simulation.py` 參數重現（第 9–12 天連續無浪、第 13–16 天連續陰雨大浪；波光互補＋LoRaWAN 基準日耗電 12.39 mWh）。")
    sim_df = run_30day_benchmark_simulation()
    fig_sim = go.Figure()
    fig_sim.add_vrect(x0=9, x1=12, fillcolor="#FEF3C7", opacity=0.55, line_width=0, annotation_text="無浪期", annotation_position="top left")
    fig_sim.add_vrect(x0=13, x1=16, fillcolor="#E0F2FE", opacity=0.55, line_width=0, annotation_text="陰雨大浪", annotation_position="top left")
    fig_sim.add_trace(go.Scatter(x=sim_df["day"], y=sim_df["v10_soc_pct"], name="V1.0 無門控純波能", line=dict(color="#DC2626", dash="dash", width=2.2)))
    fig_sim.add_trace(go.Scatter(x=sim_df["day"], y=sim_df["v11_soc_pct"], name="V1.1 阻尼盤純波能＋門控", line=dict(color="#E67E22", width=2.2)))
    fig_sim.add_trace(go.Scatter(x=sim_df["day"], y=sim_df["v20_soc_pct"], name="波光互補＋LoRaWAN", line=dict(color="#45A29E", width=3.0)))
    fig_sim.update_layout(
        height=330,
        xaxis_title="部署天數 (天)",
        yaxis_title="剩餘電量 SoC (%)",
        yaxis=dict(range=[-5, 108]),
        legend=dict(orientation="h", y=1.15),
        margin=dict(t=40, b=35),
    )
    st.plotly_chart(fig_sim, **_stretch_kwargs(st.plotly_chart))