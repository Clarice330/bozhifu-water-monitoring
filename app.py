from __future__ import annotations

import hashlib
import inspect
import io
import math
import re
from datetime import datetime, timedelta
from pathlib import Path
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
    page_title="波智浮｜澳門河口鹹潮診斷、預測與雙能源系統",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.25rem; padding-bottom: 2rem; max-width: 1320px; }
      .hero-banner {
        border-radius: 12px; padding: 14px 20px; margin-bottom: 12px;
        border-left: 6px solid #2A82C9; background: #F8FAFC;
        border-top: 1px solid #E2E8F0; border-right: 1px solid #E2E8F0; border-bottom: 1px solid #E2E8F0;
      }
      .status-card {
        border-radius: 12px; padding: 16px 20px; margin: 4px 0 12px 0;
        color: #0F172A; border-left: 7px solid;
      }
      .kpi-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 12px 14px; height: 100%;
      }
      .kpi-label { font-size: 0.82rem; color: #64748B; font-weight: 600; margin-bottom: 4px; }
      .kpi-value { font-size: 1.38rem; font-weight: 800; color: #0F172A; line-height: 1.25; }
      .kpi-sub { font-size: 0.78rem; color: #475569; margin-top: 4px; line-height: 1.3; }
    </style>
    """,
    unsafe_allow_html=True,
)

TIDE_OPTIONS = [
    "平潮／未知",
    "漲潮階段（海水上溯）",
    "高潮轉折前後",
    "退潮階段（淡水稀釋）",
]

UNIT_OPTIONS = [
    "mg/L (氯化物 Cl⁻)",
    "PSU (實用鹽度 / ‰)",
    "mS/cm (電導率 EC)",
    "µS/cm (電導率 EC)",
]

TABLE_COLUMNS = ["時間／測點", "實測數值", "水溫 (°C)", "距河口距離 (km, 選填)"]
DEFAULT_CL_LIMIT = 250.0
NACL_CL_RATIO = 35.453 / (22.98976928 + 35.453)  # ≈ 0.6066 (1 g/L NaCl ≈ 606.6 mg/L Cl-)

_RE_FULL_DT = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$")
_RE_MD_TIME = re.compile(r"^\d{1,2}[-/]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?$")
_RE_TIME_ONLY = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")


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


def _is_valid_num(val) -> bool:
    if val is None or isinstance(val, bool):
        return False
    try:
        f = float(val)
        return not math.isnan(f) and not math.isinf(f)
    except (TypeError, ValueError):
        return False


def _df_signature(df: pd.DataFrame) -> str:
    """產生表格內容指紋，用來偵測使用者是否已修改剛載入的官方區間資料。"""
    norm_rows = []
    for _, row in df.iterrows():
        raw_l = row.get("時間／測點")
        label = "" if raw_l is None or (isinstance(raw_l, float) and math.isnan(raw_l)) else str(raw_l).strip()
        val = f"{float(row.get('實測數值')):.4f}" if _is_valid_num(row.get("實測數值")) else ""
        tmp = f"{float(row.get('水溫 (°C)')):.2f}" if _is_valid_num(row.get("水溫 (°C)")) else ""
        dst = f"{float(row.get('距河口距離 (km, 選填)')):.2f}" if _is_valid_num(row.get("距河口距離 (km, 選填)")) else ""
        norm_rows.append(f"{label}|{val}|{tmp}|{dst}")
    return hashlib.sha256("\n".join(norm_rows).encode("utf-8")).hexdigest()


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
    return max(0.0, float(psu) * CL_PER_PSU)


def cl_to_psu(cl_mg_l: float) -> float:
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
# 表格預設資料生成器
# ---------------------------------------------------------------------------
def make_default_input_df() -> pd.DataFrame:
    """預設 3 筆時序範例，讓一打開網頁即可同時看到診斷結果與未來幾小時預測曲線。"""
    return pd.DataFrame(
        [
            {"時間／測點": "10:00", "實測數值": 95.0, "水溫 (°C)": 21.0, "距河口距離 (km, 選填)": np.nan},
            {"時間／測點": "11:00", "實測數值": 120.0, "水溫 (°C)": 21.5, "距河口距離 (km, 選填)": np.nan},
            {"時間／測點": "12:00", "實測數值": 148.0, "水溫 (°C)": 22.0, "距河口距離 (km, 選填)": np.nan},
        ],
        columns=TABLE_COLUMNS,
    )


def make_single_row_df() -> pd.DataFrame:
    """重置表格後回到的乾淨單列範例。"""
    return pd.DataFrame(
        [{"時間／測點": "實測樣本 1", "實測數值": 45.0, "水溫 (°C)": 22.0, "距河口距離 (km, 選填)": np.nan}],
        columns=TABLE_COLUMNS,
    )


def make_offline_official_demo_df() -> pd.DataFrame:
    """無法連線澳門海事局官網時的離線參考範例（明確標記非即時連線）。"""
    return pd.DataFrame(
        [
            {"時間／測點": "離線參考範例（低值）", "實測數值": 80.0, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan},
            {"時間／測點": "離線參考範例（高值）", "實測數值": 210.0, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan},
        ],
        columns=TABLE_COLUMNS,
    )


# ---------------------------------------------------------------------------
# 智慧時間戳解析（用於把表格轉換成可供預測的標準時序 DataFrame）
# ---------------------------------------------------------------------------
def _parse_single_timestamp(label: str, ref_date) -> pd.Timestamp | None:
    s = label.strip()
    if not s:
        return None
    if _RE_FULL_DT.match(s):
        ts = pd.to_datetime(s, errors="coerce")
        return None if pd.isna(ts) else pd.Timestamp(ts)
    if _RE_MD_TIME.match(s):
        ts = pd.to_datetime(f"{ref_date.year}-{s.replace('/', '-')}", errors="coerce")
        return None if pd.isna(ts) else pd.Timestamp(ts)
    m = _RE_TIME_ONLY.match(s)
    if m:
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)
        if 0 <= hh <= 23 and 0 <= mm <= 59 and 0 <= ss <= 59:
            return pd.Timestamp(ref_date.year, ref_date.month, ref_date.day, hh, mm, ss)
    return None


def build_timeseries_from_table_rows(
    series_rows: list[dict],
    fallback_interval_min: int = 15,
    cloud_wl_map: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, bool, str]:
    """
    將表格中的列轉換為標準時序 DataFrame（欄位：timestamp, label, cl_mg_l, 選配 water_level）。
    回傳：(df_ts, used_parsed_time, note_text)
    """
    if not series_rows:
        return pd.DataFrame(columns=["timestamp", "label", "cl_mg_l"]), False, "尚無有效數據"

    ref_date = datetime.now().date()
    parsed_list = [_parse_single_timestamp(r["raw_label"], ref_date) for r in series_rows]
    non_null_count = sum(ts is not None for ts in parsed_list)
    unique_parsed = {ts for ts in parsed_list if ts is not None}

    if non_null_count == len(series_rows) and len(unique_parsed) >= min(2, len(series_rows)):
        # 處理純時刻跨午夜（例如 23:00 -> 00:00）
        if all(_RE_TIME_ONLY.match(r["raw_label"].strip()) for r in series_rows):
            adj = []
            day_offset = 0
            prev_ts = None
            for ts in parsed_list:
                cand = ts + timedelta(days=day_offset)
                if prev_ts is not None and prev_ts.hour >= 18 and cand.hour < 6 and cand < prev_ts:
                    day_offset += 1
                    cand = ts + timedelta(days=day_offset)
                adj.append(cand)
                prev_ts = cand
            timestamps = adj
        else:
            timestamps = parsed_list
        used_parsed = True
        note = "自動解析表格「時間／測點」欄位為時間軸"
    else:
        end_t = pd.Timestamp.now().floor("min")
        n = len(series_rows)
        timestamps = [end_t - timedelta(minutes=int(fallback_interval_min) * (n - 1 - i)) for i in range(n)]
        used_parsed = False
        note = f"未偵測到標準時間格式，改依預設每筆間隔 {fallback_interval_min} 分鐘推算時間軸"

    records = []
    for r, ts in zip(series_rows, timestamps):
        rec = {
            "timestamp": pd.Timestamp(ts),
            "label": r["label"],
            "cl_mg_l": r["cl_mg_l"],
        }
        if cloud_wl_map:
            wl = cloud_wl_map.get(pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M:%S"))
            if wl is None:
                wl = cloud_wl_map.get(pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M"))
            if wl is not None and not pd.isna(wl):
                rec["water_level"] = float(wl)
        records.append(rec)

    df_ts = pd.DataFrame(records).sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if "water_level" in df_ts.columns and df_ts["water_level"].notna().sum() < 4:
        df_ts = df_ts.drop(columns=["water_level"])
    return df_ts, used_parsed, note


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
    """統一清洗雲端硬體 CSV，保留缺值 NaN 以便觸發品質提示。"""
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

    tc = temp_col if temp_col in cols else _find_matching_col(cols, ["temperature", "temp", "temp_c", "water_temp", "水溫", "溫度"])
    if tc:
        temp_series = pd.to_numeric(work[tc], errors="coerce").fillna(25.0)
    else:
        temp_series = pd.Series(25.0, index=work.index, dtype=float)

    wc = wl_col if wl_col in cols else _find_matching_col(cols, ["water_level", "tide", "level", "wl", "潮位", "水位"])
    out = pd.DataFrame({"timestamp": work["timestamp"]})
    if wc:
        out["water_level"] = pd.to_numeric(work[wc], errors="coerce")
    if tc:
        out["temperature"] = pd.to_numeric(work[tc], errors="coerce")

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
    out["cl_mg_l"] = [
        np.nan if pd.isna(v) else convert_any_input(float(v), kind, float(t))["cl_mg_l"]
        for v, t in zip(vals, temp_series)
    ]

    out = out.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if out.empty:
        return None, "清洗後沒有有效時間戳紀錄。"
    return out, f"已對應：時間欄「{t_col}」、數值欄「{v_col}」（{kind}）"


# ---------------------------------------------------------------------------
# 全站唯一鹹潮風險判定引擎（嚴格分帶、零重疊、健康指數 = 100 - 風險指數）
# ---------------------------------------------------------------------------
def classify_saltwater_intrusion(
    cl_mg_l: float,
    cl_limit: float = DEFAULT_CL_LIMIT,
    trend_cl_per_h: float = 0.0,
    tide_phase: str = "平潮／未知",
    is_spike: bool = False,
) -> dict:
    """
    全站唯一判定函式（保證等級、風險指數、健康指數與餘裕說明 100% 同步）：
      - 正常（安全）    ：風險指數 0–39 ｜ 健康指數 61–100
      - 注意（逼近）    ：風險指數 40–64｜ 健康指數 36–60
      - 警戒（超標）    ：風險指數 65–84｜ 健康指數 16–35
      - 危險（嚴重超標）：風險指數 85–100｜ 健康指數 0–15
      - 待複核（突變）  ：風險指數與健康指數暫緩評分（None）
    """
    if is_spike:
        return {
            "level_code": -1,
            "short": "待複核",
            "level": "待複核（數值突變）",
            "color": "#D97706",
            "bg": "#FFFBEB",
            "icon": "🟠",
            "score": None,
            "health_score": None,
            "margin_value": "暫緩判定",
            "margin_sub": "單步跳變過大，請先人工複核",
            "summary": "偵測到單步劇烈跳變，疑似感測器氣泡、接觸不良或干擾，暫不納入常規風險評分與趨勢預測。",
            "action": "請先依五步複核流程檢查電極與連線，並以手持儀器複測確認。",
            "water_intake": "暫緩自動判定，優先人工複核",
        }

    cl = max(0.0, float(cl_mg_l))
    limit = max(1.0, float(cl_limit))
    warn_line = limit * 0.6
    severe_line = limit * 2.0
    ratio = cl / limit

    # 趨勢與潮汐僅作為「同等級內微調」（0..5 分），確保絕不跨帶出現矛盾分數
    trend_adj = 0.0
    if trend_cl_per_h > 0:
        trend_adj += min(3.0, (trend_cl_per_h / max(limit * 0.25, 10.0)) * 3.0)
    if "漲潮" in tide_phase:
        trend_adj += 2.0
    elif "高潮" in tide_phase:
        trend_adj += 1.0

    # 嚴重超標：>= 2.0 × limit -> 85..100
    if cl >= severe_line:
        prog = min(1.0, (cl - severe_line) / max(severe_line, 1.0))
        score = int(np.clip(round(85.0 + prog * 13.0 + min(2.0, trend_adj * 0.4)), 85, 100))
        return {
            "level_code": 3,
            "short": "危險",
            "level": "嚴重鹹潮入侵（紅色警報）",
            "color": "#DC2626",
            "bg": "#FEF2F2",
            "icon": "🔴",
            "score": score,
            "health_score": 100 - score,
            "margin_value": f"超標 +{cl - limit:.1f} mg/L",
            "margin_sub": f"已達限值的 {ratio:.2f} 倍（嚴重）",
            "summary": f"氯化物達 {cl:.1f} mg/L（超過 {limit:.0f} mg/L 限值 {ratio:.2f} 倍），該水道處於強烈鹹水入侵狀態。",
            "action": "縮短浮球採樣至 5 分鐘，通知管理人員複核；若屬取水口水道，依現場規程評估搶淡或調度水庫儲水。",
            "water_intake": "不適宜直接取淡（嚴重超標）",
        }

    # 超標警示：1.0 × limit <= cl < 2.0 × limit -> 65..84
    if cl >= limit:
        prog = (cl - limit) / max(severe_line - limit, 1e-6)
        score = int(np.clip(round(65.0 + prog * 16.0 + min(3.0, trend_adj * 0.6)), 65, 84))
        return {
            "level_code": 2,
            "short": "警戒",
            "level": "鹹潮超標警示（橙色警報）",
            "color": "#EA580C",
            "bg": "#FFF7ED",
            "icon": "🟠",
            "score": score,
            "health_score": 100 - score,
            "margin_value": f"超標 +{cl - limit:.1f} mg/L",
            "margin_sub": f"已達限值的 {ratio:.2f} 倍（超標）",
            "summary": f"氯化物達 {cl:.1f} mg/L，已超過 {limit:.0f} mg/L 飲用水原水氯化物參考閾值。",
            "action": "啟動高頻追蹤（5 分鐘採樣）並比對澳門海事局漲退潮時刻，把握低潮窗口評估水質回落。",
            "water_intake": "超過飲用水原水標準，需複核調度",
        }

    # 注意／逼近：0.6 × limit <= cl < limit 或 1 小時趨勢恐破限值 -> 40..64
    trend_cross = (trend_cl_per_h > 0) and ((cl + trend_cl_per_h) >= limit)
    if cl >= warn_line or trend_cross:
        if cl >= warn_line:
            prog = (cl - warn_line) / max(limit - warn_line, 1e-6)
            summary = f"目前氯化物為 {cl:.1f} mg/L（已達注意線 {warn_line:.0f} mg/L，距超標尚餘 {limit - cl:.1f} mg/L）。"
            margin_sub = "已達注意線，距超標仍差正值"
        else:
            prog = max(0.0, cl / max(limit, 1e-6))
            summary = (
                f"目前氯化物為 {cl:.1f} mg/L（尚未達注意線），但依上升速率 {trend_cl_per_h:+.1f} mg/L·h "
                f"推估 1 小時後恐達 {cl + trend_cl_per_h:.1f} mg/L。"
            )
            margin_sub = "當下未超標，但趨勢逼近限值"
        score = int(np.clip(round(40.0 + prog * 20.0 + min(4.0, trend_adj * 0.8)), 40, 64))
        return {
            "level_code": 1,
            "short": "注意",
            "level": "鹹潮逼近注意（黃色注意）",
            "color": "#CA8A04",
            "bg": "#FEFCE8",
            "icon": "🟡",
            "score": score,
            "health_score": 100 - score,
            "margin_value": f"距超標 +{limit - cl:.1f} mg/L",
            "margin_sub": margin_sub,
            "summary": summary,
            "action": "密切留意未來 1–6 小時漲潮推升變化，建議開啟端側異常即時上報模式。",
            "water_intake": "尚未超標，但需提防漲潮升濃",
        }

    # 正常（安全）：cl < 0.6 × limit 且無 1h 破線趨勢 -> 0..39
    prog = cl / max(warn_line, 1e-6)
    score = int(np.clip(round(prog * 34.0 + min(5.0, trend_adj)), 0, 39))
    return {
        "level_code": 0,
        "short": "正常",
        "level": "淡水／低鹹度正常（綠色安全）",
        "color": "#16A34A",
        "bg": "#F0FDF4",
        "icon": "🟢",
        "score": score,
        "health_score": 100 - score,
        "margin_value": f"距注意 +{warn_line - cl:.1f} mg/L",
        "margin_sub": f"距超標限值尚餘 {limit - cl:.1f} mg/L（安全）",
        "summary": f"目前氯化物為 {cl:.1f} mg/L，低於注意線 {warn_line:.0f} mg/L 與限值 {limit:.0f} mg/L，處於安全淡水狀態。",
        "action": "維持常規省電模式（15 分鐘採樣、定時打包上傳）即可，節省浮球儲能。",
        "water_intake": "適宜常規取水與監測",
    }


def render_top_status_block(
    container,
    diag: dict,
    cl_mg_l: float,
    psu: float,
    ec25_ms_cm: float,
    sample_label: str,
    source_label: str,
    cl_threshold: float,
    temp_note: str = "",
    extra_warning: str | None = None,
) -> None:
    """在 Tab 1 最上方渲染統一的「鹹潮綜合風險指數」橫幅與 4 張 KPI 卡。"""
    with container:
        score_str = f"{diag['score']} / 100" if diag["score"] is not None else "待複核"
        health_str = f"{diag['health_score']} / 100" if diag["health_score"] is not None else "待複核"
        st.markdown(
            f"""
            <div class="status-card" style="background:{diag['bg']};border-left-color:{diag['color']};">
              <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:6px;">
                <div style="font-size:1.22rem;font-weight:800;color:{diag['color']};">
                  {diag['icon']} {diag['level']} ｜ 鹹潮綜合風險指數：{score_str}
                </div>
                <div style="font-size:0.82rem;color:#475569;">
                  顯示樣本：<strong>{sample_label}</strong> ｜ 來源：{source_label} ｜ 門檻：{cl_threshold:.0f} mg/L
                </div>
              </div>
              <div style="margin-top:6px;font-size:0.95rem;">{diag['summary']}</div>
              <div style="margin-top:5px;font-size:0.89rem;color:#334155;">
                <strong>取水評估：</strong>{diag['water_intake']} ｜ <strong>建議措施：</strong>{diag['action']}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        k1, k2, k3, k4 = st.columns(4)
        render_kpi(k1, "鹹潮綜合風險指數", score_str, f"越低越安全 · 等級：{diag['short']}")
        render_kpi(k2, "整體健康指數", health_str, "= 100 − 風險指數（完全同步）" if diag["score"] is not None else "突變異常暫緩計算")
        sub_ec = f"{psu:.3f} PSU · EC25 {ec25_ms_cm:.3f} mS/cm"
        if temp_note:
            sub_ec += f"（{temp_note}）"
        render_kpi(k3, "估算氯離子 Cl⁻", f"{cl_mg_l:.1f} mg/L", sub_ec)
        render_kpi(k4, "警戒線餘裕／超標", diag["margin_value"], diag["margin_sub"])

        if extra_warning:
            st.warning(extra_warning)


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
# 時序預測引擎（短序列阻尼線性趨勢 vs ≥60 筆 Random Forest 1h 模型）
# ---------------------------------------------------------------------------
def forecast_salinity_series(df: pd.DataFrame, horizon_hours: int = 3) -> dict:
    """對含 timestamp, cl_mg_l (, water_level) 的時序輸出未來 1–6 小時預測與基準比較。"""
    work = df.sort_values("timestamp", kind="mergesort").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    valid = work.dropna(subset=["cl_mg_l"]).reset_index(drop=True)
    n = len(valid)
    if n < 2:
        return {
            "mode": "單點模式（表格需 ≥2 筆才可推算趨勢）",
            "future_df": pd.DataFrame(),
            "trend_per_h": 0.0,
            "metrics": None,
        }

    diffs_min = valid["timestamp"].diff().dt.total_seconds().dropna() / 60.0
    pos_diffs = diffs_min[diffs_min > 0]
    dt_min = float(pos_diffs.median()) if not pos_diffs.empty else 15.0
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
                f_rows = [{"horizon_h": 1, "timestamp": last_t + timedelta(hours=1), "pred_cl_mg_l": round(max(0.0, pred_1h), 1)}]
                delta_1h = pred_1h - last_v
                for h in range(2, horizon_hours + 1):
                    damped = f_rows[-1]["pred_cl_mg_l"] + delta_1h * (0.65 ** (h - 1))
                    f_rows.append({"horizon_h": h, "timestamp": last_t + timedelta(hours=h), "pred_cl_mg_l": round(max(0.0, damped), 1)})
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
        f_rows.append({"horizon_h": h, "timestamp": last_t + timedelta(hours=h), "pred_cl_mg_l": round(cur, 1)})
    return {
        "mode": f"即時阻尼趨勢外推（短序列 n={n}，累積 ≥60 筆自動切換 Random Forest）",
        "future_df": pd.DataFrame(f_rows),
        "trend_per_h": round(trend_per_h, 2),
        "metrics": None,
    }


# ---------------------------------------------------------------------------
# 官方當日區間：半日潮汐情境推估 ＋ 歷史公告自動累積
# ---------------------------------------------------------------------------
OFFICIAL_HISTORY_PATH = Path("official_salinity_history.csv")
HISTORY_COLS = ["fetched_at", "low_mg_l", "high_mg_l", "mid_mg_l", "excerpt"]


def forecast_from_official_range(
    low_cl: float,
    high_cl: float,
    horizon_hours: int = 3,
    tide_phase: str = "平潮／未知",
    scenario_mode: str = "tide_band",
    tide_period_h: float = 12.42,
) -> dict:
    """
    將官方當日低值–高值區間 [low_cl, high_cl] 轉為未來 1–horizon_hours 小時的情境推估。
    嚴格收斂於官方公告邊界內，明確區別於連續實測時序回歸。
    """
    lo = max(0.0, float(min(low_cl, high_cl)))
    hi = max(lo, float(max(low_cl, high_cl)))
    mid = 0.5 * (lo + hi)
    amp = 0.5 * (hi - lo)
    now_t = pd.Timestamp.now().floor("min")
    omega = 2.0 * np.pi / float(tide_period_h)

    if scenario_mode == "high_bound":
        rows = [
            {
                "horizon_h": h,
                "timestamp": now_t + timedelta(hours=h),
                "pred_cl_mg_l": round(hi, 1),
                "low_bound": round(mid, 1),
                "high_bound": round(hi, 1),
            }
            for h in range(0, int(horizon_hours) + 1)
        ]
        return {
            "mode": "官方區間保守情境（假設維持當日高值）",
            "trend_per_h": 0.0,
            "future_df": pd.DataFrame(rows),
            "band_note": f"假設濃度維持官方當日高值 {hi:.1f} mg/L，陰影區為中位至高值範圍（{mid:.1f}–{hi:.1f} mg/L）。",
        }

    phase_map = {
        "漲潮階段（海水上溯）": (0.0, "漲潮推升：由中位往高值波動"),
        "高潮轉折前後": (0.5 * np.pi, "高潮轉折：由高值附近緩步回落"),
        "退潮階段（淡水稀釋）": (np.pi, "退潮稀釋：由中位往低值回落"),
    }

    if tide_phase in phase_map and amp > 0:
        phi, phase_desc = phase_map[tide_phase]
        rows = []
        for h in range(0, int(horizon_hours) + 1):
            pred = mid + amp * math.sin(omega * h + phi)
            half_band = amp * (0.20 + 0.25 * min(1.0, h / 3.0))
            rows.append({
                "horizon_h": h,
                "timestamp": now_t + timedelta(hours=h),
                "pred_cl_mg_l": round(pred, 1),
                "low_bound": round(max(lo, pred - half_band), 1),
                "high_bound": round(min(hi, pred + half_band), 1),
            })
        fdf = pd.DataFrame(rows)
        trend_1h = round(float(fdf.loc[1, "pred_cl_mg_l"] - fdf.loc[0, "pred_cl_mg_l"]), 1) if len(fdf) > 1 else 0.0
        return {
            "mode": f"官方區間 × 半日潮汐情境推估（{phase_desc}）",
            "trend_per_h": trend_1h,
            "future_df": fdf,
            "band_note": f"依半日潮週期（{tide_period_h} 小時）在官方區間 {lo:.1f}–{hi:.1f} mg/L 內推演，屬情境估計，非實測回歸。",
        }

    rows = [
        {
            "horizon_h": h,
            "timestamp": now_t + timedelta(hours=h),
            "pred_cl_mg_l": round(mid, 1),
            "low_bound": round(lo, 1),
            "high_bound": round(hi, 1),
        }
        for h in range(0, int(horizon_hours) + 1)
    ]
    return {
        "mode": "官方區間中位情境（未知潮汐相位，保留全區間不確定性）",
        "trend_per_h": 0.0,
        "future_df": pd.DataFrame(rows),
        "band_note": f"未指定漲退潮，中心線取中位 {mid:.1f} mg/L、陰影涵蓋完整區間 {lo:.1f}–{hi:.1f} mg/L；切換上方「目前潮汐階段」可模擬波動曲線。",
    }


def _load_official_history() -> pd.DataFrame:
    if isinstance(st.session_state.get("official_history_df"), pd.DataFrame):
        return st.session_state["official_history_df"].copy()
    if OFFICIAL_HISTORY_PATH.exists():
        try:
            df = pd.read_csv(OFFICIAL_HISTORY_PATH)
            if set(HISTORY_COLS).issubset(df.columns):
                df = df[HISTORY_COLS].copy()
                st.session_state["official_history_df"] = df
                return df.copy()
        except Exception:
            pass
    empty = pd.DataFrame(columns=HISTORY_COLS)
    st.session_state["official_history_df"] = empty
    return empty.copy()


def _record_official_snapshot(low_cl: float, high_cl: float, fetched_at: str, excerpt: str) -> None:
    lo = round(float(min(low_cl, high_cl)), 1)
    hi = round(float(max(low_cl, high_cl)), 1)
    mid = round(0.5 * (lo + hi), 1)
    hist = _load_official_history()
    day_key = str(fetched_at)[:10]

    # 同一天且數值相同只更新時間戳，避免連按按鈕製造假趨勢
    if not hist.empty:
        last_idx = hist.index[-1]
        same_day = str(hist.loc[last_idx, "fetched_at"])[:10] == day_key
        same_val = (
            abs(float(hist.loc[last_idx, "low_mg_l"]) - lo) < 0.05
            and abs(float(hist.loc[last_idx, "high_mg_l"]) - hi) < 0.05
        )
        if same_day and same_val:
            hist.loc[last_idx, "fetched_at"] = fetched_at
            hist.loc[last_idx, "excerpt"] = excerpt
        else:
            hist = pd.concat(
                [hist, pd.DataFrame([{"fetched_at": fetched_at, "low_mg_l": lo, "high_mg_l": hi, "mid_mg_l": mid, "excerpt": excerpt}])],
                ignore_index=True,
            )
    else:
        hist = pd.DataFrame([{"fetched_at": fetched_at, "low_mg_l": lo, "high_mg_l": hi, "mid_mg_l": mid, "excerpt": excerpt}])

    st.session_state["official_history_df"] = hist
    try:
        hist.to_csv(OFFICIAL_HISTORY_PATH, index=False, encoding="utf-8-sig")
    except Exception:
        pass


def _cb_load_official_history_to_table(metric_col: str = "high_mg_l") -> None:
    hist = _load_official_history()
    if hist.empty:
        return
    metric_name = "每日高值" if metric_col == "high_mg_l" else "每日中位值"
    rows = [
        {
            "時間／測點": str(r["fetched_at"]),
            "實測數值": float(r[metric_col]),
            "水溫 (°C)": 20.0,
            "距河口距離 (km, 選填)": np.nan,
        }
        for _, r in hist.iterrows()
    ]
    _set_table_state(
        pd.DataFrame(rows, columns=TABLE_COLUMNS),
        f"累積官方公告歷史（{metric_name}，共 {len(rows)} 筆）",
        unit="mg/L (氯化物 Cl⁻)",
        is_range_snapshot=False,
        banner=f"已載入 {len(rows)} 筆累積官方公告歷史（{metric_name}），已切換為連續時序趨勢預測。",
        kind="success",
    )


# ---------------------------------------------------------------------------
# 官方公開數據與硬體雲端 CSV 安全抓取
# ---------------------------------------------------------------------------
@st.cache_data(ttl=300, show_spinner=False)
def fetch_macao_raw_water_salinity(allow_ssl_fallback: bool = False) -> dict:
    """抓取澳門海事及水務局原水鹹度公告，支援完整標頭、逾時重試與詳細錯誤診斷。"""
    url = "https://www.marine.gov.mo/subpage.aspx?a_id=1706254888"
    ts_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-TW,zh;q=0.9,zh-HK;q=0.8,en;q=0.7",
        "Connection": "close",
    }
    ssl_unverified_used = False
    last_exc = None

    for attempt in range(2):
        try:
            verify_ssl = True
            if attempt == 1 and allow_ssl_fallback and isinstance(last_exc, requests.exceptions.SSLError):
                verify_ssl = False
                ssl_unverified_used = True

            resp = requests.get(url, timeout=(10, 20), headers=headers, verify=verify_ssl)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            text = re.sub(r"<[^>]+>", " ", resp.text)
            text = re.sub(r"\s+", " ", text)
            m = re.search(r"原水鹹度為\s*(\d+(?:\.\d+)?)\s*[-–至~]\s*(\d+(?:\.\d+)?)\s*毫克/升", text)
            if not m:
                m = re.search(r"(\d+(?:\.\d+)?)\s*[-–至~]\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L)", text)
            if m:
                low, high = float(m.group(1)), float(m.group(2))
                if low > high:
                    low, high = high, low
                return {
                    "ok": True,
                    "low": low,
                    "high": high,
                    "excerpt": m.group(0),
                    "url": url,
                    "fetched_at": ts_str,
                    "ssl_unverified": ssl_unverified_used,
                }
            m_single = re.search(r"原水鹹度為\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L)", text)
            if m_single:
                val = float(m_single.group(1))
                return {
                    "ok": True,
                    "low": val,
                    "high": val,
                    "excerpt": m_single.group(0),
                    "url": url,
                    "fetched_at": ts_str,
                    "ssl_unverified": ssl_unverified_used,
                }
            return {
                "ok": False,
                "error": f"已連線官網（HTTP {resp.status_code}），但頁面文字格式變更，請點擊官方連結核對。",
                "detail": f"HTML 長度 {len(resp.text)} 字元，未比對到鹹度文字。",
                "url": url,
                "fetched_at": ts_str,
            }
        except requests.exceptions.SSLError as exc:
            last_exc = exc
            if not allow_ssl_fallback or attempt == 1:
                return {
                    "ok": False,
                    "error": "暫無法連線澳門海事局官網（SSLError：憑證驗證失敗）。",
                    "detail": str(exc)[:300],
                    "url": url,
                    "fetched_at": ts_str,
                }
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "未知"
            return {
                "ok": False,
                "error": f"官網回應錯誤（HTTP {status}），可能遭到防火牆或機器人防護攔截。",
                "detail": str(exc)[:300],
                "url": url,
                "fetched_at": ts_str,
            }
        except Exception as exc:
            last_exc = exc
            if attempt == 1:
                return {
                    "ok": False,
                    "error": f"暫無法連線澳門海事局官網（{type(exc).__name__}）。",
                    "detail": str(exc)[:300],
                    "url": url,
                    "fetched_at": ts_str,
                }


@st.cache_data(ttl=60, show_spinner=False)
def fetch_cloud_csv(url: str) -> dict:
    clean_url = url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "error": "請輸入有效的 http:// 或 https:// 公開 CSV 網址。"}
    try:
        resp = requests.get(clean_url, timeout=8, headers={"User-Agent": "BoZhiFu-WebApp/3.0"})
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
# 雙能源動態功耗計算與 30 天混合天氣模擬（保留原版）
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


# ---------------------------------------------------------------------------
# Session State 初始化與按鈕回呼（避免 widget 狀態衝突）
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "cl_threshold": DEFAULT_CL_LIMIT,
        "input_unit": "mg/L (氯化物 Cl⁻)",
        "active_tide_phase": "平潮／未知",
        "editor_version": 0,
        "table_source_label": "內建預設時序範例（可直接修改）",
        "table_focus_mode": "最新一筆（表格最後一列）",
        "range_snapshot_sig": None,
        "cloud_wl_map": None,
        "horizon_h": 3,
        "fallback_interval_min": 15,
        "enable_spike_guard": True,
        "import_banner": None,
        "import_banner_kind": "info",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "input_df" not in st.session_state:
        st.session_state["input_df"] = make_default_input_df()


def _set_table_state(
    df: pd.DataFrame,
    source_label: str,
    unit: str = "mg/L (氯化物 Cl⁻)",
    tide_phase: str = "平潮／未知",
    is_range_snapshot: bool = False,
    cloud_wl_map: dict[str, float] | None = None,
    banner: str | None = None,
    kind: str = "success",
) -> None:
    clean = df[TABLE_COLUMNS].copy().reset_index(drop=True)
    st.session_state["input_df"] = clean
    st.session_state["input_unit"] = unit
    st.session_state["table_source_label"] = source_label
    st.session_state["active_tide_phase"] = tide_phase
    st.session_state["range_snapshot_sig"] = _df_signature(clean) if is_range_snapshot else None
    st.session_state["cloud_wl_map"] = cloud_wl_map
    st.session_state["editor_version"] += 1
    if banner:
        st.session_state["import_banner"] = banner
        st.session_state["import_banner_kind"] = kind


def _cb_load_official_data(force_refresh: bool = True) -> None:
    if force_refresh:
        fetch_macao_raw_water_salinity.clear()
    macao = fetch_macao_raw_water_salinity()
    if macao["ok"]:
        low, high = float(macao["low"]), float(macao["high"])
        _record_official_snapshot(low, high, macao["fetched_at"], macao["excerpt"])
        if abs(high - low) < 0.05:
            rows = [{"時間／測點": f"澳門海事局公告 ({macao['fetched_at']})", "實測數值": high, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan}]
            is_range = False
        else:
            rows = [
                {"時間／測點": f"澳門海事局公告・低值 ({macao['fetched_at']})", "實測數值": low, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan},
                {"時間／測點": f"澳門海事局公告・高值 ({macao['fetched_at']})", "實測數值": high, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan},
            ]
            is_range = True
        _set_table_state(
            pd.DataFrame(rows, columns=TABLE_COLUMNS),
            f"澳門海事局即時公告：{macao['excerpt']}",
            is_range_snapshot=is_range,
            banner=f"已即時抓取澳門海事及水務局原水鹹度公告：{macao['excerpt']}（已填入表格）。",
            kind="success",
        )
    else:
        _set_table_state(
            make_offline_official_demo_df(),
            "離線參考範例（非即時官方數據）",
            is_range_snapshot=True,
            banner=f"{macao['error']} 已暫時載入「離線參考範例值 (80 / 210 mg/L)」供操作測試，非即時官方數據。",
            kind="warning",
        )


def _cb_reset_table() -> None:
    _set_table_state(
        make_single_row_df(),
        "手動輸入",
        is_range_snapshot=False,
        cloud_wl_map=None,
        banner="已重置表格為預設單列範例（若要預測未來幾小時，請按表格「＋」至少填入 2 筆讀數）。",
        kind="info",
    )


def _cb_apply_macao_from_tab2(macao: dict) -> None:
    low, high = float(macao["low"]), float(macao["high"])
    _record_official_snapshot(low, high, macao["fetched_at"], macao["excerpt"])
    if abs(high - low) < 0.05:
        rows = [{"時間／測點": f"澳門海事局公告 ({macao['fetched_at']})", "實測數值": high, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan}]
        is_range = False
    else:
        rows = [
            {"時間／測點": f"澳門海事局公告・低值 ({macao['fetched_at']})", "實測數值": low, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan},
            {"時間／測點": f"澳門海事局公告・高值 ({macao['fetched_at']})", "實測數值": high, "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan},
        ]
        is_range = True
    _set_table_state(
        pd.DataFrame(rows, columns=TABLE_COLUMNS),
        f"澳門海事局即時公告：{macao['excerpt']}",
        is_range_snapshot=is_range,
        banner=f"已由 Tab 2 帶入澳門海事局公告（{macao['excerpt']}）至 Tab 1 表格。",
        kind="success",
    )


def _cb_apply_cloud_to_tab1() -> None:
    parsed = st.session_state.get("cloud_parsed_df")
    if parsed is None or parsed.empty:
        return
    # 若存在同分鐘多筆紀錄則保留秒數
    has_dup_min = parsed["timestamp"].dt.strftime("%Y-%m-%d %H:%M").duplicated().any()
    ts_fmt = "%Y-%m-%d %H:%M:%S" if has_dup_min else "%Y-%m-%d %H:%M"

    rows = []
    wl_map = {}
    for _, r in parsed.iterrows():
        ts = pd.Timestamp(r["timestamp"])
        ts_str = ts.strftime(ts_fmt)
        temp_val = float(r["temperature"]) if "temperature" in parsed.columns and _is_valid_num(r.get("temperature")) else 25.0
        cl_val = float(r["cl_mg_l"]) if _is_valid_num(r.get("cl_mg_l")) else np.nan
        rows.append({
            "時間／測點": ts_str,
            "實測數值": cl_val,
            "水溫 (°C)": temp_val,
            "距河口距離 (km, 選填)": np.nan,
        })
        if "water_level" in parsed.columns and _is_valid_num(r.get("water_level")):
            wl_map[ts.strftime("%Y-%m-%d %H:%M:%S")] = float(r["water_level"])
            wl_map[ts.strftime("%Y-%m-%d %H:%M")] = float(r["water_level"])

    auto_tide = "平潮／未知"
    if "water_level" in parsed.columns and parsed["water_level"].dropna().shape[0] >= 4:
        wl_clean = parsed["water_level"].dropna()
        wl_diff = float(wl_clean.iloc[-1] - wl_clean.iloc[-4])
        auto_tide = "漲潮階段（海水上溯）" if wl_diff > 0.04 else ("退潮階段（淡水稀釋）" if wl_diff < -0.04 else "高潮轉折前後")

    _set_table_state(
        pd.DataFrame(rows, columns=TABLE_COLUMNS),
        f"雲端硬體 CSV（Tab 2，共 {len(rows)} 筆）",
        unit="mg/L (氯化物 Cl⁻)",
        tide_phase=auto_tide,
        is_range_snapshot=False,
        cloud_wl_map=wl_map if wl_map else None,
        banner=f"已將 Tab 2 讀取的雲端硬體數據（{len(rows)} 筆）寫入 Tab 1 表格；若有效筆數 ≥60 筆將自動啟用 Random Forest 預測。",
        kind="success",
    )


def _cb_reset_threshold() -> None:
    st.session_state["cl_threshold"] = DEFAULT_CL_LIMIT


_init_state()

# ---------------------------------------------------------------------------
# 側邊欄（精簡＋白話說明「鹹潮警戒標準設定」）
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ 鹹潮警戒標準設定")
    st.caption("決定氯化物高到多少就亮黃／橙／紅燈的統一標準線；調整後全站 3 個分頁同步重算。")
    cl_threshold = st.number_input(
        "飲用水原水氯化物限值 (mg/L)",
        min_value=20.0,
        max_value=2000.0,
        step=10.0,
        key="cl_threshold",
        help="澳門與國家《生活飲用水衛生標準》及 WHO 建議氯化物限值為 250 mg/L。",
    )
    eq_psu = cl_to_psu(cl_threshold)
    eq_ec25 = psu_to_ec25(eq_psu)
    eq_nacl_gl = cl_threshold / (1000.0 * NACL_CL_RATIO)
    st.caption(
        f"等效換算：**{eq_psu:.3f} PSU** ｜ EC25 ≈ **{eq_ec25:.3f} mS/cm** ｜ 食鹽約 **{eq_nacl_gl:.2f} g/L**"
    )

    st.markdown(
        f"""
        <div style="font-size:0.80rem;background:#F8FAFC;border:1px solid #E2E8F0;border-radius:8px;padding:8px 10px;margin:4px 0 8px 0;line-height:1.55;">
          🟢 <b>正常（安全）</b>：&lt; {cl_threshold*0.6:.0f} mg/L（風險 0–39）<br>
          🟡 <b>注意（逼近）</b>：{cl_threshold*0.6:.0f}–{cl_threshold-0.1:.1f} mg/L（風險 40–64）<br>
          🟠 <b>警戒（超標）</b>：{cl_threshold:.0f}–{cl_threshold*2-0.1:.1f} mg/L（風險 65–84）<br>
          🔴 <b>危險（嚴重）</b>：≥ {cl_threshold*2:.0f} mg/L（風險 85–100）
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button("↺ 恢復預設標準 (250 mg/L)", on_click=_cb_reset_threshold, **_stretch_kwargs(st.button))

    st.divider()
    with st.expander("🔗 官方公開數據來源（參考連結）", expanded=False):
        st.markdown(
            """
- [澳門海事局｜供澳原水鹹度](https://www.marine.gov.mo/subpage.aspx?a_id=1706254888)
- [澳門海事局｜實況潮汐圖](https://m.marine.gov.mo/seawayScheduled/Tide/PredictedActual.aspx)
- [澳門自來水｜每日水質報告](https://www.macaowater.com/about-macao-water/daily-water-quality-report)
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
      <div style="color:#475569;font-size:0.90rem;margin-top:3px;">
        全站統一門檻與評分公式（健康指數 = 100 − 風險指數），以表格輸入整合即時診斷、未來 1–6 小時趨勢預測與 LoRaWAN 雲端串接
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🎯 1. 鹹潮即時診斷與未來預測（核心）",
    "📡 2. 官方數據與硬體雲端串接",
    "⚡ 3. 波智浮雙能源與省電評估",
])

# ===========================================================================
# TAB 1: 單一輸入方式（可編輯表格＋一鍵官方測試）＋ 未來 1–6 小時預測
# ===========================================================================
with tab1:
    top_status_container = st.container()

    if st.session_state.get("import_banner"):
        b_msg = st.session_state.pop("import_banner")
        b_kind = st.session_state.pop("import_banner_kind", "info")
        if b_kind == "success":
            st.success(f"✅ {b_msg}")
        elif b_kind == "warning":
            st.warning(f"⚠️ {b_msg}")
        else:
            st.info(f"ℹ️ {b_msg}")

    col_tbl, col_btn = st.columns([3.5, 1.35], gap="medium")

    with col_tbl:
        u_col1, u_col2 = st.columns([1.15, 1.15])
        with u_col1:
            unit = st.selectbox("表格「實測數值」單位", UNIT_OPTIONS, key="input_unit")
        with u_col2:
            tide_in = st.selectbox("目前潮汐階段（選填，全表共用）", TIDE_OPTIONS, key="active_tide_phase")

        st.caption(
            "雙擊儲存格直接修改，按表格底部「＋」可新增多筆；若於「時間／測點」填入時刻（例如 `10:00`、`11:00` 或 `2027-01-02 10:00`），系統會自動依真實時間軸進行未來 1–6 小時預測。"
        )
        step_val = 1.0 if ("mg/L" in unit or "µS/cm" in unit) else 0.1
        fmt_val = "%.1f" if ("mg/L" in unit or "µS/cm" in unit) else "%.3f"
        edited_df = st.data_editor(
            st.session_state["input_df"],
            num_rows="dynamic",
            key=f"tbl_editor_{st.session_state['editor_version']}",
            column_config={
                "時間／測點": st.column_config.TextColumn("時間／測點", width="medium"),
                "實測數值": st.column_config.NumberColumn(
                    f"實測數值（{unit.split(' ')[0]}）", min_value=0.0, step=step_val, format=fmt_val
                ),
                "水溫 (°C)": st.column_config.NumberColumn(
                    "水溫 (°C)", min_value=0.0, max_value=45.0, step=0.5, format="%.1f", default=22.0
                ),
                "距河口距離 (km, 選填)": st.column_config.NumberColumn(
                    "距河口距離 (km, 選填)", min_value=0.0, max_value=200.0, step=0.5, format="%.1f"
                ),
            },
            **_stretch_kwargs(st.data_editor),
        )

    with col_btn:
        st.markdown("**快速操作**")
        st.button(
            "📥 用官方資料測試",
            type="primary",
            on_click=_cb_load_official_data,
            kwargs={"force_refresh": True},
            **_stretch_kwargs(st.button),
        )
        st.caption("自動連線澳門海事及水務局原水鹹度公告並填入表格（若無網路則載入離線參考範例並明確標示）。")
        st.button(
            "↺ 重置表格",
            on_click=_cb_reset_table,
            **_stretch_kwargs(st.button),
        )
        st.divider()
        horizon_h = st.slider("未來預測時長 (小時)", min_value=1, max_value=6, value=3, key="horizon_h")
        focus_mode = st.radio(
            "頂部指數顯示對象",
            ["最新一筆（表格最後一列）", "全表最高風險那一筆"],
            key="table_focus_mode",
        )

    # 讀取與換算表格每一列（同時記錄含標籤但數值缺漏的列，供品質提醒）
    evaluated_rows = []
    series_rows = []
    explicit_na_cnt = 0
    for idx, row in edited_df.iterrows():
        raw_lbl_obj = row.get("時間／測點")
        has_raw_lbl = not (raw_lbl_obj is None or (isinstance(raw_lbl_obj, float) and math.isnan(raw_lbl_obj)) or str(raw_lbl_obj).strip() == "")
        raw_lbl = str(raw_lbl_obj).strip() if has_raw_lbl else ""
        raw_val = row.get("實測數值")
        temp_c = float(row.get("水溫 (°C)")) if _is_valid_num(row.get("水溫 (°C)")) else 25.0
        dist_km = float(row.get("距河口距離 (km, 選填)")) if _is_valid_num(row.get("距河口距離 (km, 選填)")) else None
        label = raw_lbl if has_raw_lbl else f"樣本 {idx + 1}"

        if not _is_valid_num(raw_val):
            # 只有當該列確實有填寫時間／測點標籤時才視為缺漏讀數（避免按「＋」尚未打字就誤報）
            if has_raw_lbl:
                explicit_na_cnt += 1
                series_rows.append({"raw_label": raw_lbl, "label": label, "cl_mg_l": np.nan})
            continue

        # ===== [補完區塊：依第 1–1200 行既有函式與狀態介面補寫，銜接原檔第 1200 行之後] =====
        conv = convert_any_input(float(raw_val), unit, temp_c)
        series_rows.append({"raw_label": raw_lbl, "label": label, "cl_mg_l": conv["cl_mg_l"]})
        evaluated_rows.append({
            "時間／測點": label,
            "raw_label": raw_lbl,
            "輸入數值": float(raw_val),
            "水溫 (°C)": round(temp_c, 1),
            "距河口距離 (km)": dist_km,
            "實測氯化物 Cl⁻ (mg/L)": conv["cl_mg_l"],
            "實用鹽度 (PSU)": conv["psu"],
            "EC25 (mS/cm)": conv["ec25_ms_cm"],
            "below_pss78_limit": conv["below_pss78_limit"],
        })

    with st.expander("🛠️ 進階時序與突變檢查設定", expanded=False):
        adv_c1, adv_c2 = st.columns(2)
        with adv_c1:
            fallback_interval_min = int(
                st.number_input(
                    "未填標準時間時的預設採樣間隔 (分鐘)",
                    min_value=1,
                    max_value=180,
                    step=5,
                    key="fallback_interval_min",
                )
            )
        with adv_c2:
            enable_spike_guard = st.checkbox(
                "啟用單步異常跳變保護（待複核防誤判）",
                key="enable_spike_guard",
            )

    if not evaluated_rows:
        with top_status_container:
            st.info("目前表格尚無有效數值，請於表格至少填入 1 筆實測讀數，或點擊右側「用官方資料測試」。")
    else:
        range_sig = st.session_state.get("range_snapshot_sig")
        is_range_snapshot = bool(range_sig) and (_df_signature(edited_df) == range_sig)
        if range_sig and not is_range_snapshot:
            st.session_state["range_snapshot_sig"] = None

        df_ts, used_parsed_time, time_note = build_timeseries_from_table_rows(
            series_rows=series_rows,
            fallback_interval_min=fallback_interval_min,
            cloud_wl_map=st.session_state.get("cloud_wl_map"),
        )

        # 單步劇烈跳變檢查（排除範圍快照）
        is_last_spike = False
        if enable_spike_guard and (not is_range_snapshot) and len(evaluated_rows) >= 2:
            prev_cl = float(evaluated_rows[-2]["實測氯化物 Cl⁻ (mg/L)"])
            last_cl = float(evaluated_rows[-1]["實測氯化物 Cl⁻ (mg/L)"])
            jump = abs(last_cl - prev_cl)
            if jump >= max(cl_threshold * 1.5, 300.0) and (jump / max(prev_cl, 20.0)) >= 3.0:
                is_last_spike = True

        # 預測計算（僅在非範圍快照且未觸發突變保護時執行外推）
        fc = None
        trend_for_last = 0.0
        if (not is_range_snapshot) and (not is_last_spike):
            fc = forecast_salinity_series(df_ts, horizon_hours=horizon_h)
            trend_for_last = float(fc["trend_per_h"])

        # 逐列評分
        scored_rows = []
        for i, er in enumerate(evaluated_rows):
            is_latest = (i == len(evaluated_rows) - 1)
            diag_i = classify_saltwater_intrusion(
                cl_mg_l=er["實測氯化物 Cl⁻ (mg/L)"],
                cl_limit=cl_threshold,
                trend_cl_per_h=trend_for_last if is_latest else 0.0,
                tide_phase=tide_in,
                is_spike=(is_last_spike and is_latest),
            )
            scored_rows.append({**er, "diag": diag_i})

        if focus_mode == "全表最高風險那一筆":
            focus_item = max(
                scored_rows,
                key=lambda x: (
                    x["diag"]["score"] if x["diag"]["score"] is not None else -1,
                    x["實測氯化物 Cl⁻ (mg/L)"],
                ),
            )
        else:
            focus_item = scored_rows[-1]

        extra_warn = None
        if explicit_na_cnt > 0:
            extra_warn = f"表格中有 {explicit_na_cnt} 列含標籤但缺漏數值，已於評分時略過。"
        elif is_range_snapshot:
            extra_warn = "目前為官方當日低值–高值區間快照，下方已啟用「官方區間情境推估」；累積多筆不同日期公告或帶入連續 CSV 後可自動切換為實測趨勢預測。"

        temp_note = "微鹹水區平滑估算" if focus_item["below_pss78_limit"] else "PSS-78"
        render_top_status_block(
            container=top_status_container,
            diag=focus_item["diag"],
            cl_mg_l=focus_item["實測氯化物 Cl⁻ (mg/L)"],
            psu=focus_item["實用鹽度 (PSU)"],
            ec25_ms_cm=focus_item["EC25 (mS/cm)"],
            sample_label=focus_item["時間／測點"],
            source_label=st.session_state.get("table_source_label", "手動輸入"),
            cl_threshold=cl_threshold,
            temp_note=temp_note,
            extra_warning=extra_warn,
        )

        # 換算與分級結果表
        st.markdown("#### 📋 換算與風險分級明細")
        disp_records = []
        for item in scored_rows:
            d = item["diag"]
            disp_records.append({
                "時間／測點": item["時間／測點"],
                "輸入數值": item["輸入數值"],
                "水溫 (°C)": item["水溫 (°C)"],
                "氯化物 Cl⁻ (mg/L)": item["實測氯化物 Cl⁻ (mg/L)"],
                "實用鹽度 (PSU)": item["實用鹽度 (PSU)"],
                "EC25 (mS/cm)": item["EC25 (mS/cm)"],
                "風險等級": f"{d['icon']} {d['short']}",
                "風險指數": "待複核" if d["score"] is None else d["score"],
                "健康指數": "待複核" if d["health_score"] is None else d["health_score"],
                "距河口距離 (km)": item["距河口距離 (km)"],
            })
        st.dataframe(pd.DataFrame(disp_records), hide_index=True, **_stretch_kwargs(st.dataframe))

        # 未來 1–6 小時預測區
        st.divider()
        st.markdown(f"#### 🔮 未來 1–{horizon_h} 小時鹹潮趨勢預測")
        if is_range_snapshot:
            cl_vals = [float(r["實測氯化物 Cl⁻ (mg/L)"]) for r in evaluated_rows]
            low_cl, high_cl = min(cl_vals), max(cl_vals)

            range_mode_label = st.radio(
                "官方區間推估方式",
                ["潮汐波動情境（依上方潮汐階段）", "保守上界（維持當日高值）"],
                horizontal=True,
                key="official_range_mode",
            )
            sc_mode = "tide_band" if range_mode_label.startswith("潮汐") else "high_bound"
            rfc = forecast_from_official_range(
                low_cl=low_cl,
                high_cl=high_cl,
                horizon_hours=horizon_h,
                tide_phase=tide_in,
                scenario_mode=sc_mode,
            )

            st.caption(f"推估模式：**{rfc['mode']}** ｜ {rfc['band_note']} ｜ 未來 1 小時推估變化率：**{rfc['trend_per_h']:+.1f} mg/L·h**")

            rdf = rfc["future_df"]
            fig_rg = go.Figure()
            fig_rg.add_trace(
                go.Scatter(
                    x=rdf["timestamp"],
                    y=rdf["high_bound"],
                    mode="lines",
                    line=dict(width=0),
                    name="可能上界",
                    showlegend=False,
                    hovertemplate="%{y:.1f} mg/L<extra>可能上界</extra>",
                )
            )
            fig_rg.add_trace(
                go.Scatter(
                    x=rdf["timestamp"],
                    y=rdf["low_bound"],
                    mode="lines",
                    line=dict(width=0),
                    fill="tonexty",
                    fillcolor="rgba(217, 95, 2, 0.16)",
                    name="官方區間可能範圍",
                    hovertemplate="%{y:.1f} mg/L<extra>可能下界</extra>",
                )
            )
            fig_rg.add_trace(
                go.Scatter(
                    x=rdf["timestamp"],
                    y=rdf["pred_cl_mg_l"],
                    mode="lines+markers",
                    name="情境中心推估",
                    line=dict(color="#D95F02", width=2.5, dash="dash"),
                    marker=dict(size=7, symbol="diamond"),
                )
            )
            fig_rg.add_hline(y=cl_threshold * 0.6, line_dash="dot", line_color="#CA8A04", annotation_text=f"注意線 {cl_threshold*0.6:.0f}")
            fig_rg.add_hline(y=cl_threshold, line_dash="dash", line_color="#EA580C", annotation_text=f"超標線 {cl_threshold:.0f}")
            fig_rg.add_hline(y=cl_threshold * 2.0, line_dash="dot", line_color="#DC2626", annotation_text=f"危險線 {cl_threshold*2:.0f}")
            fig_rg.update_layout(
                height=380,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="時間",
                yaxis_title="氯化物 Cl⁻ (mg/L)",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_rg, **_stretch_kwargs(st.plotly_chart))

            # 輸出未來 +1 ~ +horizon_h 小時明細
            r_disp = rdf[rdf["horizon_h"] >= 1].copy()
            r_disp["預測步長"] = r_disp["horizon_h"].apply(lambda h: f"+{h} 小時")
            r_disp["推估時間"] = r_disp["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
            r_disp["可能範圍 (mg/L)"] = [f"{lo_v:.1f}–{hi_v:.1f}" for lo_v, hi_v in zip(r_disp["low_bound"], r_disp["high_bound"])]
            r_disp["上界風險"] = [
                f"{classify_saltwater_intrusion(v, cl_threshold, 0.0, tide_in)['icon']} "
                f"{classify_saltwater_intrusion(v, cl_threshold, 0.0, tide_in)['short']}"
                for v in r_disp["high_bound"]
            ]
            r_out = r_disp[["預測步長", "推估時間", "pred_cl_mg_l", "可能範圍 (mg/L)", "上界風險"]].rename(
                columns={"pred_cl_mg_l": "情境中心值 Cl⁻ (mg/L)"}
            )
            st.dataframe(r_out, hide_index=True, **_stretch_kwargs(st.dataframe))
            st.download_button(
                "⬇️ 下載官方區間情境推估 CSV",
                data=r_out.to_csv(index=False).encode("utf-8-sig"),
                file_name="bozhifu_official_range_forecast.csv",
                mime="text/csv",
                key="dl_official_range_fc",
            )

            # 累積多筆不同日期／數值的官方公告後，提供一鍵載入做真實趨勢預測
            off_hist = _load_official_history()
            if len(off_hist) >= 2:
                st.caption(f"📚 已自動累積 **{len(off_hist)} 筆**官方歷史公告，可一鍵載入進行跨日真實趨勢預測：")
                hc1, hc2 = st.columns(2)
                with hc1:
                    st.button(
                        "📈 載入官方歷史「每日高值」預測",
                        on_click=_cb_load_official_history_to_table,
                        args=("high_mg_l",),
                        key="btn_load_hist_high",
                        **_stretch_kwargs(st.button),
                    )
                with hc2:
                    st.button(
                        "📉 載入官方歷史「每日中位值」預測",
                        on_click=_cb_load_official_history_to_table,
                        args=("mid_mg_l",),
                        key="btn_load_hist_mid",
                        **_stretch_kwargs(st.button),
                    )
            else:
                st.caption("💡 小提示：切換表格上方「目前潮汐階段」為漲潮／高潮／退潮，圖表會立即切換為對應的半日潮波動推估；持續在不同日期抓取官方公告滿 2 筆後，這裡也會出現一鍵載入歷史趨勢的按鈕。")
        elif is_last_spike:
            st.warning("最新一筆觸發單步跳變保護（待複核），已暫停預測。若確認數值真實，可於上方「進階時序與突變檢查設定」關閉保護。")
        elif fc is None or fc["future_df"].empty:
            st.info("表格至少需要 2 筆有效讀數才可建立趨勢預測。請按表格下方「＋」新增讀數，或至 Tab 2 帶入雲端／CSV 序列。")
        else:
            st.caption(f"預測引擎：**{fc['mode']}** ｜ {time_note} ｜ 近 1 小時估計變化率：**{fc['trend_per_h']:+.1f} mg/L·h**")
            if fc["metrics"] is not None:
                m1, m2, m3 = st.columns(3)
                render_kpi(m1, "AI 回測 MAE", f"±{fc['metrics']['model_mae']:.2f} mg/L", "驗證集（後 20%）")
                render_kpi(m2, "維持現值基準 MAE", f"±{fc['metrics']['baseline_mae']:.2f} mg/L", "Naive Baseline")
                render_kpi(m3, "相較基準改善", f"{fc['metrics']['improvement_pct']:+.1f}%", "正值代表優於基準")

            hist_plot = df_ts.dropna(subset=["cl_mg_l"]).copy()
            fut_df = fc["future_df"].copy()

            fig_fc = go.Figure()
            fig_fc.add_trace(
                go.Scatter(
                    x=hist_plot["timestamp"],
                    y=hist_plot["cl_mg_l"],
                    mode="lines+markers",
                    name="觀測／表格歷史",
                    line=dict(color="#1F4E79", width=2.5),
                    marker=dict(size=6),
                )
            )
            conn_x = [hist_plot["timestamp"].iloc[-1]] + list(fut_df["timestamp"])
            conn_y = [float(hist_plot["cl_mg_l"].iloc[-1])] + list(fut_df["pred_cl_mg_l"])
            fig_fc.add_trace(
                go.Scatter(
                    x=conn_x,
                    y=conn_y,
                    mode="lines+markers",
                    name="未來預測",
                    line=dict(color="#D95F02", width=2.5, dash="dash"),
                    marker=dict(size=7, symbol="diamond"),
                )
            )
            fig_fc.add_hline(y=cl_threshold * 0.6, line_dash="dot", line_color="#CA8A04", annotation_text=f"注意線 {cl_threshold*0.6:.0f}")
            fig_fc.add_hline(y=cl_threshold, line_dash="dash", line_color="#EA580C", annotation_text=f"超標線 {cl_threshold:.0f}")
            fig_fc.add_hline(y=cl_threshold * 2.0, line_dash="dot", line_color="#DC2626", annotation_text=f"危險線 {cl_threshold*2:.0f}")
            fig_fc.update_layout(
                height=380,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="時間",
                yaxis_title="氯化物 Cl⁻ (mg/L)",
                hovermode="x unified",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_fc, **_stretch_kwargs(st.plotly_chart))

            fut_disp = fut_df.copy()
            fut_disp["預測時間"] = fut_disp["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
            fut_disp["預測步長"] = fut_disp["horizon_h"].apply(lambda h: f"+{h} 小時")
            fut_disp["狀態"] = [
                f"{classify_saltwater_intrusion(v, cl_threshold, 0.0, tide_in)['icon']} "
                f"{classify_saltwater_intrusion(v, cl_threshold, 0.0, tide_in)['short']}"
                for v in fut_disp["pred_cl_mg_l"]
            ]
            fut_out = fut_disp[["預測步長", "預測時間", "pred_cl_mg_l", "狀態"]].rename(
                columns={"pred_cl_mg_l": "預測氯化物 Cl⁻ (mg/L)"}
            )
            st.dataframe(fut_out, hide_index=True, **_stretch_kwargs(st.dataframe))
            st.download_button(
                "⬇️ 下載預測明細 CSV",
                data=fut_out.to_csv(index=False).encode("utf-8-sig"),
                file_name="bozhifu_forecast.csv",
                mime="text/csv",
            )

        # 上中下游鹹界空間剖析（填 ≥2 筆距河口距離即自動顯示）
        df_eval_spatial = pd.DataFrame(evaluated_rows)
        if df_eval_spatial["距河口距離 (km)"].notna().sum() >= 2:
            st.divider()
            st.markdown("#### 🗺️ 上中下游鹹界位置內插")
            front_km, front_msg = estimate_salinity_front_km(df_eval_spatial, cl_threshold)
            st.info(f"推估結果：**{front_msg}**")
            sp_plot = df_eval_spatial.dropna(subset=["距河口距離 (km)"]).sort_values("距河口距離 (km)")
            fig_sp = go.Figure()
            fig_sp.add_trace(
                go.Scatter(
                    x=sp_plot["距河口距離 (km)"],
                    y=sp_plot["實測氯化物 Cl⁻ (mg/L)"],
                    mode="lines+markers+text",
                    text=sp_plot["時間／測點"],
                    textposition="top center",
                    name="測站氯化物",
                    line=dict(color="#0284C7", width=2.5),
                    marker=dict(size=8),
                )
            )
            fig_sp.add_hline(y=cl_threshold, line_dash="dash", line_color="#EA580C", annotation_text=f"門檻 {cl_threshold:.0f} mg/L")
            if front_km is not None:
                fig_sp.add_vline(x=front_km, line_dash="dot", line_color="#DC2626", annotation_text=f"鹹界 {front_km:.1f} km")
            fig_sp.update_layout(
                height=340,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="距河口距離 (km)",
                yaxis_title="氯化物 Cl⁻ (mg/L)",
            )
            st.plotly_chart(fig_sp, **_stretch_kwargs(st.plotly_chart))

# ===========================================================================
# TAB 2: 官方數據與硬體雲端串接
# ===========================================================================
with tab2:
    st.markdown("### 📡 官方公開數據與 LoRaWAN 雲端／本地 CSV 串接")
    st.caption("成功讀取後可一鍵寫入 Tab 1 表格；若有效時序達 60 筆以上，Tab 1 將自動啟用 Random Forest 機器學習預測。")

    st.markdown("#### 1. 澳門海事局｜供澳原水鹹度公告")
    if st.button("🔄 立即抓取澳門海事局最新鹹度", key="btn_fetch_macao_tab2", **_stretch_kwargs(st.button)):
        fetch_macao_raw_water_salinity.clear()
        m_res = fetch_macao_raw_water_salinity()
        st.session_state["tab2_macao_result"] = m_res
        if m_res["ok"]:
            _record_official_snapshot(m_res["low"], m_res["high"], m_res["fetched_at"], m_res["excerpt"])
    macao_res = st.session_state.get("tab2_macao_result")
    if macao_res:
        if macao_res["ok"]:
            st.success(f"已取得：{macao_res['excerpt']}（抓取時間：{macao_res['fetched_at']}）")
            st.button(
                "➡️ 帶入此公告至 Tab 1 表格",
                type="primary",
                on_click=_cb_apply_macao_from_tab2,
                args=(macao_res,),
                key="btn_apply_macao_tab2",
                **_stretch_kwargs(st.button),
            )
        else:
            st.warning(macao_res["error"])

    st.divider()
    st.markdown("#### 2. 雲端硬體 CSV URL（ThingSpeak / LoRaWAN / 公開連結）或本地檔案上傳")
    src_mode = st.radio(
        "選擇匯入方式",
        ["公開 CSV URL（Cloud / ThingSpeak）", "上傳本地 CSV 檔案"],
        horizontal=True,
        key="tab2_csv_mode",
    )

    raw_loaded_df = None
    if src_mode.startswith("公開"):
        cloud_url = st.text_input(
            "公開 CSV 網址（http:// 或 https://，檔案上限 5 MB）",
            placeholder="[https://api.thingspeak.com/channels/XXXX/feeds.csv?results=144](https://api.thingspeak.com/channels/XXXX/feeds.csv?results=144)",
            key="tab2_cloud_url",
        )
        if st.button("📥 連線讀取雲端 CSV", key="btn_fetch_cloud_csv"):
            res = fetch_cloud_csv(cloud_url)
            if res["ok"]:
                st.session_state["tab2_raw_df"] = res["df"]
                st.success(f"成功讀取雲端 CSV：{len(res['df'])} 列 × {len(res['df'].columns)} 欄")
            else:
                st.error(res["error"])
        raw_loaded_df = st.session_state.get("tab2_raw_df")
    else:
        up = st.file_uploader("選擇本地 CSV 檔案", type=["csv"], key="tab2_file_uploader")
        if up is not None:
            try:
                raw_bytes = up.getvalue()
                parsed_raw = None
                for enc in ("utf-8-sig", "utf-8", "cp950", "big5"):
                    try:
                        parsed_raw = pd.read_csv(io.BytesIO(raw_bytes), encoding=enc)
                        break
                    except UnicodeDecodeError:
                        continue
                if parsed_raw is None:
                    st.error("無法辨識 CSV 編碼（支援 UTF-8 / CP950 / Big5）。")
                else:
                    st.session_state["tab2_raw_df"] = parsed_raw
                    raw_loaded_df = parsed_raw
            except Exception as exc:
                st.error(f"讀取上傳檔案失敗：{exc}")
        else:
            raw_loaded_df = st.session_state.get("tab2_raw_df")

    if isinstance(raw_loaded_df, pd.DataFrame) and not raw_loaded_df.empty:
        cols_opt = ["（自動偵測）"] + list(raw_loaded_df.columns)
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        with m_c1:
            sel_t = st.selectbox("時間欄", cols_opt, key="map_t_col")
        with m_c2:
            sel_v = st.selectbox("數值欄", cols_opt, key="map_v_col")
        with m_c3:
            sel_k = st.selectbox("數值單位", ["（自動偵測）"] + UNIT_OPTIONS, key="map_v_kind")
        with m_c4:
            sel_temp = st.selectbox("水溫欄（選填）", cols_opt, key="map_temp_col")

        parsed_df, parse_msg = parse_salinity_dataframe(
            raw_loaded_df,
            time_col=None if sel_t == "（自動偵測）" else sel_t,
            value_col=None if sel_v == "（自動偵測）" else sel_v,
            value_kind=None if sel_k == "（自動偵測）" else sel_k,
            temp_col=None if sel_temp == "（自動偵測）" else sel_temp,
        )
        if parsed_df is None:
            st.error(f"欄位解析失敗：{parse_msg}")
        else:
            st.session_state["cloud_parsed_df"] = parsed_df
            st.success(f"{parse_msg}（有效氯化物：{int(parsed_df['cl_mg_l'].notna().sum())} / {len(parsed_df)} 筆）")
            st.dataframe(parsed_df.tail(15), hide_index=True, **_stretch_kwargs(st.dataframe))
            st.button(
                "🚀 一鍵寫入 Tab 1 表格並自動升級預測",
                type="primary",
                on_click=_cb_apply_cloud_to_tab1,
                key="btn_apply_cloud_tab2",
                **_stretch_kwargs(st.button),
            )

# ===========================================================================
# TAB 3: 波智浮雙能源與省電評估
# ===========================================================================
with tab3:
    st.markdown("### ⚡ 波智浮雙能源功耗與 30 天混合天氣模擬")

    p_c1, p_c2, p_c3, p_c4 = st.columns([1.8, 1.0, 1.0, 1.0])
    with p_c1:
        radio_mod = st.selectbox(
            "無線傳輸模組",
            list(RADIO_PROFILES.keys()),
            index=1,
            key="power_radio_mod",
        )
        st.caption(RADIO_PROFILES[radio_mod]["idle_note"])
    with p_c2:
        sample_min = st.selectbox(
            "採樣間隔 (分鐘)",
            [5, 10, 15, 30, 60],
            index=2,
            key="power_sample_min",
        )
    with p_c3:
        voltage_v = st.number_input(
            "供電電壓 (V)",
            min_value=2.5,
            max_value=5.5,
            value=3.3,
            step=0.1,
            key="power_voltage_v",
        )
    with p_c4:
        use_gating = st.checkbox(
            "啟用 TPL5110 硬體斷電門控",
            value=True,
            key="power_gating",
        )

    pwr_df = compute_power_table(radio_mod, int(sample_min), bool(use_gating), float(voltage_v))
    e_a = float(pwr_df.loc[0, "日總耗電 (mWh)"])
    e_c = float(pwr_df.loc[2, "日總耗電 (mWh)"])
    save_pct = ((e_a - e_c) / e_a * 100.0) if e_a > 0 else 0.0

    pk1, pk2, pk3 = st.columns(3)
    render_kpi(pk1, "A 組全部即時上傳", f"{e_a:.2f} mWh/日", f"{pwr_df.loc[0, '每日發送次數']} 次／日")
    render_kpi(pk2, "C 組端側精篩觸發", f"{e_c:.2f} mWh/日", f"{pwr_df.loc[2, '每日發送次數']} 次／日")
    render_kpi(pk3, "節省電力比例", f"{save_pct:.1f}%", "C 組對比 A 組")

    st.dataframe(pwr_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    fig_pwr = go.Figure()
    for col_name, color in [
        ("休眠待機 (mWh)", "#64748B"),
        ("感測採樣 (mWh)", "#0284C7"),
        ("無線通信 (mWh)", "#D95F02"),
    ]:
        fig_pwr.add_trace(
            go.Bar(
                name=col_name,
                x=pwr_df["上傳策略"],
                y=pwr_df[col_name],
                marker_color=color,
            )
        )
    fig_pwr.update_layout(
        barmode="stack",
        height=340,
        margin=dict(l=20, r=20, t=30, b=20),
        yaxis_title="耗電量 (mWh / 日，未含 15% 餘裕)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pwr, **_stretch_kwargs(st.plotly_chart))

    st.divider()
    st.markdown("#### 🔋 30 天澳門河口混合天氣 SoC% 模擬基準")
    st.caption("涵蓋常規風浪期（D1–8）、無浪平靜期（D9–12）、陰雨大浪期（D13–16）與枯水大小潮期（D17–30）。")

    sim_df = run_30day_benchmark_simulation()
    fig_sim = go.Figure()
    fig_sim.add_trace(go.Scatter(x=sim_df["day"], y=sim_df["v10_soc_pct"], mode="lines", name="V1.0 基準方案", line=dict(color="#94A3B8", dash="dash")))
    fig_sim.add_trace(go.Scatter(x=sim_df["day"], y=sim_df["v11_soc_pct"], mode="lines", name="V1.1 優化波能方案", line=dict(color="#0284C7", width=2)))
    fig_sim.add_trace(go.Scatter(x=sim_df["day"], y=sim_df["v20_soc_pct"], mode="lines", name="V2.0 雙能源方案", line=dict(color="#16A34A", width=3)))
    fig_sim.update_layout(
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
        xaxis_title="模擬天數 (Day)",
        yaxis_title="電池剩餘電量 SoC (%)",
        yaxis_range=[0, 105],
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_sim, **_stretch_kwargs(st.plotly_chart))

    st.download_button(
        "⬇️ 下載 30 天模擬結果 CSV",
        data=sim_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="bozhifu_30day_sim.csv",
        mime="text/csv",
    )