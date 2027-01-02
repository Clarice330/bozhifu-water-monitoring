from __future__ import annotations

import hashlib
import html
import inspect
import io
import json
import math
import re
import warnings
from datetime import datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin, urlparse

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
    page_title="波智浮｜澳門水質監測與鹹潮預測平台",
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

FOCUS_OPTIONS = [
    "統一基準（時序最新值／區間中位值）",
    "保守口徑（全表最高風險／區間高值）",
    "表格最後一列",
]

TABLE_COLUMNS = ["時間／測點", "實測數值", "水溫 (°C)", "距河口距離 (km, 選填)"]
REPORT_COLUMNS = [
    "監測項目",
    "公告／實測數值",
    "單位",
    "等效鹽度 (PSU)",
    "EC25 (mS/cm)",
    "參考限值／標準",
    "風險等級（與 Tab 1 同公式）",
    "資料狀態／來源",
]
DEFAULT_CL_LIMIT = 250.0
NACL_CL_RATIO = 35.453 / (22.98976928 + 35.453)  # ≈ 0.6066 (1 g/L NaCl ≈ 606.6 mg/L Cl-)

MACAO_MARINE_URL = "https://www.marine.gov.mo/subpage.aspx?a_id=1706254888"
MACAO_WATER_REPORT_URL = "https://www.macaowater.com/about-macao-water/daily-water-quality-report"

OFFICIAL_HISTORY_PATH = Path("official_salinity_history.csv")
HISTORY_COLS = ["fetched_at", "low_mg_l", "high_mg_l", "mid_mg_l", "excerpt"]

OFFICIAL_WQ_HISTORY_PATH = Path("official_water_quality_history.csv")
WQ_HISTORY_COLS = ["fetched_at", "report_date", "item_name", "value_str", "unit", "limit_str", "plant", "method_note"]

_RE_FULL_DT = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$")
_RE_MD_TIME = re.compile(r"^\d{1,2}[-/]\d{1,2}\s+\d{1,2}:\d{2}(?::\d{2})?$")
_RE_TIME_ONLY = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2}))?$")

# 澳門自來水每日水質報告參數別名表（依最長別名優先匹配，嚴格區分「氯化物」與「餘氯／總氯」）
_WQ_PARAM_SPECS = [
    {
        "canonical": "總大腸菌群",
        "aliases": ["總大腸菌群", "总大肠菌群", "大腸菌群", "total coliforms", "total coliform"],
        "default_unit": "MPN/100mL",
        "salinity_kind": None,
    },
    {
        "canonical": "大腸桿菌",
        "aliases": ["大腸桿菌", "大肠杆菌", "escherichia coli", "e. coli", "e.coli"],
        "default_unit": "MPN/100mL",
        "salinity_kind": None,
    },
    {
        "canonical": "菌落總數",
        "aliases": ["菌落總數", "菌落总数", "細菌總數", "细菌总数", "總菌數", "標準菌落數", "heterotrophic plate count", "total plate count", "aerobic plate count", "hpc"],
        "default_unit": "CFU/mL",
        "salinity_kind": None,
    },
    {
        "canonical": "溶解性總固體 (TDS)",
        "aliases": ["溶解性總固體", "溶解性总固体", "總溶解固體", "total dissolved solids", "tds"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "總有機碳 (TOC)",
        "aliases": ["總有機碳", "总有机碳", "total organic carbon", "toc"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "耗氧量 (CODMn)",
        "aliases": ["耗氧量", "高錳酸鹽指數", "高锰酸盐指数", "oxygen consumed", "codmn", "cod"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "氯化物 (Cl⁻)",
        "aliases": ["供澳原水鹹度", "原水鹹度", "氯化物", "氯離子", "氯离子", "chloride", "cl⁻", "cl-", "鹹度", "咸度", "salinity"],
        "default_unit": "mg/L",
        "salinity_kind": "mg/L (氯化物 Cl⁻)",
    },
    {
        "canonical": "餘氯（游離氯）",
        "aliases": ["游離餘氯", "游离余氯", "自由餘氯", "游離氯", "游离氯", "餘氯", "余氯", "free residual chlorine", "residual chlorine", "free chlorine"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "總氯",
        "aliases": ["總氯", "总氯", "total chlorine"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "酸鹼值 (pH)",
        "aliases": ["酸鹼值", "酸碱值", "酸鹼度", "酸碱度", "ph value", "ph"],
        "default_unit": "pH",
        "salinity_kind": None,
    },
    {
        "canonical": "渾濁度",
        "aliases": ["渾濁度", "浑浊度", "濁度", "浊度", "turbidity"],
        "default_unit": "NTU",
        "salinity_kind": None,
    },
    {
        "canonical": "色度",
        "aliases": ["色度", "顏色", "colour", "color"],
        "default_unit": "度 / Pt-Co",
        "salinity_kind": None,
    },
    {
        "canonical": "氨氮",
        "aliases": ["氨氮", "ammonia nitrogen", "ammonia", "nh3-n"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "總硬度",
        "aliases": ["總硬度", "总硬度", "total hardness", "hardness"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "電導率",
        "aliases": ["電導率", "电导率", "conductivity", "ec25"],
        "default_unit": "µS/cm",
        "salinity_kind": "µS/cm (電導率 EC)",
    },
    {
        "canonical": "亞硝酸鹽",
        "aliases": ["亞硝酸鹽", "亚硝酸盐", "nitrite", "no2"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "硝酸鹽",
        "aliases": ["硝酸鹽", "硝酸盐", "nitrate", "no3"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "氟化物",
        "aliases": ["氟化物", "fluoride"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "硫酸鹽",
        "aliases": ["硫酸鹽", "硫酸盐", "sulphate", "sulfate"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "鐵",
        "aliases": ["鐵", "铁", "iron"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "錳",
        "aliases": ["錳", "锰", "manganese"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "鋁",
        "aliases": ["鋁", "铝", "aluminium", "aluminum"],
        "default_unit": "mg/L",
        "salinity_kind": None,
    },
    {
        "canonical": "臭和味",
        "aliases": ["臭和味", "氣味", "气味", "odour", "odor", "taste"],
        "default_unit": "—",
        "salinity_kind": None,
    },
    {
        "canonical": "肉眼可見物",
        "aliases": ["肉眼可見物", "肉眼可见物", "visible matter", "visible"],
        "default_unit": "—",
        "salinity_kind": None,
    },
    {
        "canonical": "水溫",
        "aliases": ["水溫", "水温", "temperature"],
        "default_unit": "°C",
        "salinity_kind": None,
    },
]

_MACAO_PLANT_KEYWORDS = (
    "青洲", "大水塘", "石排灣", "石排湾", "路環", "路环", "新口岸", "筷子基", "氹仔",
    "ilha verde", "main storage", "seac pai van", "coloane", "taipa", "水廠", "水厂", "plant", "wtps",
)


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


def make_offline_wq_demo_records(cl_threshold: float = DEFAULT_CL_LIMIT) -> list[dict]:
    """無法直連澳門自來水官網時的標準離線參考範例（明確標示非即時官網數據）。"""
    return [
        {"item_name": "酸鹼值 (pH)", "value_str": "7.4", "unit": "pH", "limit_str": "6.5–8.5（參考；以官網為準）", "plant": ""},
        {"item_name": "渾濁度", "value_str": "0.25", "unit": "NTU", "limit_str": "≤ 1.0（參考；以官網為準）", "plant": ""},
        {"item_name": "餘氯（游離氯）", "value_str": "0.60", "unit": "mg/L", "limit_str": "0.2–4.0（參考；以官網為準）", "plant": ""},
        {"item_name": "色度", "value_str": "5", "unit": "度 / Pt-Co", "limit_str": "≤ 15（參考；以官網為準）", "plant": ""},
        {
            "item_name": "氯化物 (Cl⁻)",
            "value_str": "120.0",
            "unit": "mg/L (Cl⁻)",
            "limit_str": f"≤ {cl_threshold:.0f} mg/L（注意線 {cl_threshold*0.6:.0f}）",
            "plant": "",
        },
        {"item_name": "總硬度", "value_str": "95.0", "unit": "mg/L", "limit_str": "≤ 450（參考；以官網為準）", "plant": ""},
        {"item_name": "溶解性總固體 (TDS)", "value_str": "210.0", "unit": "mg/L", "limit_str": "≤ 1000（參考；以官網為準）", "plant": ""},
        {"item_name": "菌落總數", "value_str": "< 10", "unit": "CFU/mL", "limit_str": "≤ 100（參考；以官網為準）", "plant": ""},
        {"item_name": "總大腸菌群", "value_str": "未檢出", "unit": "MPN/100mL", "limit_str": "不得檢出（參考；以官網為準）", "plant": ""},
    ]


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
# 全站唯一鹹潮風險判定引擎（嚴格分帶、零重疊、橙色僅用於超標警戒）
# ---------------------------------------------------------------------------
def classify_saltwater_intrusion(
    cl_mg_l: float,
    cl_limit: float = DEFAULT_CL_LIMIT,
    trend_cl_per_h: float = 0.0,
    tide_phase: str = "平潮／未知",
    is_spike: bool = False,
) -> dict:
    """
    全站唯一判定函式（Tab 1 頂部卡、明細表、預測表、Tab 2 原水與每日水質報告總表完全共用）：
      - 正常（綠燈）    ：cl < 0.6 × limit 且無 1h 破線趨勢 -> 風險指數 0–39
      - 注意（黃燈）    ：0.6 × limit <= cl < limit 或 1h 趨勢破線 -> 風險指數 40–64
      - 警戒（橙燈）    ：1.0 × limit <= cl < 2.0 × limit -> 風險指數 65–84
      - 危險（紅燈）    ：cl >= 2.0 × limit -> 風險指數 85–100
      - 待複核（紫燈）  ：單步突變跳變異常，暫緩評分（避免與橙色超標警報混色）
    """
    if is_spike:
        return {
            "level_code": -1,
            "short": "待複核",
            "level": "待複核（數值突變）",
            "color": "#7C3AED",
            "bg": "#F5F3FF",
            "icon": "🟣",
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

    trend_adj = 0.0
    if trend_cl_per_h > 0:
        trend_adj += min(3.0, (trend_cl_per_h / max(limit * 0.25, 10.0)) * 3.0)
    if "漲潮" in tide_phase:
        trend_adj += 2.0
    elif "高潮" in tide_phase:
        trend_adj += 1.0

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
    basis_note: str = "",
    range_breakdown_html: str = "",
    extra_warning: str | None = None,
) -> None:
    """在 Tab 1 最上方渲染統一的「鹹潮綜合風險指數」橫幅與 4 張 KPI 卡。"""
    with container:
        score_str = f"{diag['score']} / 100" if diag["score"] is not None else "待複核"
        health_str = f"{diag['health_score']} / 100" if diag["health_score"] is not None else "待複核"
        ruler_html = (
            f"統一分級尺規：🟢 正常 &lt;{cl_threshold*0.6:.0f} ｜ "
            f"🟡 注意 {cl_threshold*0.6:.0f}–{cl_threshold-0.1:.1f} ｜ "
            f"🟠 警戒 {cl_threshold:.0f}–{cl_threshold*2-0.1:.1f} ｜ "
            f"🔴 危險 ≥{cl_threshold*2:.0f} mg/L"
        )
        basis_html = (
            f"<div style='margin-top:4px;font-size:0.82rem;color:#334155;'><strong>評分口徑：</strong>{basis_note} ｜ {ruler_html}</div>"
            if basis_note
            else f"<div style='margin-top:4px;font-size:0.82rem;color:#334155;'>{ruler_html}</div>"
        )
        range_html = (
            f"<div style='margin-top:5px;font-size:0.85rem;color:#1E293B;background:rgba(255,255,255,0.65);border-radius:6px;padding:5px 8px;'>{range_breakdown_html}</div>"
            if range_breakdown_html
            else ""
        )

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
              {range_html}
              {basis_html}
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
# 官方當日區間：半日潮汐情境推估 ＋ 歷史公告自動累積（原水 ＋ 每日水質報告）
# ---------------------------------------------------------------------------
def forecast_from_official_range(
    low_cl: float,
    high_cl: float,
    horizon_hours: int = 3,
    tide_phase: str = "平潮／未知",
    scenario_mode: str = "tide_band",
    tide_period_h: float = 12.42,
) -> dict:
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


def _load_wq_history() -> pd.DataFrame:
    if isinstance(st.session_state.get("official_wq_history_df"), pd.DataFrame):
        return st.session_state["official_wq_history_df"].copy()
    if OFFICIAL_WQ_HISTORY_PATH.exists():
        try:
            df = pd.read_csv(OFFICIAL_WQ_HISTORY_PATH, dtype=str).fillna("")
            if set(WQ_HISTORY_COLS).issubset(df.columns):
                df = df[WQ_HISTORY_COLS].copy()
                st.session_state["official_wq_history_df"] = df
                return df.copy()
        except Exception:
            pass
    empty = pd.DataFrame(columns=WQ_HISTORY_COLS)
    st.session_state["official_wq_history_df"] = empty
    return empty.copy()


def _record_wq_snapshot(records: list[dict], report_date: str, fetched_at: str, method_note: str) -> None:
    """自動將成功擷取的澳門自來水每日水質報告參數歸檔至本機 CSV，離線時自動顯示最新紀錄。"""
    if not records:
        return
    day_key = (report_date or str(fetched_at)[:10]).strip()
    new_rows = [
        {
            "fetched_at": str(fetched_at),
            "report_date": day_key,
            "item_name": str(r.get("item_name", "")).strip(),
            "value_str": str(r.get("value_str", "")).strip(),
            "unit": str(r.get("unit", "")).strip(),
            "limit_str": str(r.get("limit_str", "")).strip(),
            "plant": str(r.get("plant", "")).strip(),
            "method_note": str(method_note),
        }
        for r in records
        if str(r.get("item_name", "")).strip()
    ]
    if not new_rows:
        return
    hist = _load_wq_history()
    if not hist.empty:
        # 同一報告日期與相同水廠／項目覆蓋更新，保留跨日歷史
        hist = hist[hist["report_date"].astype(str) != day_key]
    hist = pd.concat([hist, pd.DataFrame(new_rows, columns=WQ_HISTORY_COLS)], ignore_index=True)
    st.session_state["official_wq_history_df"] = hist
    try:
        hist.to_csv(OFFICIAL_WQ_HISTORY_PATH, index=False, encoding="utf-8-sig")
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
# 官方公開數據自動解析引擎：HTML 表格 ＋ 內嵌 JSON ＋ API/CSV/PDF ＋ 文字正則 ＋ Playwright
# ---------------------------------------------------------------------------
class _HTMLTableParser(HTMLParser):
    """零外部依賴的 HTML <table> 解析器，支援 HTML 實體解碼並自動略過 <script>/<style>。"""

    def __init__(self) -> None:
        super().__init__()
        self._in_table = 0
        self._in_row = False
        self._in_cell = False
        self._ignore_depth = 0
        self._cell_buf: list[str] = []
        self._cur_row: list[str] = []
        self._cur_table: list[list[str]] = []
        self.tables: list[list[list[str]]] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._ignore_depth += 1
            return
        if self._ignore_depth > 0:
            return
        if t == "table":
            self._in_table += 1
            if self._in_table == 1:
                self._cur_table = []
        elif self._in_table == 1 and t == "tr":
            self._in_row = True
            self._cur_row = []
        elif self._in_table == 1 and self._in_row and t in ("td", "th"):
            self._in_cell = True
            self._cell_buf = []
        elif self._in_cell and t == "br":
            self._cell_buf.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style") and self._ignore_depth > 0:
            self._ignore_depth -= 1
            return
        if self._ignore_depth > 0:
            return
        if self._in_table == 1 and self._in_cell and t in ("td", "th"):
            txt = html.unescape("".join(self._cell_buf)).replace("\xa0", " ")
            txt = re.sub(r"\s+", " ", txt).strip()
            self._cur_row.append(txt)
            self._in_cell = False
        elif self._in_table == 1 and self._in_row and t == "tr":
            if any(c for c in self._cur_row):
                self._cur_table.append(self._cur_row)
            self._in_row = False
        elif t == "table" and self._in_table > 0:
            if self._in_table == 1 and self._cur_table:
                self.tables.append(self._cur_table)
            self._in_table -= 1

    def handle_data(self, data: str) -> None:
        if self._ignore_depth == 0 and self._in_cell:
            self._cell_buf.append(data)


def extract_html_tables_to_dfs(html_text: str) -> list[pd.DataFrame]:
    """將 HTML 文字中的所有 <table> 轉為乾淨 DataFrame 清單（自動對齊欄數與去重表頭）。"""
    parser = _HTMLTableParser()
    try:
        parser.feed(html_text or "")
    except Exception:
        return []

    dfs: list[pd.DataFrame] = []
    for raw_tbl in parser.tables:
        if len(raw_tbl) < 2:
            continue
        max_cols = max(len(r) for r in raw_tbl)
        if max_cols < 2:
            continue
        padded = [r + [""] * (max_cols - len(r)) for r in raw_tbl]
        header_raw = padded[0]
        seen: dict[str, int] = {}
        cols = []
        for idx, h in enumerate(header_raw):
            name = h.strip() or f"欄位{idx + 1}"
            if name in seen:
                seen[name] += 1
                name = f"{name}_{seen[name]}"
            else:
                seen[name] = 0
            cols.append(name)
        df = pd.DataFrame(padded[1:], columns=cols)
        if not df.empty:
            dfs.append(df)
    return dfs


def _html_to_plain_text(raw_html: str) -> str:
    txt = re.sub(r"<script[^>]*>.*?</script>", " ", raw_html or "", flags=re.S | re.I)
    txt = re.sub(r"<style[^>]*>.*?</style>", " ", txt, flags=re.S | re.I)
    txt = re.sub(r"<(?:br|p|div|li|tr|h[1-6]|dd|dt)[^>]*>", "\n", txt, flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt).replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in txt.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def _match_wq_param(label: str) -> dict | None:
    """將原始參數欄位文字對應到標準水質參數定義（最長別名優先，嚴防餘氯誤判為氯化物）。"""
    s = re.sub(r"\s+", " ", str(label or "")).strip()
    if not s or len(s) > 48:
        return None
    low = s.lower()
    # 建立 (alias, spec) 依長度由長到短比對
    best = None
    best_len = 0
    for spec in _WQ_PARAM_SPECS:
        for al in spec["aliases"]:
            al_low = al.lower()
            if al_low in ("ph", "ec", "tds", "toc", "cod", "hpc"):
                if re.search(rf"(?<![a-z0-9]){re.escape(al_low)}(?![a-z0-9])", low):
                    if len(al_low) > best_len:
                        best, best_len = spec, len(al_low)
            elif al_low in low:
                # 防止單字 "iron" / "color" 等或中文 "氯" 混淆
                if al_low == "chlorine" and "chloride" in low:
                    continue
                if len(al_low) > best_len:
                    best, best_len = spec, len(al_low)
    return best


def _extract_unit_hint(text: str) -> str:
    t = str(text or "")
    patterns = [
        (r"µs/cm|μs/cm|us/cm", "µS/cm"),
        (r"ms/cm", "mS/cm"),
        (r"mg/l|毫克/升|毫克每升|ppm", "mg/L"),
        (r"mpn/100\s*ml", "MPN/100mL"),
        (r"cfu/100\s*ml", "CFU/100mL"),
        (r"cfu/ml|個/ml|个/ml", "CFU/mL"),
        (r"\bntu\b", "NTU"),
        (r"\bpsu\b|‰", "PSU"),
        (r"pt-?co|度", "度 / Pt-Co"),
        (r"°c|℃", "°C"),
    ]
    low = t.lower()
    for pat, norm in patterns:
        if re.search(pat, low):
            return norm
    return ""


def _parse_wq_numeric_value(val_str: str) -> tuple[float | None, str, bool]:
    """
    解析水質報告數值字串，回傳 (float_val_or_None, comparator, is_absent)。
    支援：'7.4', '< 0.1', '≤10', '0.25 NTU', '1,000', '未檢出', 'ND'。
    """
    s = str(val_str or "").strip().replace(",", "")
    if not s or s in ("—", "-", "--", "N/A", "n/a", "待更新"):
        return None, "", False
    if any(k in s.upper() for k in ("未檢出", "未检出", "ND", "N.D.", "ABSENT", "NIL", "無", "无", "不檢出", "不得檢出")):
        return 0.0, "", True
    m = re.search(r"([<>≤≥]=?|<|>)?\s*(\d+(?:\.\d+)?)", s)
    if m:
        return float(m.group(2)), (m.group(1) or ""), False
    return None, "", False


def _detect_salinity_unit_kind(item_name: str, unit_str: str) -> str | None:
    """
    僅針對真正的「氯化物／原水鹹度／鹽度／電導率」回傳 convert_any_input 單位鍵；
    嚴格排除「餘氯／總氯／游離氯」。
    """
    name_low = str(item_name or "").lower()
    if any(bad in name_low for bad in ("餘氯", "余氯", "游離氯", "游离氯", "自由氯", "總氯", "总氯", "residual", "free chlor", "total chlor")):
        return None
    is_cl = any(k in name_low for k in ("氯化物", "氯離子", "氯离子", "chloride", "cl⁻", "cl-", "鹹度", "咸度", "salinity"))
    is_ec = any(k in name_low for k in ("電導率", "电导率", "conductivity", "ec25"))
    if not (is_cl or is_ec):
        return None
    u_low = str(unit_str or "").lower()
    if "µs" in u_low or "μs" in u_low or "us/cm" in u_low:
        return "µS/cm (電導率 EC)"
    if "ms/cm" in u_low:
        return "mS/cm (電導率 EC)"
    if "psu" in u_low or "‰" in u_low:
        return "PSU (實用鹽度 / ‰)"
    if is_ec:
        return "µS/cm (電導率 EC)"
    return "mg/L (氯化物 Cl⁻)"


def _evaluate_wq_row(
    item_name: str,
    val_str: str,
    unit_str: str,
    limit_str: str,
    cl_threshold: float,
    tide_phase: str,
    is_demo: bool = False,
) -> dict:
    """統一評估單一水質報告列：鹹度類共用 Tab 1 風險引擎，其他參數依限值進行合規判斷。"""
    num_val, cmp_op, is_absent = _parse_wq_numeric_value(val_str)
    sal_kind = _detect_salinity_unit_kind(item_name, unit_str)

    if sal_kind is not None and num_val is not None:
        conv = convert_any_input(num_val, sal_kind, 20.0)
        d = classify_saltwater_intrusion(conv["cl_mg_l"], cl_threshold, 0.0, tide_phase)
        score_txt = f"{d['score']}/100" if d["score"] is not None else "待複核"
        return {
            "psu_str": f"{conv['psu']:.3f}",
            "ec25_str": f"{conv['ec25_ms_cm']:.3f}",
            "status_str": f"{d['icon']} {d['short']}（{score_txt}）",
            "cl_mg_l": conv["cl_mg_l"],
            "limit_display": f"≤ {cl_threshold:.0f} mg/L（注意線 {cl_threshold*0.6:.0f}）",
        }

    # 非鹹度水質項目：自動比對參考限值／標準
    limit_clean = str(limit_str or "").replace("—", "-").replace("–", "-").replace("~", "-").strip()
    status = "—（非鹹度項目）"

    if is_absent:
        if any(k in limit_clean for k in ("不得檢出", "不得检出", "未檢出", "absent", "0", "ND")):
            status = "🟢 符合參考（示範）" if is_demo else "🟢 符合標準"
        else:
            status = "🟢 未檢出（示範）" if is_demo else "🟢 未檢出"
    elif num_val is not None and limit_clean:
        # 區間標準 lo - hi (例如 6.5 - 8.5)
        m_rng = re.search(r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)", limit_clean)
        m_le = re.search(r"[≤<]\s*(\d+(?:\.\d+)?)", limit_clean)
        m_ge = re.search(r"[≥>]\s*(\d+(?:\.\d+)?)", limit_clean)
        if m_rng:
            lo_b, hi_b = float(m_rng.group(1)), float(m_rng.group(2))
            if lo_b <= num_val <= hi_b:
                status = "🟢 符合參考（示範）" if is_demo else "🟢 符合標準"
            elif num_val < lo_b:
                status = "🟠 低於標準下限"
            else:
                status = "🟠 超出標準上限"
        elif m_le:
            hi_b = float(m_le.group(1))
            if num_val <= hi_b or (cmp_op in ("<", "≤") and num_val <= hi_b):
                status = "🟢 符合參考（示範）" if is_demo else "🟢 符合標準"
            else:
                status = "🟠 超出標準上限"
        elif m_ge:
            lo_b = float(m_ge.group(1))
            if num_val >= lo_b:
                status = "🟢 符合參考（示範）" if is_demo else "🟢 符合標準"
            else:
                status = "🟠 低於標準下限"
    elif is_demo:
        status = "⚪ 示範（非即時）"

    return {
        "psu_str": "—",
        "ec25_str": "—",
        "status_str": status,
        "cl_mg_l": None,
        "limit_display": limit_str or "依官方公告標準",
    }


def _extract_report_date(text: str) -> str:
    """從網頁文字擷取報告日期（優先匹配 YYYY-MM-DD / YYYY年M月D日 / DD/MM/YYYY）。"""
    t = str(text or "")
    for pat, fmt in [
        (r"(20\d{2})\s*[-/年]\s*(\d{1,2})\s*[-/月]\s*(\d{1,2})\s*日?", "ymd"),
        (r"\b(\d{1,2})[-/](\d{1,2})[-/](20\d{2})\b", "dmy"),
    ]:
        m = re.search(pat, t)
        if m:
            try:
                if fmt == "ymd":
                    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                else:
                    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if 1 <= mo <= 12 and 1 <= d <= 31:
                    return f"{y:04d}-{mo:02d}-{d:02d}"
            except ValueError:
                pass
    return ""


def _score_wq_table(df: pd.DataFrame) -> int:
    """評估一張 HTML 表格有多像「每日水質報告參數表」。"""
    if df is None or df.empty:
        return 0
    score = 0
    # 檢查列內容與欄名
    all_cells = [str(c) for c in df.columns]
    for col in df.columns:
        all_cells.extend(df[col].astype(str).tolist())
    matched_params = set()
    for cell in all_cells:
        sp = _match_wq_param(cell)
        if sp:
            matched_params.add(sp["canonical"])
    score += len(matched_params) * 10
    hdr_joined = " ".join(str(c).lower() for c in df.columns)
    for kw in ("單位", "unit", "標準", "限值", "standard", "limit", "項目", "參數", "parameter", "水廠", "plant", "ph", "ntu", "mg/l"):
        if kw in hdr_joined:
            score += 3
    return score


def _normalize_table_to_wq_records(df: pd.DataFrame) -> list[dict]:
    """
    自動將官方 HTML 表格（支援標準縱表、多水廠矩陣表、橫置參數表、雙欄鍵值表）
    轉換為統一的標準紀錄清單：[{"item_name", "value_str", "unit", "limit_str", "plant"}]。
    """
    if df is None or df.empty:
        return []
    cols = [str(c).strip() for c in df.columns]
    records: list[dict] = []

    # 情況 1：橫置表（欄名為水質參數，例如 | 水廠／日期 | pH | 渾濁度 | 餘氯 | 氯化物 |）
    hdr_matches = {i: _match_wq_param(c) for i, c in enumerate(cols)}
    hdr_matched_count = sum(1 for v in hdr_matches.values() if v is not None)
    if hdr_matched_count >= 2:
        label_col_idx = next((i for i in range(len(cols)) if hdr_matches.get(i) is None), None)
        for _, row in df.iterrows():
            plant_or_dt = str(row.iloc[label_col_idx]).strip() if label_col_idx is not None else ""
            # 若是「標準/限值」橫列則略過或存到 limit
            is_limit_row = any(k in plant_or_dt.lower() for k in ("標準", "限值", "standard", "limit", "guideline"))
            if is_limit_row:
                continue
            for i, spec in hdr_matches.items():
                if spec is None:
                    continue
                val_s = str(row.iloc[i]).strip()
                if not val_s:
                    continue
                unit_s = _extract_unit_hint(cols[i]) or _extract_unit_hint(val_s) or spec["default_unit"]
                records.append({
                    "item_name": spec["canonical"],
                    "value_str": re.sub(r"\s*(?:mg/l|ntu|psu|µs/cm|μs/cm|us/cm|ms/cm|cfu/ml|mpn/100ml)\s*$", "", val_s, flags=re.I).strip() or val_s,
                    "unit": unit_s,
                    "limit_str": "",
                    "plant": plant_or_dt if plant_or_dt and len(plant_or_dt) <= 24 else "",
                })
        if records:
            return records

    # 情況 2：標準縱表（一列一個參數，可能有「單位」「標準/限值」以及單值或多水廠欄位）
    item_col = _find_matching_col(cols, ["項目", "監測項目", "水質項目", "參數", "水質參數", "檢驗項目", "parameter", "item", "name", "indicator"])
    if item_col is None:
        # 自動偵測哪一欄包含最多水質參數名稱
        best_c, best_cnt = None, 0
        for c in cols:
            cnt = sum(1 for v in df[c].astype(str) if _match_wq_param(v) is not None)
            if cnt > best_cnt:
                best_c, best_cnt = c, cnt
        if best_cnt >= 2:
            item_col = best_c

    if item_col is not None:
        unit_col = _find_matching_col(cols, ["單位", "单位", "unit", "units"])
        limit_col = _find_matching_col(cols, ["標準", "限值", "標準限值", "參考限值", "指引值", "最高限值", "standard", "limit", "guideline", "macao standard", "參考標準"])
        # 其他非 item / unit / limit 欄位視為數值欄或水廠欄
        val_cols = [c for c in cols if c not in {item_col, unit_col, limit_col}]
        if not val_cols:
            return []

        for _, row in df.iterrows():
            raw_item = str(row[item_col]).strip()
            spec = _match_wq_param(raw_item)
            if not spec:
                continue
            unit_raw = str(row[unit_col]).strip() if unit_col else ""
            limit_raw = str(row[limit_col]).strip() if limit_col else ""
            unit_final = unit_raw or _extract_unit_hint(raw_item) or spec["default_unit"]

            # 多水廠欄位 vs 單一數值欄
            multi_plant = len(val_cols) > 1 or any(
                any(pk in c.lower() for pk in _MACAO_PLANT_KEYWORDS) for c in val_cols
            )
            for vc in val_cols:
                val_s = str(row[vc]).strip()
                if not val_s:
                    continue
                nv, _, is_abs = _parse_wq_numeric_value(val_s)
                if nv is None and not is_abs:
                    continue
                u_eff = _extract_unit_hint(val_s) or _extract_unit_hint(vc) or unit_final
                val_clean = re.sub(r"\s*(?:mg/l|ntu|psu|µs/cm|μs/cm|us/cm|ms/cm|cfu/ml|mpn/100ml)\s*$", "", val_s, flags=re.I).strip() or val_s
                plant_name = vc if multi_plant and vc not in ("數值", "實測值", "結果", "平均", "value", "result", "欄位2") else ""
                records.append({
                    "item_name": spec["canonical"],
                    "value_str": val_clean,
                    "unit": u_eff,
                    "limit_str": limit_raw,
                    "plant": plant_name,
                })
    return records


def _dedupe_wq_records(records: list[dict]) -> list[dict]:
    seen = set()
    out = []
    for r in records:
        key = (str(r.get("item_name", "")).strip(), str(r.get("plant", "")).strip())
        if not key[0] or key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def _walk_json_for_wq_records(obj, out: list[dict], depth: int = 0) -> None:
    """遞迴掃描 JSON（內嵌腳本或 API 回傳），自動擷取水質參數紀錄。"""
    if depth > 10 or len(out) >= 120:
        return
    if isinstance(obj, list):
        for item in obj:
            _walk_json_for_wq_records(item, out, depth + 1)
    elif isinstance(obj, dict):
        # 狀況 A：物件本身是單筆參數 {"name": "pH", "value": "7.4", "unit": "", "limit": "6.5-8.5"}
        name_keys = ("name", "item", "parameter", "param", "label", "title", "itemName", "paramName", "項目", "參數")
        val_keys = ("value", "result", "avg", "average", "val", "reading", "measured", "content", "數值", "結果")
        unit_keys = ("unit", "units", "單位")
        limit_keys = ("standard", "limit", "guideline", "spec", "std", "標準", "限值")
        plant_keys = ("plant", "station", "location", "site", "水廠", "廠區")

        raw_name = next((str(obj[k]).strip() for k in name_keys if k in obj and isinstance(obj[k], (str, int, float))), "")
        raw_val = next((str(obj[k]).strip() for k in val_keys if k in obj and obj[k] is not None and not isinstance(obj[k], (dict, list))), "")
        spec = _match_wq_param(raw_name) if raw_name else None
        if spec and raw_val:
            nv, _, is_abs = _parse_wq_numeric_value(raw_val)
            if nv is not None or is_abs:
                unit_s = next((str(obj[k]).strip() for k in unit_keys if k in obj and isinstance(obj[k], str)), "")
                limit_s = next((str(obj[k]).strip() for k in limit_keys if k in obj and isinstance(obj[k], (str, int, float))), "")
                plant_s = next((str(obj[k]).strip() for k in plant_keys if k in obj and isinstance(obj[k], str)), "")
                out.append({
                    "item_name": spec["canonical"],
                    "value_str": raw_val,
                    "unit": unit_s or _extract_unit_hint(raw_val) or spec["default_unit"],
                    "limit_str": limit_s,
                    "plant": plant_s,
                })
                return

        # 狀況 B：鍵本身就是參數名（{"pH": 7.4, "turbidity": 0.25, "chloride": 115}）
        for k, v in obj.items():
            if not isinstance(v, (dict, list)) and v is not None:
                sp = _match_wq_param(str(k))
                if sp:
                    vs = str(v).strip()
                    nv, _, is_abs = _parse_wq_numeric_value(vs)
                    if nv is not None or is_abs:
                        out.append({
                            "item_name": sp["canonical"],
                            "value_str": vs,
                            "unit": _extract_unit_hint(vs) or sp["default_unit"],
                            "limit_str": "",
                            "plant": "",
                        })
            else:
                _walk_json_for_wq_records(v, out, depth + 1)


def _extract_wq_from_embedded_json(html_text: str) -> list[dict]:
    """從 HTML <script> 標籤（__NEXT_DATA__、__NUXT__、application/json 或內嵌陣列）自動抽取水質報告。"""
    records: list[dict] = []
    # 1. <script id="__NEXT_DATA__"> 或 type="application/json"
    for m in re.finditer(r"<script[^>]*>(.*?)</script>", html_text or "", flags=re.S | re.I):
        body = (m.group(1) or "").strip()
        if not body or len(body) < 10:
            continue
        if not any(kw in body.lower() for kw in ("ph", "turbid", "chlor", "渾濁", "濁度", "餘氯", "氯化物", "salin", "色度", "菌落", "大腸")):
            continue
        # 嘗試整段 JSON 解析
        candidates = [body]
        # 嘗試抓取賦值後的 JSON 物件/陣列
        for m_assign in re.finditer(r"=\s*(\{.*\}|\[.*\])\s*;?", body, flags=re.S):
            candidates.append(m_assign.group(1))
        for cand in candidates:
            if len(cand) > 2_000_000:
                continue
            try:
                parsed = json.loads(cand)
                _walk_json_for_wq_records(parsed, records)
            except Exception:
                continue
    return _dedupe_wq_records(records)


def _extract_wq_from_text_regex(plain_text: str) -> list[dict]:
    """從網頁純文字自動比對「參數名稱 → 數值／未檢出」配對（排除標準說明句子避免誤抓限值）。"""
    records: list[dict] = []
    for line in (plain_text or "").splitlines():
        ln = line.strip()
        if len(ln) < 3 or len(ln) > 120:
            continue
        spec = _match_wq_param(ln)
        if not spec:
            continue
        # 找到別名位置，只看它後面的文字
        ln_low = ln.lower()
        pos_end = -1
        for al in sorted(spec["aliases"], key=len, reverse=True):
            idx = ln_low.find(al.lower())
            if idx >= 0:
                pos_end = idx + len(al)
                break
        if pos_end < 0:
            continue
        tail = ln[pos_end:].strip(" :：|\t-")
        if not tail:
            continue
        # 避免把「標準為 250 mg/L」「不得超過 1.0 NTU」當成實測值
        if re.match(r"^(?:標準|标准|限值|上限|不得超過|不得超过|不高於|不高于|衛生標準|who|guideline)", tail, flags=re.I):
            continue
        if any(k in tail for k in ("未檢出", "未检出", "N.D.", "ABSENT")):
            records.append({
                "item_name": spec["canonical"],
                "value_str": "未檢出",
                "unit": spec["default_unit"],
                "limit_str": "",
                "plant": "",
            })
            continue
        m_val = re.match(r"^([<>≤≥]?\s*\d+(?:\.\d+)?)\s*(mg/L|NTU|PSU|µS/cm|μS/cm|uS/cm|mS/cm|CFU/mL|MPN/100mL|‰|度|°C|℃)?", tail, flags=re.I)
        if m_val:
            num_txt = m_val.group(1).strip()
            unit_txt = _extract_unit_hint(m_val.group(2) or "") or spec["default_unit"]
            records.append({
                "item_name": spec["canonical"],
                "value_str": num_txt,
                "unit": unit_txt,
                "limit_str": "",
                "plant": "",
            })
    return _dedupe_wq_records(records)


def _discover_report_data_urls(html_text: str, base_url: str) -> dict:
    """從 HTML 中探索同網域的 API/JSON、CSV、PDF 水質報告連結（嚴格限制同網域防 SSRF）。"""
    base_host = urlparse(base_url).netloc.lower()
    json_urls, csv_urls, pdf_urls = [], [], []
    seen = set()

    raw_refs = re.findall(r'(?:href|src|data-url|data-api)\s*=\s*["\']([^"\']+)["\']', html_text or "", flags=re.I)
    raw_refs += re.findall(r'["\']((?:https?://[^"\'\s]+|/[a-zA-Z0-9_\-/\.]+)(?:water|quality|report|daily|api)[^"\'\s]*)["\']', html_text or "", flags=re.I)

    for ref in raw_refs:
        if ref.startswith(("javascript:", "mailto:", "tel:", "#")):
            continue
        full = urljoin(base_url, html.unescape(ref.strip()))
        p = urlparse(full)
        if p.scheme not in ("http", "https"):
            continue
        host = p.netloc.lower()
        # 僅允許同網域或 macaowater.com 子網域
        if host != base_host and not host.endswith(".macaowater.com"):
            continue
        path_low = p.path.lower()
        if any(path_low.endswith(ext) for ext in (".js", ".css", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".woff", ".woff2", ".ttf")):
            continue
        if full in seen:
            continue
        seen.add(full)
        if path_low.endswith(".pdf"):
            pdf_urls.append(full)
        elif path_low.endswith(".csv"):
            csv_urls.append(full)
        elif path_low.endswith(".json") or "/api/" in path_low or "format=json" in p.query.lower():
            json_urls.append(full)

    return {"json_urls": json_urls[:4], "csv_urls": csv_urls[:2], "pdf_urls": pdf_urls[:2]}


def _try_parse_pdf_bytes(raw_bytes: bytes) -> tuple[list[dict], str]:
    """若本機環境已安裝 pypdf，嘗試直接解析官網 PDF 報告文字。"""
    try:
        import pypdf
    except ImportError:
        return [], ""
    try:
        reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
        pages_txt = "\n".join((p.extract_text() or "") for p in reader.pages[:4])
        recs = _extract_wq_from_text_regex(pages_txt)
        return recs, _extract_report_date(pages_txt)
    except Exception:
        return [], ""


def _try_playwright_render(url: str, timeout_ms: int = 15000) -> tuple[str | None, str | None, str]:
    """若官網採純前端 JS 渲染且本機已安裝 Playwright，自動以無頭瀏覽器載入完整 DOM。"""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        return None, None, "no_playwright"
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(url, wait_until="networkidle", timeout=timeout_ms)
            page.wait_for_timeout(1200)
            rendered_html = page.content()
            rendered_text = page.inner_text("body")
            browser.close()
            return rendered_html, rendered_text, "ok"
    except Exception as exc:
        return None, None, f"{type(exc).__name__}"


def _extract_salinity_range_strict(text: str) -> tuple[float, float, str] | None:
    """
    從公告純文字精準擷取「原水鹹度」範圍（避開網頁中「標準／限值 250 mg/L」等說明文字誤抓）。
    回傳 (low, high, excerpt) 或 None。
    """
    patterns_range = [
        r"(?:供澳)?原水鹹度(?:約|介乎|為)?\s*(\d+(?:\.\d+)?)\s*(?:[-–—至~]|到)\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L|毫克每升)",
        r"鹹度(?:約|介乎|為)?\s*(\d+(?:\.\d+)?)\s*(?:[-–—至~]|到)\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L)",
    ]
    for pat in patterns_range:
        m = re.search(pat, text)
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            if lo > hi:
                lo, hi = hi, lo
            if 0.0 <= hi <= 35000.0:
                return lo, hi, m.group(0)

    m_single = re.search(
        r"(?:供澳)?原水鹹度(?:約|為)?\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L|毫克每升)",
        text,
    )
    if m_single:
        v = float(m_single.group(1))
        if 0.0 <= v <= 35000.0:
            return v, v, m_single.group(0)

    for m_fb in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:[-–—至~]|到)\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L)", text):
        ctx = text[max(0, m_fb.start() - 20):m_fb.start()]
        if any(bad in ctx for bad in ("標準", "限值", "閾值", "上限", "衛生", "WHO", "世衛")):
            continue
        if any(good in ctx for good in ("鹹度", "原水", "氯化物", "鹹潮")):
            lo, hi = float(m_fb.group(1)), float(m_fb.group(2))
            if lo > hi:
                lo, hi = hi, lo
            if 0.0 <= hi <= 35000.0:
                return lo, hi, m_fb.group(0)
    return None


def _http_get_safe(url: str, headers: dict, timeout_pair: tuple[int, int], verify_ssl: bool):
    if not verify_ssl:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return requests.get(url, timeout=timeout_pair, headers=headers, verify=False)
    return requests.get(url, timeout=timeout_pair, headers=headers, verify=True)


@st.cache_data(ttl=300, show_spinner=False)
def fetch_macao_raw_water_salinity(
    allow_ssl_fallback: bool = False,
    timeout_pair: tuple[int, int] = (10, 20),
) -> dict:
    """抓取澳門海事及水務局原水鹹度公告，支援完整標頭、嚴格句型比對與 SSL 備援選項。"""
    url = MACAO_MARINE_URL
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

            resp = _http_get_safe(url, headers, timeout_pair, verify_ssl)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            html_tables = extract_html_tables_to_dfs(resp.text)
            plain_text = _html_to_plain_text(resp.text).replace("\n", " ")

            matched = _extract_salinity_range_strict(plain_text)
            if matched:
                low, high, excerpt = matched
                return {
                    "ok": True,
                    "low": low,
                    "high": high,
                    "excerpt": excerpt,
                    "tables": html_tables,
                    "url": url,
                    "fetched_at": ts_str,
                    "ssl_unverified": ssl_unverified_used,
                }
            return {
                "ok": False,
                "error": f"已連線官網（HTTP {resp.status_code}），但未比對到原水鹹度區間句型。",
                "detail": f"HTML 長度 {len(resp.text)} 字元，擷取到 {len(html_tables)} 張表格。",
                "tables": html_tables,
                "url": url,
                "fetched_at": ts_str,
            }
        except requests.exceptions.SSLError as exc:
            last_exc = exc
            if not allow_ssl_fallback or attempt == 1:
                return {
                    "ok": False,
                    "error": "目前網路環境憑證驗證失敗（SSLError），已改以備援表格呈現。",
                    "detail": str(exc)[:300],
                    "tables": [],
                    "url": url,
                    "fetched_at": ts_str,
                }
        except requests.exceptions.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "未知"
            return {
                "ok": False,
                "error": f"官網回應 HTTP {status}，已改以備援表格呈現。",
                "detail": str(exc)[:300],
                "tables": [],
                "url": url,
                "fetched_at": ts_str,
            }
        except Exception as exc:
            last_exc = exc
            if attempt == 1:
                return {
                    "ok": False,
                    "error": f"目前環境暫無法直連官網（{type(exc).__name__}），已改以備援表格呈現。",
                    "detail": str(exc)[:300],
                    "tables": [],
                    "url": url,
                    "fetched_at": ts_str,
                }

    return {
        "ok": False,
        "error": "暫無法連線澳門海事局官網，已改以備援表格呈現。",
        "detail": "",
        "tables": [],
        "url": url,
        "fetched_at": ts_str,
    }


@st.cache_data(ttl=300, show_spinner=False)
def fetch_macao_water_daily_report(
    allow_ssl_fallback: bool = False,
    timeout_pair: tuple[int, int] = (10, 20),
) -> dict:
    """
    全自動多策略擷取澳門自來水「每日水質報告」：
      1) HTML <table> 解析（含多水廠矩陣／橫置表）
      2) <script> 內嵌 JSON 解析（Next.js / Nuxt / SPA 資料payload）
      3) 同網域 API JSON / CSV / PDF 端點自動探索解析
      4) 純文字參數鍵值正則萃取
      5) 選配 Playwright 無頭瀏覽器渲染（僅在本機有安裝時自動啟用）
    """
    url = MACAO_WATER_REPORT_URL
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

    last_exc = None
    verify_ssl = True
    raw_html = ""
    ssl_unverified_used = False

    for attempt in range(2):
        try:
            if attempt == 1 and allow_ssl_fallback and isinstance(last_exc, requests.exceptions.SSLError):
                verify_ssl = False
                ssl_unverified_used = True
            resp = _http_get_safe(url, headers, timeout_pair, verify_ssl)
            resp.raise_for_status()
            resp.encoding = resp.apparent_encoding or "utf-8"
            raw_html = resp.text
            break
        except requests.exceptions.SSLError as exc:
            last_exc = exc
            if not allow_ssl_fallback or attempt == 1:
                return {
                    "ok": False,
                    "records": [],
                    "tables": [],
                    "report_date": "",
                    "pdf_url": "",
                    "fetched_at": ts_str,
                    "url": url,
                    "method": "none",
                    "note": "目前網路環境憑證驗證失敗（SSLError），已自動切換歷史存檔或離線參考表格。",
                }
        except Exception as exc:
            last_exc = exc
            if attempt == 1:
                return {
                    "ok": False,
                    "records": [],
                    "tables": [],
                    "report_date": "",
                    "pdf_url": "",
                    "fetched_at": ts_str,
                    "url": url,
                    "method": "none",
                    "note": f"目前環境暫無法直連澳門自來水官網（{type(exc).__name__}），已自動切換歷史存檔或離線參考表格。",
                }

    plain_text = _html_to_plain_text(raw_html)
    report_date = _extract_report_date(plain_text) or ts_str[:10]
    discovered = _discover_report_data_urls(raw_html, url)
    pdf_url = discovered["pdf_urls"][0] if discovered["pdf_urls"] else ""

    # 策略 1：靜態 HTML <table>
    dfs = extract_html_tables_to_dfs(raw_html)
    if dfs:
        dfs_sorted = sorted(dfs, key=_score_wq_table, reverse=True)
        recs = []
        for t_df in dfs_sorted:
            if _score_wq_table(t_df) >= 10:
                recs.extend(_normalize_table_to_wq_records(t_df))
        recs = _dedupe_wq_records(recs)
        if recs:
            return {
                "ok": True,
                "records": recs,
                "tables": dfs_sorted,
                "report_date": report_date,
                "pdf_url": pdf_url,
                "fetched_at": ts_str,
                "url": url,
                "method": "html_table",
                "note": f"已自動從官網 HTML 表格擷取 {len(recs)} 筆水質指標（原始表格 {len(dfs_sorted)} 張）。",
                "ssl_unverified": ssl_unverified_used,
            }

    # 策略 2：內嵌 JSON
    json_recs = _extract_wq_from_embedded_json(raw_html)
    if len(json_recs) >= 2:
        return {
            "ok": True,
            "records": json_recs,
            "tables": dfs,
            "report_date": report_date,
            "pdf_url": pdf_url,
            "fetched_at": ts_str,
            "url": url,
            "method": "embedded_json",
            "note": f"已自動從官網內嵌結構化資料擷取 {len(json_recs)} 筆水質指標。",
            "ssl_unverified": ssl_unverified_used,
        }

    # 策略 3：同網域探索 JSON API / CSV / PDF
    probe_timeout = (min(5, timeout_pair[0]), min(8, timeout_pair[1]))
    for api_url in discovered["json_urls"]:
        try:
            ar = _http_get_safe(api_url, {**headers, "Accept": "application/json,*/*"}, probe_timeout, verify_ssl)
            if ar.status_code == 200 and len(ar.content) <= 3 * 1024 * 1024:
                recs: list[dict] = []
                _walk_json_for_wq_records(ar.json(), recs)
                recs = _dedupe_wq_records(recs)
                if len(recs) >= 2:
                    return {
                        "ok": True,
                        "records": recs,
                        "tables": dfs,
                        "report_date": _extract_report_date(ar.text) or report_date,
                        "pdf_url": pdf_url,
                        "fetched_at": ts_str,
                        "url": api_url,
                        "method": "json_api",
                        "note": f"已自動連線官網公開 API 擷取 {len(recs)} 筆水質指標。",
                        "ssl_unverified": ssl_unverified_used,
                    }
        except Exception:
            continue

    for csv_url in discovered["csv_urls"]:
        try:
            cr = _http_get_safe(csv_url, headers, probe_timeout, verify_ssl)
            if cr.status_code == 200 and len(cr.content) <= 3 * 1024 * 1024:
                cr.encoding = cr.apparent_encoding or "utf-8"
                c_df = pd.read_csv(io.StringIO(cr.text))
                recs = _dedupe_wq_records(_normalize_table_to_wq_records(c_df))
                if len(recs) >= 2:
                    return {
                        "ok": True,
                        "records": recs,
                        "tables": [c_df] + dfs,
                        "report_date": _extract_report_date(cr.text) or report_date,
                        "pdf_url": pdf_url,
                        "fetched_at": ts_str,
                        "url": csv_url,
                        "method": "csv_link",
                        "note": f"已自動讀取官網 CSV 報告共 {len(recs)} 筆水質指標。",
                        "ssl_unverified": ssl_unverified_used,
                    }
        except Exception:
            continue

    for pu in discovered["pdf_urls"]:
        try:
            pr = _http_get_safe(pu, headers, probe_timeout, verify_ssl)
            if pr.status_code == 200 and len(pr.content) <= 5 * 1024 * 1024:
                p_recs, p_date = _try_parse_pdf_bytes(pr.content)
                if len(p_recs) >= 2:
                    return {
                        "ok": True,
                        "records": p_recs,
                        "tables": dfs,
                        "report_date": p_date or report_date,
                        "pdf_url": pu,
                        "fetched_at": ts_str,
                        "url": pu,
                        "method": "pdf_parse",
                        "note": f"已自動解析官網 PDF 水質報告共 {len(p_recs)} 筆指標。",
                        "ssl_unverified": ssl_unverified_used,
                    }
        except Exception:
            continue

    # 策略 4：純文字參數正則萃取
    txt_recs = _extract_wq_from_text_regex(plain_text)
    if len(txt_recs) >= 3:
        return {
            "ok": True,
            "records": txt_recs,
            "tables": dfs,
            "report_date": report_date,
            "pdf_url": pdf_url,
            "fetched_at": ts_str,
            "url": url,
            "method": "text_regex",
            "note": f"已自動從官網頁面文字擷取並結構化 {len(txt_recs)} 筆水質指標。",
            "ssl_unverified": ssl_unverified_used,
        }

    # 策略 5：若頁面屬純前端 JS 渲染且本機已裝 Playwright，自動啟動無頭渲染再解析一次
    pw_html, pw_text, pw_status = _try_playwright_render(url)
    if pw_status == "ok" and pw_html:
        pw_dfs = sorted(extract_html_tables_to_dfs(pw_html), key=_score_wq_table, reverse=True)
        pw_recs: list[dict] = []
        for t_df in pw_dfs:
            if _score_wq_table(t_df) >= 10:
                pw_recs.extend(_normalize_table_to_wq_records(t_df))
        pw_recs = _dedupe_wq_records(pw_recs)
        if not pw_recs:
            pw_recs = _extract_wq_from_embedded_json(pw_html)
        if not pw_recs and pw_text:
            pw_recs = _extract_wq_from_text_regex(pw_text)
        if pw_recs:
            return {
                "ok": True,
                "records": pw_recs,
                "tables": pw_dfs,
                "report_date": _extract_report_date(pw_text or "") or report_date,
                "pdf_url": pdf_url,
                "fetched_at": ts_str,
                "url": url,
                "method": "playwright",
                "note": f"已透過無頭瀏覽器渲染並自動擷取 {len(pw_recs)} 筆水質指標。",
                "ssl_unverified": ssl_unverified_used,
            }

    extra_tip = (
        "（本機尚未安裝 Playwright；若官網採動態渲染，可於終端執行 `pip install playwright && playwright install chromium` 啟用自動動態抓取。）"
        if pw_status == "no_playwright"
        else ""
    )
    return {
        "ok": False,
        "records": [],
        "tables": dfs,
        "report_date": report_date,
        "pdf_url": pdf_url,
        "fetched_at": ts_str,
        "url": url,
        "method": "fallback",
        "note": f"官網採動態前端渲染或暫無可解析靜態欄位，已自動顯示歷史存檔或標準參考表格。{extra_tip}",
    }


def build_unified_water_report_table(
    macao_res: dict | None,
    hist_df: pd.DataFrame,
    cl_threshold: float,
    tide_phase: str = "平潮／未知",
) -> tuple[pd.DataFrame, str, str]:
    """
    永遠產生結構完整、與 Tab 1 完全同標準的「供澳原水鹹度報告表格」。
    優先序：1. 本次即時抓取 -> 2. 歷史已存檔公告 -> 3. 離線參考範例（誠實標註非即時）。
    回傳：(report_df, mode_badge_text, mode_kind)
    """
    def _make_cl_row(label: str, cl_val: float, source_tag: str) -> dict:
        conv = convert_any_input(cl_val, "mg/L (氯化物 Cl⁻)", 20.0)
        d = classify_saltwater_intrusion(cl_val, cl_threshold, 0.0, tide_phase)
        score_txt = f"{d['score']}/100" if d["score"] is not None else "待複核"
        return {
            "監測項目": label,
            "公告／實測數值": f"{cl_val:.1f}",
            "單位": "mg/L (Cl⁻)",
            "等效鹽度 (PSU)": f"{conv['psu']:.3f}",
            "EC25 (mS/cm)": f"{conv['ec25_ms_cm']:.3f}",
            "參考限值／標準": f"≤ {cl_threshold:.0f} mg/L（注意線 {cl_threshold*0.6:.0f}）",
            "風險等級（與 Tab 1 同公式）": f"{d['icon']} {d['short']}（{score_txt}）",
            "資料狀態／來源": source_tag,
        }

    if isinstance(macao_res, dict) and macao_res.get("ok"):
        lo, hi = float(macao_res["low"]), float(macao_res["high"])
        mid = round(0.5 * (lo + hi), 1)
        src = f"即時公告（{macao_res['fetched_at']}）"
        rows = [
            _make_cl_row("供澳原水鹹度｜當日低值", lo, src),
            _make_cl_row("供澳原水鹹度｜中位代表值（統一基準）", mid, src),
            _make_cl_row("供澳原水鹹度｜當日高值（保守口徑）", hi, src),
        ]
        badge = f"🟢 即時官方公告表格：{macao_res['excerpt']}（擷取時間：{macao_res['fetched_at']}）"
        return pd.DataFrame(rows, columns=REPORT_COLUMNS), badge, "live"

    if isinstance(hist_df, pd.DataFrame) and not hist_df.empty:
        last = hist_df.iloc[-1]
        lo, hi, mid = float(last["low_mg_l"]), float(last["high_mg_l"]), float(last["mid_mg_l"])
        src = f"歷史存檔（{last['fetched_at']}）"
        rows = [
            _make_cl_row("供澳原水鹹度｜最近低值", lo, src),
            _make_cl_row("供澳原水鹹度｜中位代表值（統一基準）", mid, src),
            _make_cl_row("供澳原水鹹度｜最近高值（保守口徑）", hi, src),
        ]
        badge = f"顯示最近一次成功擷取之原水報告表格（擷取時間：{last['fetched_at']}）"
        return pd.DataFrame(rows, columns=REPORT_COLUMNS), badge, "history"

    src_demo = "離線參考範例（非即時官網數據）"
    rows = [
        _make_cl_row("供澳原水鹹度｜離線低值參考", 80.0, src_demo),
        _make_cl_row("供澳原水鹹度｜離線中位代表值", 145.0, src_demo),
        _make_cl_row("供澳原水鹹度｜離線高值參考", 210.0, src_demo),
    ]
    badge = "📋 已顯示標準原水報告表格（離線參考範例 80 / 145 / 210 mg/L，非即時官網數據；連線後按「更新全部官方報告」即可自動覆蓋）"
    return pd.DataFrame(rows, columns=REPORT_COLUMNS), badge, "offline"


def build_unified_daily_wq_table(
    mw_res: dict | None,
    wq_hist_df: pd.DataFrame,
    cl_threshold: float,
    tide_phase: str = "平潮／未知",
) -> tuple[pd.DataFrame, str, str, dict | None]:
    """
    永遠產生與「供澳原水鹹度報告表格」完全同格式（REPORT_COLUMNS）的「澳門自來水每日水質報告表格」。
    優先序：1. 本次自動即時抓取 -> 2. 本機歷史存檔 CSV -> 3. 標準離線參考範例（誠實標註非即時）。
    回傳：(wq_df, badge_text, kind, cl_candidate)
    """
    def _records_to_df(records: list[dict], source_tag: str, is_demo: bool) -> tuple[pd.DataFrame, dict | None]:
        rows = []
        cl_cand = None
        for r in records:
            base_name = str(r.get("item_name", "")).strip()
            plant = str(r.get("plant", "")).strip()
            disp_name = f"{base_name}｜{plant}" if plant else base_name
            val_str = str(r.get("value_str", "")).strip()
            unit_str = str(r.get("unit", "")).strip()
            limit_str = str(r.get("limit_str", "")).strip()
            ev = _evaluate_wq_row(
                item_name=base_name,
                val_str=val_str,
                unit_str=unit_str,
                limit_str=limit_str,
                cl_threshold=cl_threshold,
                tide_phase=tide_phase,
                is_demo=is_demo,
            )
            if ev["cl_mg_l"] is not None and cl_cand is None:
                cl_cand = {"cl_mg_l": ev["cl_mg_l"], "label": disp_name}
            rows.append({
                "監測項目": disp_name,
                "公告／實測數值": val_str,
                "單位": unit_str or "—",
                "等效鹽度 (PSU)": ev["psu_str"],
                "EC25 (mS/cm)": ev["ec25_str"],
                "參考限值／標準": ev["limit_display"],
                "風險等級（與 Tab 1 同公式）": ev["status_str"],
                "資料狀態／來源": source_tag,
            })
        return pd.DataFrame(rows, columns=REPORT_COLUMNS), cl_cand

    # 1) 本次自動即時抓取成功
    if isinstance(mw_res, dict) and mw_res.get("ok") and mw_res.get("records"):
        r_date = mw_res.get("report_date") or mw_res.get("fetched_at", "")
        src = f"即時報告（{r_date}）"
        df_out, cl_cand = _records_to_df(mw_res["records"], src, is_demo=False)
        badge = f"🟢 即時每日水質報告表格：{mw_res.get('note', '')}（報告日期：{r_date}）"
        return df_out, badge, "live", cl_cand

    # 2) 本機／session 歷史存檔
    if isinstance(wq_hist_df, pd.DataFrame) and not wq_hist_df.empty:
        latest_date = str(wq_hist_df["report_date"].iloc[-1])
        latest_rows = wq_hist_df[wq_hist_df["report_date"].astype(str) == latest_date]
        fetched_at = str(latest_rows["fetched_at"].iloc[-1])
        recs = latest_rows.to_dict(orient="records")
        src = f"歷史存檔（{latest_date}）"
        df_out, cl_cand = _records_to_df(recs, src, is_demo=False)
        badge = f"顯示最近一次自動存檔之每日水質報告表格（報告日期：{latest_date}｜擷取時間：{fetched_at}）"
        return df_out, badge, "history", cl_cand

    # 3) 標準離線參考範例（非即時官網數據，與原水報告表格完全一致）
    demo_recs = make_offline_wq_demo_records(cl_threshold=cl_threshold)
    src_demo = "離線參考範例（非即時官網數據）"
    df_out, cl_cand = _records_to_df(demo_recs, src_demo, is_demo=True)
    badge = "📋 已顯示標準每日水質報告表格（目前採離線參考範例，非即時官網數據；連線官網後自動覆蓋更新）"
    return df_out, badge, "offline", cl_cand


@st.cache_data(ttl=60, show_spinner=False)
def fetch_cloud_csv(url: str) -> dict:
    clean_url = url.strip()
    parsed = urlparse(clean_url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "error": "請輸入有效的 http:// 或 https:// 公開 CSV 網址。"}
    try:
        resp = requests.get(clean_url, timeout=8, headers={"User-Agent": "BoZhiFu-WebApp/3.1"})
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
# 雙能源動態功耗計算與 30 天混合天氣模擬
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
# Session State 初始化與按鈕回呼
# ---------------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "cl_threshold": DEFAULT_CL_LIMIT,
        "input_unit": "mg/L (氯化物 Cl⁻)",
        "active_tide_phase": "平潮／未知",
        "editor_version": 0,
        "table_source_label": "內建預設時序範例（可直接修改）",
        "table_focus_mode": FOCUS_OPTIONS[0],
        "range_snapshot_sig": None,
        "cloud_wl_map": None,
        "horizon_h": 3,
        "fallback_interval_min": 15,
        "enable_spike_guard": True,
        "allow_ssl_fallback": False,
        "auto_official_init_done": False,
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


def _run_official_refresh(target: str = "all", timeout_pair: tuple[int, int] = (10, 20), clear_cache: bool = True) -> None:
    allow_ssl = bool(st.session_state.get("allow_ssl_fallback", False))
    if target in ("all", "raw"):
        if clear_cache:
            fetch_macao_raw_water_salinity.clear()
        m_res = fetch_macao_raw_water_salinity(allow_ssl_fallback=allow_ssl, timeout_pair=timeout_pair)
        st.session_state["tab2_macao_result"] = m_res
        if m_res.get("ok"):
            _record_official_snapshot(m_res["low"], m_res["high"], m_res["fetched_at"], m_res["excerpt"])
    if target in ("all", "wq"):
        if clear_cache:
            fetch_macao_water_daily_report.clear()
        mw_res = fetch_macao_water_daily_report(allow_ssl_fallback=allow_ssl, timeout_pair=timeout_pair)
        st.session_state["tab2_mw_result"] = mw_res
        if mw_res.get("ok") and mw_res.get("records"):
            _record_wq_snapshot(mw_res["records"], mw_res.get("report_date", ""), mw_res["fetched_at"], mw_res.get("method", ""))


def _cb_load_official_data(force_refresh: bool = True) -> None:
    if force_refresh:
        fetch_macao_raw_water_salinity.clear()
    macao = fetch_macao_raw_water_salinity(
        allow_ssl_fallback=bool(st.session_state.get("allow_ssl_fallback", False)),
        timeout_pair=(10, 20),
    )
    st.session_state["tab2_macao_result"] = macao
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
            banner=(
                f"已即時抓取澳門海事及水務局原水鹹度公告：{macao['excerpt']}（已填入表格）。"
                "系統已採統一基準：同時標示低值、中位代表值與當日高值風險，與自訂數據共用同一套門檻尺規。"
            ),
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


def _cb_apply_wq_cl_from_tab2(cl_val: float, label: str, source_tag: str) -> None:
    rows = [
        {"時間／測點": f"每日水質報告・{label}", "實測數值": float(cl_val), "水溫 (°C)": 20.0, "距河口距離 (km, 選填)": np.nan}
    ]
    _set_table_state(
        pd.DataFrame(rows, columns=TABLE_COLUMNS),
        f"澳門自來水每日水質報告：{source_tag}",
        unit="mg/L (氯化物 Cl⁻)",
        is_range_snapshot=False,
        banner=f"已由 Tab 2 帶入水質報告「{label}」({float(cl_val):.1f} mg/L) 至 Tab 1 表格。",
        kind="success",
    )


def _cb_apply_cloud_to_tab1() -> None:
    parsed = st.session_state.get("cloud_parsed_df")
    if parsed is None or parsed.empty:
        return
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

# 首次啟動自動嘗試擷取官方原水與每日水質報告（短逾時，避免離線環境卡頓）
if not st.session_state.get("auto_official_init_done", False):
    _run_official_refresh(target="all", timeout_pair=(4, 6), clear_cache=False)
    st.session_state["auto_official_init_done"] = True

# ---------------------------------------------------------------------------
# 側邊欄（精簡＋白話說明「鹹潮警戒標準設定」）
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ 鹹潮警戒標準設定")
    st.caption("全站 3 個分頁統一套用同一組門檻與分級公式；調整後即時同步重算。")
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
          🔴 <b>危險（嚴重）</b>：≥ {cl_threshold*2:.0f} mg/L（風險 85–100）<br>
          🟣 <b>待複核（突變）</b>：單步劇烈跳變暫緩評分
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.button("↺ 恢復預設標準 (250 mg/L)", on_click=_cb_reset_threshold, **_stretch_kwargs(st.button))

    st.divider()
    with st.expander("🔗 官方公開數據來源（參考連結）", expanded=False):
        st.markdown(
            f"""
- [澳門海事局｜供澳原水鹹度]({MACAO_MARINE_URL})
- [澳門海事局｜實況潮汐圖](https://m.marine.gov.mo/seawayScheduled/Tide/PredictedActual.aspx)
- [澳門自來水｜每日水質報告]({MACAO_WATER_REPORT_URL})
            """
        )
    st.info("📌 **系統責任邊界**：本平台僅供水質監測與提醒人員複核，不自動執行停水、閘門或消毒控制。")


# ---------------------------------------------------------------------------
# 主頁標題
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
      <h2 style="margin:0;color:#0F172A;">🌊 波智浮｜澳門水質監測與鹹潮預測平台</h2>
      <div style="color:#475569;font-size:0.90rem;margin-top:3px;">
        全站統一門檻與評分公式（健康指數 = 100 − 風險指數），以表格輸入整合即時診斷、未來 1–6 小時趨勢預測、自動官方原水與水質報告表格及 LoRaWAN 雲端串接
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs([
    "🎯 1. 鹹潮即時診斷與未來預測（核心）",
    "📡 2. 官方水質報告與硬體雲端串接",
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
            "頂部指數評分口徑（自訂與官方統一）",
            FOCUS_OPTIONS,
            key="table_focus_mode",
        )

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
            if has_raw_lbl:
                explicit_na_cnt += 1
                series_rows.append({"raw_label": raw_lbl, "label": label, "cl_mg_l": np.nan})
            continue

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
                "啟用單步異常跳變保護（紫燈待複核防誤判）",
                key="enable_spike_guard",
            )

    if not evaluated_rows:
        with top_status_container:
            st.info("目前表格尚無有效數值，請於表格至少填入 1 筆實測讀數，或點擊右側「用官方資料測試」。")
    else:
        range_sig = st.session_state.get("range_snapshot_sig")
        is_range_snapshot = bool(range_sig) and (_df_signature(edited_df) == range_sig) and len(evaluated_rows) >= 2
        if range_sig and not is_range_snapshot:
            st.session_state["range_snapshot_sig"] = None

        df_ts, used_parsed_time, time_note = build_timeseries_from_table_rows(
            series_rows=series_rows,
            fallback_interval_min=fallback_interval_min,
            cloud_wl_map=st.session_state.get("cloud_wl_map"),
        )

        is_last_spike = False
        if enable_spike_guard and (not is_range_snapshot) and len(evaluated_rows) >= 2:
            prev_cl = float(evaluated_rows[-2]["實測氯化物 Cl⁻ (mg/L)"])
            last_cl = float(evaluated_rows[-1]["實測氯化物 Cl⁻ (mg/L)"])
            jump = abs(last_cl - prev_cl)
            if jump >= max(cl_threshold * 1.5, 300.0) and (jump / max(prev_cl, 20.0)) >= 3.0:
                is_last_spike = True

        fc = None
        trend_for_last = 0.0
        if (not is_range_snapshot) and (not is_last_spike):
            fc = forecast_salinity_series(df_ts, horizon_hours=horizon_h)
            trend_for_last = float(fc["trend_per_h"])

        scored_rows = []
        for i, er in enumerate(evaluated_rows):
            is_latest = (i == len(evaluated_rows) - 1) and (not is_range_snapshot)
            diag_i = classify_saltwater_intrusion(
                cl_mg_l=er["實測氯化物 Cl⁻ (mg/L)"],
                cl_limit=cl_threshold,
                trend_cl_per_h=trend_for_last if is_latest else 0.0,
                tide_phase=tide_in,
                is_spike=(is_last_spike and is_latest),
            )
            scored_rows.append({**er, "diag": diag_i})

        range_breakdown_html = ""
        basis_note = ""

        if is_range_snapshot:
            cl_vals_all = [float(r["實測氯化物 Cl⁻ (mg/L)"]) for r in evaluated_rows]
            lo_cl, hi_cl = min(cl_vals_all), max(cl_vals_all)
            mid_cl = round(0.5 * (lo_cl + hi_cl), 1)
            mid_conv = convert_any_input(mid_cl, "mg/L (氯化物 Cl⁻)", 20.0)
            lo_diag = classify_saltwater_intrusion(lo_cl, cl_threshold, 0.0, tide_in)
            mid_diag = classify_saltwater_intrusion(mid_cl, cl_threshold, 0.0, tide_in)
            hi_diag = classify_saltwater_intrusion(hi_cl, cl_threshold, 0.0, tide_in)

            mid_item = {
                "時間／測點": "官方當日區間・中位代表值",
                "raw_label": "mid",
                "輸入數值": mid_cl,
                "水溫 (°C)": 20.0,
                "距河口距離 (km)": None,
                "實測氯化物 Cl⁻ (mg/L)": mid_cl,
                "實用鹽度 (PSU)": mid_conv["psu"],
                "EC25 (mS/cm)": mid_conv["ec25_ms_cm"],
                "below_pss78_limit": mid_conv["below_pss78_limit"],
                "diag": mid_diag,
            }
            range_breakdown_html = (
                f"<strong>官方當日區間全貌：</strong>"
                f"低值 {lo_cl:.1f} mg/L（{lo_diag['icon']} {lo_diag['short']}）｜ "
                f"中位 {mid_cl:.1f} mg/L（{mid_diag['icon']} {mid_diag['short']}）｜ "
                f"高值 {hi_cl:.1f} mg/L（{hi_diag['icon']} {hi_diag['short']}）"
            )
            if hi_diag["level_code"] > mid_diag["level_code"] and focus_mode.startswith("統一基準"):
                range_breakdown_html += f"　·　<em>提醒：當日峰值達 {hi_cl:.1f} mg/L（{hi_diag['icon']} {hi_diag['short']}），高潮時段請留意</em>"

            if focus_mode.startswith("統一基準"):
                focus_item = mid_item
                basis_note = "統一基準（官方「低值–高值」區間取中位代表值評分，避免誤把全日峰值當成當下即時值）"
            elif focus_mode.startswith("保守口徑"):
                focus_item = max(
                    scored_rows,
                    key=lambda x: (
                        x["diag"]["score"] if x["diag"]["score"] is not None else -1,
                        x["實測氯化物 Cl⁻ (mg/L)"],
                    ),
                )
                basis_note = "保守口徑（自訂與官方資料一律取最高風險／當日高值評分）"
            else:
                focus_item = scored_rows[-1]
                basis_note = "表格最後一列（目前最後一列為官方當日高值）"
        else:
            mid_item = None
            if focus_mode.startswith("保守口徑"):
                focus_item = max(
                    scored_rows,
                    key=lambda x: (
                        x["diag"]["score"] if x["diag"]["score"] is not None else -1,
                        x["實測氯化物 Cl⁻ (mg/L)"],
                    ),
                )
                basis_note = "保守口徑（自訂與官方資料一律取最高風險那一筆評分）"
            elif focus_mode.startswith("統一基準"):
                focus_item = scored_rows[-1]
                basis_note = "統一基準（連續時序取最新一筆實測值評分，與官方中位代表值共用同一套門檻尺規）"
            else:
                focus_item = scored_rows[-1]
                basis_note = "表格最後一列"

        extra_warn = None
        if explicit_na_cnt > 0:
            extra_warn = f"表格中有 {explicit_na_cnt} 列含標籤但缺漏數值，已於評分時略過。"
        elif is_range_snapshot:
            extra_warn = "目前為官方當日低值–高值區間快照：已採統一基準並同步列出低／中／高值狀態，下方亦已啟用「官方區間情境推估」。"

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
            basis_note=basis_note,
            range_breakdown_html=range_breakdown_html,
            extra_warning=extra_warn,
        )

        st.markdown("#### 📋 換算與風險分級明細")
        disp_source = scored_rows
        if is_range_snapshot and mid_item is not None:
            disp_source = sorted(scored_rows + [mid_item], key=lambda x: x["實測氯化物 Cl⁻ (mg/L)"])

        disp_records = []
        for item in disp_source:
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
            st.warning("最新一筆觸發單步跳變保護（紫燈待複核），已暫停預測。若確認數值真實，可於上方「進階時序與突變檢查設定」關閉保護。")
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
# TAB 2: 官方原水報告表格 ＋ 每日水質報告表格（全自動、免手動輸入）＋ 硬體雲端串接
# ===========================================================================
with tab2:
    st.markdown("### 📡 澳門官方水質報告表格與硬體雲端串接")
    st.caption(
        "「供澳原水鹹度」與「澳門自來水每日水質報告」均採全自動抓取、同格式統一表格呈現（與 Tab 1 共用相同門檻與燈號公式），無須手動整理；"
        "匯入連續硬體 CSV 達 60 筆以上時，Tab 1 會自動升級為 Random Forest 預測。"
    )

    st.markdown("#### 1. 供澳原水與自來水水質報告（全自動網頁表格檢視）")

    btn_c1, btn_c2, btn_c3 = st.columns([1.35, 1.3, 1.35])
    with btn_c1:
        if st.button("🔄 更新全部官方報告表格", key="btn_fetch_all_tab2", type="primary", **_stretch_kwargs(st.button)):
            with st.spinner("正在自動擷取澳門海事局與澳門自來水報告⋯"):
                _run_official_refresh(target="all", timeout_pair=(10, 20), clear_cache=True)
    with btn_c2:
        if st.button("🔄 更新原水鹹度表", key="btn_fetch_macao_tab2", **_stretch_kwargs(st.button)):
            with st.spinner("正在更新供澳原水鹹度公告⋯"):
                _run_official_refresh(target="raw", timeout_pair=(10, 20), clear_cache=True)
    with btn_c3:
        if st.button("🔄 更新每日水質報告表", key="btn_fetch_mw_tab2", **_stretch_kwargs(st.button)):
            with st.spinner("正在自動解析澳門自來水每日水質報告⋯"):
                _run_official_refresh(target="wq", timeout_pair=(10, 20), clear_cache=True)

    st.checkbox("連線憑證異常時嘗試略過 SSL 驗證（學校／內網環境備援）", key="allow_ssl_fallback")

    macao_res = st.session_state.get("tab2_macao_result")
    mw_res = st.session_state.get("tab2_mw_result")
    hist_df_now = _load_official_history()
    wq_hist_df_now = _load_wq_history()
    active_tide = st.session_state.get("active_tide_phase", "平潮／未知")

    # ---- 1A. 供澳原水鹹度報告表格 ----
    st.markdown("##### 🌊 供澳原水鹹度報告表格（澳門海事及水務局）")
    report_df, report_badge, report_kind = build_unified_water_report_table(
        macao_res=macao_res,
        hist_df=hist_df_now,
        cl_threshold=cl_threshold,
        tide_phase=active_tide,
    )
    if report_kind == "live":
        st.success(report_badge)
    else:
        st.info(report_badge)

    if isinstance(macao_res, dict) and not macao_res.get("ok"):
        st.caption(f"原水連線備註：{macao_res.get('error', '')}（表格已自動顯示可用存檔或離線參考範例）")

    st.dataframe(report_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    act_c1, act_c2 = st.columns([1.4, 1.4])
    with act_c1:
        if isinstance(macao_res, dict) and macao_res.get("ok"):
            st.button(
                "➡️ 帶入此原水公告至 Tab 1 診斷與預測",
                type="primary",
                on_click=_cb_apply_macao_from_tab2,
                args=(macao_res,),
                key="btn_apply_macao_tab2",
                **_stretch_kwargs(st.button),
            )
        elif not hist_df_now.empty:
            last_h = hist_df_now.iloc[-1]
            hist_pack = {
                "ok": True,
                "low": float(last_h["low_mg_l"]),
                "high": float(last_h["high_mg_l"]),
                "excerpt": str(last_h["excerpt"]),
                "fetched_at": str(last_h["fetched_at"]),
            }
            st.button(
                "➡️ 帶入最近歷史原水公告至 Tab 1 診斷",
                on_click=_cb_apply_macao_from_tab2,
                args=(hist_pack,),
                key="btn_apply_hist_latest_tab2",
                **_stretch_kwargs(st.button),
            )
    with act_c2:
        st.download_button(
            "⬇️ 下載原水報告表格 CSV",
            data=report_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="bozhifu_raw_water_report.csv",
            mime="text/csv",
            key="dl_tab2_report_csv",
            **_stretch_kwargs(st.download_button),
        )

    if isinstance(macao_res, dict) and macao_res.get("tables"):
        with st.expander(f"🗂️ 檢視海事局網頁擷取之原始表格（共 {len(macao_res['tables'])} 張）", expanded=False):
            for t_idx, t_df in enumerate(macao_res["tables"], start=1):
                st.caption(f"海事局原始表格 {t_idx}")
                st.dataframe(t_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    st.divider()

    # ---- 1B. 澳門自來水｜每日水質報告表格（與原水完全同格式、全自動呈現） ----
    st.markdown("##### 💧 澳門自來水｜每日水質報告表格（與原水同格式自動顯示）")
    wq_df, wq_badge, wq_kind, wq_cl_cand = build_unified_daily_wq_table(
        mw_res=mw_res,
        wq_hist_df=wq_hist_df_now,
        cl_threshold=cl_threshold,
        tide_phase=active_tide,
    )
    if wq_kind == "live":
        st.success(wq_badge)
    else:
        st.info(wq_badge)

    if isinstance(mw_res, dict) and not mw_res.get("ok"):
        st.caption(f"水質報告連線備註：{mw_res.get('note', '')}")
    if isinstance(mw_res, dict) and mw_res.get("pdf_url"):
        st.caption(f"官方偵測到報告 PDF 連結：[{mw_res['pdf_url']}]({mw_res['pdf_url']})")

    st.dataframe(wq_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    wact_c1, wact_c2 = st.columns([1.4, 1.4])
    with wact_c1:
        if wq_cl_cand is not None:
            src_tag = (
                "即時每日報告"
                if wq_kind == "live"
                else ("歷史存檔報告" if wq_kind == "history" else "離線參考範例")
            )
            st.button(
                f"➡️ 帶入報告「{wq_cl_cand['label']}」({wq_cl_cand['cl_mg_l']:.1f} mg/L) 至 Tab 1 診斷",
                on_click=_cb_apply_wq_cl_from_tab2,
                args=(wq_cl_cand["cl_mg_l"], wq_cl_cand["label"], src_tag),
                key="btn_apply_wq_cl_tab2",
                **_stretch_kwargs(st.button),
            )
    with wact_c2:
        st.download_button(
            "⬇️ 下載每日水質報告表格 CSV",
            data=wq_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="bozhifu_daily_water_quality_report.csv",
            mime="text/csv",
            key="dl_tab2_wq_report_csv",
            **_stretch_kwargs(st.download_button),
        )

    if isinstance(mw_res, dict) and mw_res.get("tables"):
        with st.expander(f"🗂️ 檢視澳門自來水官網原始各水廠明細表（共 {len(mw_res['tables'])} 張）", expanded=False):
            for t_idx, t_df in enumerate(mw_res["tables"], start=1):
                st.caption(f"自來水原始明細表 {t_idx}（擷取時間：{mw_res['fetched_at']}）")
                st.dataframe(t_df, hide_index=True, **_stretch_kwargs(st.dataframe))

    # ---- 1C. 歷史自動存檔紀錄表 ----
    if (not hist_df_now.empty) or (not wq_hist_df_now.empty):
        st.markdown("##### 📚 歷史自動存檔紀錄表")
        htab_names = []
        if not hist_df_now.empty:
            htab_names.append("🌊 原水鹹度歷史")
        if not wq_hist_df_now.empty:
            htab_names.append("💧 每日水質報告歷史")
        htabs = st.tabs(htab_names)
        t_pos = 0
        if not hist_df_now.empty:
            with htabs[t_pos]:
                h_disp = hist_df_now.copy()
                h_disp["中位風險（統一基準）"] = [
                    f"{classify_saltwater_intrusion(float(v), cl_threshold, 0.0, '平潮／未知')['icon']} "
                    f"{classify_saltwater_intrusion(float(v), cl_threshold, 0.0, '平潮／未知')['short']}"
                    for v in h_disp["mid_mg_l"]
                ]
                h_disp["高值風險（保守口徑）"] = [
                    f"{classify_saltwater_intrusion(float(v), cl_threshold, 0.0, '平潮／未知')['icon']} "
                    f"{classify_saltwater_intrusion(float(v), cl_threshold, 0.0, '平潮／未知')['short']}"
                    for v in h_disp["high_mg_l"]
                ]
                h_disp = h_disp.rename(
                    columns={
                        "fetched_at": "擷取時間",
                        "low_mg_l": "低值 (mg/L)",
                        "high_mg_l": "高值 (mg/L)",
                        "mid_mg_l": "中位 (mg/L)",
                        "excerpt": "公告原文摘要",
                    }
                )
                st.dataframe(h_disp, hide_index=True, **_stretch_kwargs(st.dataframe))
            t_pos += 1
        if not wq_hist_df_now.empty:
            with htabs[t_pos]:
                wh_disp = wq_hist_df_now.rename(
                    columns={
                        "fetched_at": "擷取時間",
                        "report_date": "報告日期",
                        "item_name": "監測項目",
                        "value_str": "數值",
                        "unit": "單位",
                        "limit_str": "參考限值／標準",
                        "plant": "水廠",
                        "method_note": "擷取來源",
                    }
                )
                st.dataframe(wh_disp, hide_index=True, **_stretch_kwargs(st.dataframe))

    st.divider()
    st.markdown("#### 2. 雲端硬體 CSV URL（ThingSpeak / LoRaWAN / 公開連結）或本地檔案上傳")
    src_mode = st.radio(
        "選擇硬體時序匯入方式",
        ["公開 CSV URL（Cloud / ThingSpeak）", "上傳本地 CSV 檔案"],
        horizontal=True,
        key="tab2_csv_mode",
    )

    raw_loaded_df = None
    if src_mode.startswith("公開"):
        cloud_url = st.text_input(
            "公開 CSV 網址（http:// 或 https://，檔案上限 5 MB）",
            placeholder="https://api.thingspeak.com/channels/XXXX/feeds.csv?results=144",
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
