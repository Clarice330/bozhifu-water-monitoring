"""
app-v5.py
「波智浮」監測與雙能源評估系統（單一檔案整合版）

特點：
  - 讀取香港天文台（HKO）與香港海事處公開實時潮汐 CSV，自動合併歷史檔 data/tide_history.csv。
  - 讀取澳門海事及水務局供澳原水鹹度公告頁文字（保留原文核對）；第 2 分頁自動連線香港環保署最新年份海水／河溪水質 CSV 及澳門 data.gov.mo 水質 API，進行多站點實測佈點評估。
  - 保留 UNESCO PSS-78 鹽度換算、EC25 溫度補償、氯離子估算與感測器實測校準誤差評估（RMSE / MAE / Bias / R²）。
  - 雙能源自給自足評估支援 HKO 即時太陽輻射快照（參考端點）與實測輻射／波能數據 CSV 積分計算。
  - 新增第 5 分頁「AI 預測與警示提示」：直接向官方網站下載潮汐實測、天文潮預測（HHOT/HLT）、天氣警告與 9 日預報、太陽輻射及澳門原水鹹度／水質資料，執行殘差融合潮位預測、Holt 阻尼鹹度趨勢預測與綜合風險分級提示。

執行方式：
  1. 安裝套件：
       pip install numpy pandas streamlit requests altair
  2. 啟動網頁：
       streamlit run app-v5.py
  3. 命令列檢查核心公式與連線狀態：
       python app-v5.py --cli
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import io
import json
import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np
import pandas as pd

# ==================================================================
# 一、官方公開資料端點設定（僅列已核實公開連結；若官網調整可於介面改填）
# ==================================================================
HKO_TIDE_CSV_URL = "https://data.weather.gov.hk/weatherAPI/hko_data/tide/ALL_tc.csv"
MD_TIDE_CSV_URL = "https://tide1.hydro.gov.hk/hotide/OpenData/All_tc.csv"
HKO_SOLAR_CSV_URL = "https://data.weather.gov.hk/weatherAPI/hko_data/regional-weather/latest_1min_solar.csv"

MO_SALINITY_PAGE_URL = "https://www.marine.gov.mo/subpage.aspx?a_id=1706254888"
MO_TIDE_CHART_URL = "https://m.marine.gov.mo/seawayScheduled/Tide/PredictedActual.aspx"
MO_WATER_REPORT_URL = "https://www.macaowater.com/about-macao-water/daily-water-quality-report"
MO_DATA_GOV_WQ_URL = "https://data.gov.mo/detail?id=ca5ab966-6195-4b67-beff-a66d7436b0be"
MO_DATA_GOV_WX_URL = "https://data.gov.mo/detail?id=cdcd9dc6-d08c-4783-ae68-d3598a9b9945"
HK_EPD_WQ_URL = "https://data.gov.hk/tc-data/dataset/hk-epd-marineteam-marine-water-quality-historical-data-tc"
HK_EPD_RIVER_WQ_URL = "https://data.gov.hk/tc-data/dataset/hk-epd-riverteam-river-water-quality-historical-data-tc"
HK_EPD_MARINE_API_URL = "https://data.gov.hk/tc-data/api/3/action/package_show?id=hk-epd-marineteam-marine-water-quality-historical-data-tc"
HK_EPD_MARINE_CSV_TPL = "https://cd.epic.epd.gov.hk/marinepsi/tc/marinehistorical/marine-historical-{year}-tc.csv"
HK_EPD_RIVER_API_URL = "https://data.gov.hk/tc-data/api/3/action/package_show?id=hk-epd-riverteam-river-water-quality-historical-data-tc"
HK_EPD_RIVER_CSV_TPL = "https://cd.epic.epd.gov.hk/riverpsi/tc/riverhistorical/river-historical-{year}-tc.csv"

LOCAL_TIDE_HISTORY_PATH = os.path.join("data", "tide_history.csv")
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; BozhifuRealDataDashboard/1.0)"
}


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """相容 NumPy 1.x 與 NumPy 2.x 的梯形積分。"""
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(y, x))


# ==================================================================
# 二、UNESCO PSS-78 (P = 0 dbar) 鹽度換算、EC25 補償與校準誤差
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
    低鹽河口實測請搭配 KCl 標準液及已校準儀器標定修正。
    """
    if not np.isfinite(ec_ms_cm) or not np.isfinite(temp_c) or ec_ms_cm <= 0.0:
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
    """常見標準液／參考點換算表 (25°C)。"""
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


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """計算感測器／參考儀器實測對比誤差指標。"""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[mask], yp[mask]
    if len(yt) == 0:
        return {"n": 0, "RMSE": float("nan"), "MAE": float("nan"), "Bias": float("nan"), "R2": float("nan")}
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    return {"n": int(len(yt)), "RMSE": rmse, "MAE": mae, "Bias": bias, "R2": r2}


# ==================================================================
# 三、通用編碼解碼、彈性欄位解析與官方實時抓取工具
# ==================================================================
def decode_http_bytes(content: bytes, declared_encoding: Optional[str] = None) -> str:
    """嘗試多種常見繁體中文／UTF-8 編碼，避免 BOM 或 Big5 亂碼。"""
    candidates = ["utf-8-sig"]
    if declared_encoding:
        candidates.append(declared_encoding)
    candidates.extend(["utf-8", "big5-hkscs", "big5", "cp950", "gb18030"])
    for enc in candidates:
        try:
            return content.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return content.decode("utf-8", errors="replace")


def read_csv_bytes(content: bytes, declared_encoding: Optional[str] = None) -> pd.DataFrame:
    text = decode_http_bytes(content, declared_encoding)
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).replace("\ufeff", "").strip() for c in df.columns]
    return df


def clean_numeric_series(s: pd.Series) -> pd.Series:
    """清除數值字串中的單位（如 m, 米, W/m², ***）並轉為 float。"""
    cleaned = (
        s.astype(str)
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace(r"(?i)\s*(m|米|cm|mg/l|psu|ms/cm|us/cm|w/m2|w/m²)\s*$", "", regex=True)
    )
    cleaned = cleaned.replace({"": np.nan, "-": np.nan, "--": np.nan, "---": np.nan, "***": np.nan, "N/A": np.nan, "n/a": np.nan, "nan": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def parse_flexible_datetime(df: pd.DataFrame, date_col: str, time_col: Optional[str] = None) -> pd.Series:
    """彈性解析日期時間：支援 YYYYMMDDHHMM、YYYYMMDD+HHMM、ISO 字串等。"""
    if time_col and time_col != date_col and time_col in df.columns:
        raw = df[date_col].astype(str).str.strip() + " " + df[time_col].astype(str).str.strip()
    else:
        raw = df[date_col].astype(str).str.strip()

    raw = raw.str.replace(r"\.0$", "", regex=True)

    dt = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    for fmt in ("%Y%m%d%H%M%S", "%Y%m%d%H%M", "%Y%m%d %H%M", "%Y%m%d %H:%M", "%Y%m%d %H:%M:%S"):
        mask = dt.isna()
        if not mask.any():
            break
        parsed = pd.to_datetime(raw[mask], format=fmt, errors="coerce")
        dt.loc[mask] = parsed

    mask = dt.isna()
    if mask.any():
        parsed = pd.to_datetime(raw[mask], errors="coerce")
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            parsed = parsed.dt.tz_convert("Asia/Macau").dt.tz_localize(None)
        elif parsed.dtype == object:
            parsed = pd.to_datetime(raw[mask], utc=True, errors="coerce")
            if isinstance(parsed.dtype, pd.DatetimeTZDtype):
                parsed = parsed.dt.tz_convert("Asia/Macau").dt.tz_localize(None)
        dt.loc[mask] = parsed.astype("datetime64[ns]")

    return dt


def detect_column(columns: List[str], keywords: List[str], exclude: Optional[List[str]] = None) -> Optional[str]:
    excl = [e.lower() for e in (exclude or [])]
    for kw in keywords:
        kl = kw.lower()
        for col in columns:
            cl = str(col).lower()
            if kl in cl and not any(ex in cl for ex in excl):
                return col
    return None


def fetch_url_bytes(url: str, timeout_s: int = 15) -> Tuple[bytes, Optional[str]]:
    import requests
    resp = requests.get(url, headers=HTTP_HEADERS, timeout=timeout_s)
    resp.raise_for_status()
    return resp.content, resp.encoding


def normalize_tide_df(
    raw_df: pd.DataFrame,
    source_label: str,
    station_col: Optional[str] = None,
    date_col: Optional[str] = None,
    time_col: Optional[str] = None,
    height_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    cols = list(raw_df.columns)
    st_col = station_col or detect_column(cols, ["潮汐站", "測站", "站名", "station", "location", "地區"])
    dt_col = date_col or detect_column(cols, ["日期時間", "觀測時間", "datetime", "date time", "日期", "date", "time", "時間"])
    tm_col = time_col
    if tm_col is None and dt_col and not any(k in dt_col.lower() for k in ["datetime", "時間", "time"]):
        tm_col = detect_column(cols, ["時間", "time"], exclude=["日期", "date"])
    h_col = height_col or detect_column(cols, ["高度", "潮高", "水位", "height", "tide", "level", "m)"])

    mapping = {"station": st_col, "date": dt_col, "time": tm_col, "height": h_col}
    if not st_col or not dt_col or not h_col:
        return pd.DataFrame(columns=["source", "station", "timestamp", "height_m"]), mapping

    out = pd.DataFrame({
        "source": source_label,
        "station": raw_df[st_col].astype(str).str.strip(),
        "timestamp": parse_flexible_datetime(raw_df, dt_col, tm_col),
        "height_m": clean_numeric_series(raw_df[h_col]),
    })
    out = out.dropna(subset=["station", "timestamp", "height_m"])
    out = out[out["station"] != ""].drop_duplicates(subset=["source", "station", "timestamp"], keep="last")
    out = out.sort_values(["source", "station", "timestamp"]).reset_index(drop=True)
    return out, mapping


def classify_tide_states(df: pd.DataFrame, rate_deadband_m_per_h: float = 0.04) -> pd.DataFrame:
    """
    對應《波智浮》4.2 節：依據相鄰真實水位變化速率識別漲退潮階段。
    若間隔過大 (>6 小時) 或僅單筆紀錄，標註為「待累積」。
    """
    if df.empty:
        return df.copy()
    parts = []
    for (_, _), grp in df.groupby(["source", "station"], sort=False):
        g = grp.sort_values("timestamp").copy()
        if len(g) < 2:
            g["rate_m_per_h"] = np.nan
            g["tide_state"] = "待累積（單點）"
            parts.append(g)
            continue

        dt_h = g["timestamp"].diff().dt.total_seconds() / 3600.0
        dh = g["height_m"].diff()
        rate = np.where((dt_h > 0) & (dt_h <= 6.0), dh / dt_h, np.nan)
        g["rate_m_per_h"] = rate

        h_mid = float(g["height_m"].median())
        states = []
        for r, h in zip(rate, g["height_m"]):
            if not np.isfinite(r):
                states.append("待累積（起始/斷層）")
            elif abs(r) < rate_deadband_m_per_h:
                states.append("高潮前後" if h >= h_mid else "低潮前後")
            elif r > 0:
                states.append("漲潮階段")
            else:
                states.append("退潮階段")
        g["tide_state"] = states
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


class _TextExtractor(HTMLParser):
    """純標準庫 HTML 純文字擷取器，避免額外安裝 BeautifulSoup。"""

    def __init__(self) -> None:
        super().__init__()
        self._skip = 0
        self._chunks: List[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in ("script", "style", "noscript"):
            self._skip += 1
        elif tag in ("br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4"):
            self._chunks.append("\n")
        elif tag in ("td", "th"):
            self._chunks.append(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript") and self._skip > 0:
            self._skip -= 1
        elif tag in ("p", "div", "tr", "li"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip == 0 and data.strip():
            self._chunks.append(data.strip() + " ")

    def get_lines(self) -> List[str]:
        raw = "".join(self._chunks)
        lines = []
        for line in raw.splitlines():
            clean = re.sub(r"\s+", " ", line).strip(" |")
            if clean:
                lines.append(clean)
        return lines


def extract_macau_salinity_info(html_text: str) -> Dict:
    """
    從澳門海事及水務局供澳原水鹹度公告頁提取文字與關鍵句。
    僅摘錄原文明確出現的數值與單位（mg/L 或 毫克/升）。
    """
    parser = _TextExtractor()
    parser.feed(html_text)
    lines = parser.get_lines()

    keywords = ["竹洲頭", "平崗", "廣昌", "磨刀門", "鹹度", "咸度", "原水", "毫克/升", "mg/L", "mg/l"]
    relevant_lines = [ln for ln in lines if any(k in ln for k in keywords)]

    joined = "\n".join(lines)
    date_matches = re.findall(r"\d{4}[年\-/]\d{1,2}[月\-/]\d{1,2}日?", joined)

    parsed_readings = []
    for station in ("竹洲頭", "平崗", "廣昌"):
        for ln in relevant_lines:
            if station in ln:
                m = re.search(rf"{station}[^0-9\n]{{0,24}}?(\d+(?:\.\d+)?)\s*(?:mg/L|mg/l|毫克/升)", ln)
                if m:
                    parsed_readings.append({
                        "取水站": station,
                        "摘錄數值 (mg/L)": float(m.group(1)),
                        "對應原文": ln[:180],
                    })
                    break

    return {
        "dates_found": list(dict.fromkeys(date_matches))[:5],
        "parsed_readings": pd.DataFrame(parsed_readings) if parsed_readings else pd.DataFrame(columns=["取水站", "摘錄數值 (mg/L)", "對應原文"]),
        "relevant_lines": relevant_lines[:35],
    }


def normalize_solar_df(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    cols = list(raw_df.columns)
    st_col = detect_column(cols, ["地區", "站", "location", "station", "automatic weather station"])
    dt_col = detect_column(cols, ["日期時間", "datetime", "date time", "日期", "date", "time", "時間"])
    tm_col = None
    if dt_col and not any(k in dt_col.lower() for k in ["datetime", "時間", "time"]):
        tm_col = detect_column(cols, ["時間", "time"], exclude=["日期", "date"])
    g_col = detect_column(cols, ["全域", "總太陽輻射", "global", "solar radiation"])
    d_col = detect_column(cols, ["直接", "direct"])
    f_col = detect_column(cols, ["散射", "diffuse"])
    mapping = {"station": st_col, "date": dt_col, "time": tm_col, "global_wm2": g_col, "direct_wm2": d_col, "diffuse_wm2": f_col}
    if not dt_col or not g_col:
        return pd.DataFrame(columns=["station", "timestamp", "global_wm2", "direct_wm2", "diffuse_wm2"]), mapping

    out = pd.DataFrame({
        "station": raw_df[st_col].astype(str).str.strip() if st_col else "未標註站點",
        "timestamp": parse_flexible_datetime(raw_df, dt_col, tm_col),
        "global_wm2": clean_numeric_series(raw_df[g_col]),
        "direct_wm2": clean_numeric_series(raw_df[d_col]) if d_col else np.nan,
        "diffuse_wm2": clean_numeric_series(raw_df[f_col]) if f_col else np.nan,
    })
    out = out.dropna(subset=["timestamp", "global_wm2"]).sort_values(["station", "timestamp"]).reset_index(drop=True)
    return out, mapping


def integrate_daily_psh(df: pd.DataFrame, time_col: str, wm2_col: str, max_gap_h: float = 2.0) -> pd.DataFrame:
    """以真實太陽輻射時間序列 (W/m²) 做梯形積分，換算真實每日等效日照時數 (PSH = kWh/m²/day)。"""
    work = pd.DataFrame({
        "timestamp": pd.to_datetime(df[time_col], errors="coerce"),
        "wm2": clean_numeric_series(df[wm2_col]),
    }).dropna().sort_values("timestamp")
    if len(work) < 2:
        return pd.DataFrame(columns=["date", "samples", "energy_Wh_m2", "psh_h", "coverage_h"])

    work["date"] = work["timestamp"].dt.date
    rows = []
    for d, grp in work.groupby("date"):
        if len(grp) < 2:
            continue
        t_h = (grp["timestamp"] - grp["timestamp"].iloc[0]).dt.total_seconds().to_numpy() / 3600.0
        w = grp["wm2"].to_numpy(dtype=float)
        dt = np.diff(t_h)
        valid = (dt > 0) & (dt <= max_gap_h)
        if not np.any(valid):
            continue
        wh_m2 = float(np.sum(0.5 * (w[:-1][valid] + w[1:][valid]) * dt[valid]))
        cov_h = float(np.sum(dt[valid]))
        rows.append({
            "date": str(d),
            "samples": int(len(grp)),
            "coverage_h": round(cov_h, 2),
            "energy_Wh_m2": round(wh_m2, 1),
            "psh_h": round(wh_m2 / 1000.0, 3),
        })
    return pd.DataFrame(rows)


# ==================================================================
# 四、多站點水質分析
# ==================================================================
def detect_wq_unit(col_name: str) -> str:
    """依據欄位名稱自動推斷水質指標單位。"""
    cl = str(col_name).lower()
    if any(k in cl for k in ["氯化物", "chloride", "cl-", "mg/l", "毫克/升", "鹹度", "咸度"]):
        return "mg/L (氯化物 Cl⁻)"
    if any(k in cl for k in ["µs", "μs", "us/cm", "微西門子"]):
        return "µS/cm (電導率 EC25)"
    if any(k in cl for k in ["ms/cm", "毫西門子", "電導率", "conductivity", "ec"]):
        return "mS/cm (電導率 EC25)"
    return "PSU (實用鹽度)"


def convert_to_psu(values: pd.Series, unit_type: str, default_temp_c: float = 25.0) -> pd.Series:
    nums = clean_numeric_series(values)
    if unit_type == "PSU (實用鹽度)":
        return nums
    if unit_type == "mg/L (氯化物 Cl⁻)":
        return nums.apply(lambda v: chloride_to_salinity_psu(v) if np.isfinite(v) else np.nan)
    if unit_type == "mS/cm (電導率 EC25)":
        return nums.apply(lambda v: pss78_salinity(v, default_temp_c) if np.isfinite(v) else np.nan)
    if unit_type == "µS/cm (電導率 EC25)":
        return nums.apply(lambda v: pss78_salinity(v / 1000.0, default_temp_c) if np.isfinite(v) else np.nan)
    return nums


def analyze_real_stations(
    df: pd.DataFrame,
    station_col: str,
    time_col: Optional[str],
    psu_col: str,
    cl_threshold_mg_l: float = 250.0,
) -> pd.DataFrame:
    """統計真實監測站點的鹽度範圍、擺幅、超標比例與閾值穿越次數。"""
    thresh_psu = chloride_to_salinity_psu(cl_threshold_mg_l)
    rows = []
    for st_name, grp in df.groupby(station_col):
        g = grp.copy()
        if time_col and time_col in g.columns:
            g = g.sort_values(time_col)
        s = g[psu_col].dropna().to_numpy(dtype=float)
        if len(s) == 0:
            continue
        exceed = s >= thresh_psu
        crossings = int(np.sum(np.diff(exceed.astype(int)) != 0)) if len(s) >= 2 else 0
        s_min, s_max = float(np.min(s)), float(np.max(s))
        rows.append({
            "站點名稱": str(st_name),
            "有效筆數": int(len(s)),
            "最低鹽度 (PSU)": round(s_min, 3),
            "最高鹽度 (PSU)": round(s_max, 3),
            "平均鹽度 (PSU)": round(float(np.mean(s)), 3),
            "實測擺幅 ΔS (PSU)": round(s_max - s_min, 3),
            "估算最高 Cl⁻ (mg/L)": round(salinity_to_chloride_mg_l(s_max), 1),
            "超標筆數": int(np.sum(exceed)),
            "超標比例 (%)": round(float(np.mean(exceed) * 100.0), 1),
            "閾值穿越次數": crossings,
        })
    res = pd.DataFrame(rows)
    if not res.empty:
        res = res.sort_values(["實測擺幅 ΔS (PSU)", "閾值穿越次數"], ascending=False).reset_index(drop=True)
    return res


# ==================================================================
# 五、雙能源確定性電力收支評估（結合實測波能與實測／氣象日照）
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
    solar_w: float,
    peak_sun_h: float,
    solar_derating: float,
    wave_avg_mw: float,
    wave_eff: float,
    batt_v: float,
    batt_ah: float,
    batt_usable_frac: float,
    sleep_mw: float,
    sample_interval_min: int,
    sensor_power_mw: float,
    sensor_on_s: float,
    sensor_always_on: bool,
    comm_mode: str,
    upload_mode: str,
    conv_eff: float = 0.80,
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
    load_gross_wh = ((sleep_mwh + sensor_mwh + comm_mwh) / max(conv_eff, 0.1)) / 1000.0

    solar_wh = solar_w * peak_sun_h * solar_derating
    wave_wh = (wave_avg_mw / 1000.0) * 24.0 * wave_eff
    batt_total_wh = batt_v * batt_ah
    batt_usable_wh = batt_total_wh * batt_usable_frac
    autonomy_days = batt_usable_wh / load_gross_wh if load_gross_wh > 0 else float("inf")

    return {
        "comm_mode": comm_mode,
        "upload_mode": upload_mode,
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
    }


def replay_real_soc(
    daily_psh_df: pd.DataFrame,
    solar_w: float,
    solar_derating: float,
    wave_avg_mw: float,
    wave_eff: float,
    load_gross_wh: float,
    batt_total_wh: float,
    init_soc_pct: float = 80.0,
) -> pd.DataFrame:
    """用真實多日太陽輻射積分 PSH 序列回放電池 SOC 變化。"""
    soc = init_soc_pct / 100.0
    wave_wh = (wave_avg_mw / 1000.0) * 24.0 * wave_eff
    rows = []
    for _, row in daily_psh_df.iterrows():
        solar_wh = solar_w * float(row["psh_h"]) * solar_derating
        net_wh = solar_wh + wave_wh - load_gross_wh
        soc = min(1.0, max(0.0, soc + net_wh / max(batt_total_wh, 0.1)))
        rows.append({
            "date": row["date"],
            "psh_h": row["psh_h"],
            "solar_Wh": round(solar_wh, 3),
            "wave_Wh": round(wave_wh, 3),
            "load_Wh": round(load_gross_wh, 4),
            "soc_pct": round(soc * 100.0, 1),
        })
    return pd.DataFrame(rows)


# ==================================================================
# 五之二、官方資料自動下載、AI 短期預測與分級警示引擎（Tab 5 專用）
# ==================================================================
HKO_OPENDATA_URL = "https://data.weather.gov.hk/weatherAPI/opendata/opendata.php"
HKO_WEATHER_URL = "https://data.weather.gov.hk/weatherAPI/opendata/weather.php"
MO_DSPA_API_URL = "https://api.data.gov.mo/document/download/ca5ab966-6195-4b67-beff-a66d7436b0be"

AI_TIDE_HIST_PATH = os.path.join("data", "ai_tide_residual_history.csv")
AI_SAL_HIST_PATH = os.path.join("data", "ai_salinity_history.csv")

# 香港天文台支援 HHOT / HLT 官方天文潮預報之站點代碼（依鄰近澳門程度排序）
HKO_ASTRO_STATIONS: Dict[str, Dict[str, str]] = {
    "TAO": {"zh": "大澳", "en": "Tai O"},
    "SPW": {"zh": "石壁", "en": "Shek Pik"},
    "TBT": {"zh": "尖鼻咀", "en": "Tsim Bei Tsui"},
    "CCH": {"zh": "長洲", "en": "Cheung Chau"},
    "CLK": {"zh": "赤鱲角", "en": "Chek Lap Kok"},
    "MWC": {"zh": "馬灣", "en": "Ma Wan"},
    "QUB": {"zh": "鰂魚涌", "en": "Quarry Bay"},
    "KCT": {"zh": "葵涌", "en": "Kwai Chung"},
    "TMW": {"zh": "大廟灣", "en": "Tai Miu Wan"},
    "TPK": {"zh": "大埔滘", "en": "Tai Po Kau"},
    "KLW": {"zh": "高流灣", "en": "Ko Lau Wan"},
    "WAG": {"zh": "橫瀾島", "en": "Waglan Island"},
}


def now_macau_naive() -> pd.Timestamp:
    """取得目前澳門／香港時間（UTC+8，無時區標籤），便於與官方欄位一致對齊。"""
    tz = timezone(timedelta(hours=8))
    return pd.Timestamp(datetime.now(tz).replace(tzinfo=None))


def fetch_json_url(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout_s: int = 15,
) -> Dict[str, Any]:
    """向官方公開 API 請求 JSON 資料。"""
    import requests
    hdr = dict(HTTP_HEADERS)
    if headers:
        hdr.update(headers)
    resp = requests.get(url, params=params, headers=hdr, timeout=timeout_s)
    resp.raise_for_status()
    return json.loads(decode_http_bytes(resp.content, resp.encoding))


def parse_hko_hhot_df(payload: Dict[str, Any], year: int) -> pd.DataFrame:
    """
    解析香港天文台 HHOT（每小時天文潮高度）JSON。
    相容寬表（MM, DD, 01..24 / 00..23）與長表（MM, DD, Hour, Height），
    並安全處理 24 時（跨日 00:00）。
    """
    fields = payload.get("fields")
    data = payload.get("data")
    if not isinstance(fields, list) or not isinstance(data, list) or not data:
        return pd.DataFrame(columns=["timestamp", "astro_m"])

    f_clean = [str(f).strip() for f in fields]
    i_mm = next((i for i, f in enumerate(f_clean) if re.fullmatch(r"(?i)mm|month|月", f)), -1)
    i_dd = next((i for i, f in enumerate(f_clean) if re.fullmatch(r"(?i)dd|day|日", f)), -1)
    if i_mm < 0 or i_dd < 0:
        return pd.DataFrame(columns=["timestamp", "astro_m"])

    # 偵測寬表的小時欄位（例如 "01".."24", "00".."23", "0100", "1時"）
    hour_cols: List[Tuple[int, int]] = []
    for idx, f in enumerate(f_clean):
        if idx in (i_mm, i_dd):
            continue
        m = re.fullmatch(r"(\d{1,2})(?::?00|時)?", f)
        if m:
            hr = int(m.group(1))
            if 0 <= hr <= 24:
                hour_cols.append((idx, hr))

    rows: List[Dict[str, Any]] = []
    if len(hour_cols) >= 12:
        for rec in data:
            if not isinstance(rec, (list, tuple)):
                continue
            try:
                mm = int(rec[i_mm])
                dd = int(rec[i_dd])
                base_dt = pd.Timestamp(year=year, month=mm, day=dd)
            except Exception:
                continue
            for col_idx, hr in hour_cols:
                if col_idx >= len(rec):
                    continue
                try:
                    val = float(str(rec[col_idx]).strip())
                except ValueError:
                    continue
                if np.isfinite(val):
                    rows.append({"timestamp": base_dt + pd.Timedelta(hours=hr), "astro_m": val})
    else:
        i_hr = next((i for i, f in enumerate(f_clean) if re.search(r"(?i)hour|hr|時|時間", f)), -1)
        i_ht = next((i for i, f in enumerate(f_clean) if re.search(r"(?i)height|高度|潮高", f)), -1)
        if i_hr >= 0 and i_ht >= 0:
            for rec in data:
                if not isinstance(rec, (list, tuple)):
                    continue
                try:
                    mm = int(rec[i_mm])
                    dd = int(rec[i_dd])
                    hr = int(str(rec[i_hr]).strip().split(":")[0])
                    val = float(str(rec[i_ht]).strip())
                    if np.isfinite(val):
                        ts = pd.Timestamp(year=year, month=mm, day=dd) + pd.Timedelta(hours=hr)
                        rows.append({"timestamp": ts, "astro_m": val})
                except Exception:
                    continue

    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame(columns=["timestamp", "astro_m"])
    out["timestamp"] = pd.to_datetime(out["timestamp"]).astype("datetime64[ns]")
    return out.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)


def parse_hko_hlt_df(payload: Dict[str, Any], year: int) -> pd.DataFrame:
    """解析香港天文台 HLT（天文高低潮時刻與高度）JSON。"""
    fields = payload.get("fields")
    data = payload.get("data")
    if not isinstance(fields, list) or not isinstance(data, list) or not data:
        return pd.DataFrame(columns=["timestamp", "astro_m", "tide_type"])

    f_clean = [str(f).strip() for f in fields]
    i_mm = next((i for i, f in enumerate(f_clean) if re.fullmatch(r"(?i)mm|month|月", f)), -1)
    i_dd = next((i for i, f in enumerate(f_clean) if re.fullmatch(r"(?i)dd|day|日", f)), -1)
    time_idxs = [i for i, f in enumerate(f_clean) if re.search(r"(?i)time|時間", f)]
    height_idxs = [i for i, f in enumerate(f_clean) if re.search(r"(?i)height|高度|潮高", f)]
    if i_mm < 0 or i_dd < 0 or not time_idxs or not height_idxs:
        return pd.DataFrame(columns=["timestamp", "astro_m", "tide_type"])

    rows: List[Dict[str, Any]] = []
    pair_count = min(len(time_idxs), len(height_idxs))
    for rec in data:
        if not isinstance(rec, (list, tuple)):
            continue
        try:
            mm = int(rec[i_mm])
            dd = int(rec[i_dd])
            base_dt = pd.Timestamp(year=year, month=mm, day=dd)
        except Exception:
            continue
        for p in range(pair_count):
            ti, hi = time_idxs[p], height_idxs[p]
            if ti >= len(rec) or hi >= len(rec):
                continue
            t_str = str(rec[ti]).strip()
            h_str = str(rec[hi]).strip()
            m = re.fullmatch(r"(\d{1,2}):?(\d{2})", t_str)
            if not m or not h_str:
                continue
            try:
                val = float(h_str)
            except ValueError:
                continue
            ts = base_dt + pd.Timedelta(hours=int(m.group(1)), minutes=int(m.group(2)))
            rows.append({"timestamp": ts, "astro_m": val})

    if not rows:
        return pd.DataFrame(columns=["timestamp", "astro_m", "tide_type"])

    df = pd.DataFrame(rows).drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    # 依據相鄰極值判別高潮／低潮
    types: List[str] = []
    heights = df["astro_m"].to_numpy(dtype=float)
    n = len(heights)
    for i in range(n):
        if i == 0:
            is_high = True if n == 1 else heights[i] >= heights[i + 1]
        elif i == n - 1:
            is_high = heights[i] >= heights[i - 1]
        else:
            is_high = heights[i] >= heights[i - 1] and heights[i] >= heights[i + 1]
        types.append("高潮" if is_high else "低潮")
    df["tide_type"] = types
    df["timestamp"] = pd.to_datetime(df["timestamp"]).astype("datetime64[ns]")
    return df


def extract_macau_salinity_range(html_text: str) -> Optional[Dict[str, Any]]:
    """
    從澳門海事及水務局供澳原水鹹度公告頁（或官方原文）解析區間值或單一數值，
    例如：「今日供澳原水鹹度為 25-45 毫克/升」。
    """
    parser = _TextExtractor()
    parser.feed(html_text)
    plain = re.sub(r"\s+", " ", " ".join(parser.get_lines())).strip()
    if not plain:
        return None

    min_v = max_v = float("nan")
    # 優先匹配鄰近「鹹度／原水鹹度」關鍵字之區間值
    m = re.search(
        r"(?:供澳原水鹹度|原水鹹度|鹹度|咸度)[^0-9]{0,20}?(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L|mg/l)",
        plain,
    )
    if not m:
        m = re.search(r"(\d+(?:\.\d+)?)\s*[-–—~至到]\s*(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L|mg/l)", plain)
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        min_v, max_v = min(a, b), max(a, b)
    else:
        s = re.search(
            r"(?:供澳原水鹹度|原水鹹度|鹹度|咸度)[^0-9]{0,20}?(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L|mg/l)",
            plain,
        )
        if not s:
            s = re.search(r"(\d+(?:\.\d+)?)\s*(?:毫克/升|mg/L|mg/l)", plain)
        if s:
            min_v = max_v = float(s.group(1))

    if not np.isfinite(max_v):
        return None

    d_match = re.search(r"\d{4}\s*[年\-/]\s*\d{1,2}\s*[月\-/]\s*\d{1,2}\s*日?", plain)
    date_text = re.sub(r"\s+", "", d_match.group(0)) if d_match else now_macau_naive().strftime("%Y-%m-%d")

    return {
        "min_mg_l": round(min_v, 2),
        "max_mg_l": round(max_v, 2),
        "mid_mg_l": round((min_v + max_v) * 0.5, 2),
        "date_text": date_text,
        "timestamp": now_macau_naive(),
        "excerpt": plain[:220],
    }


def _extract_wq_records_to_sal_hist(df: pd.DataFrame, source_label: str) -> pd.DataFrame:
    """從澳門 data.gov.mo 或官方水質表格自動萃取時間與氯化物數值（mg/L）。"""
    if df.empty:
        return pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"])
    cols = [str(c) for c in df.columns]
    dt_col = detect_column(cols, ["日期時間", "觀測時間", "採樣時間", "datetime", "date", "日期", "時間", "time", "月份", "month"])
    cl_col = detect_column(cols, ["氯化物", "氯離子", "chloride", "cl-", "cl (", "鹹度", "咸度"])
    sal_col = detect_column(cols, ["鹽度", "salinity", "psu"])
    ec_col = detect_column(cols, ["電導率", "conductivity", "ec"])
    temp_col = detect_column(cols, ["水溫", "溫度", "temp"])
    st_col = detect_column(cols, ["測站", "站點", "站名", "station", "site", "地區"])

    if not (cl_col or sal_col or ec_col):
        return pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"])

    if dt_col:
        ts_series = parse_flexible_datetime(df, dt_col)
    else:
        return pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"])

    if cl_col:
        cl_vals = clean_numeric_series(df[cl_col])
        note_base = f"官方氯化物 ({cl_col})"
    elif sal_col:
        sal_vals = clean_numeric_series(df[sal_col])
        cl_vals = sal_vals.apply(lambda v: salinity_to_chloride_mg_l(v) if np.isfinite(v) else np.nan)
        note_base = f"官方鹽度換算 ({sal_col})"
    else:
        ec_vals = clean_numeric_series(df[ec_col])
        is_us = bool(re.search(r"(?i)us|µs|μs", str(ec_col)))
        t_vals = clean_numeric_series(df[temp_col]) if temp_col else pd.Series(25.0, index=df.index)
        cl_list = []
        for e, t in zip(ec_vals, t_vals):
            if not np.isfinite(e):
                cl_list.append(np.nan)
                continue
            ec_ms = e / 1000.0 if (is_us or e > 120.0) else e
            temp_c = float(t) if np.isfinite(t) else 25.0
            cl_list.append(salinity_to_chloride_mg_l(pss78_salinity(ec_ms, temp_c)))
        cl_vals = pd.Series(cl_list, index=df.index)
        note_base = f"官方電導率換算 ({ec_col})"

    notes = (
        ("[" + df[st_col].astype(str).str.strip() + "] " + note_base)
        if st_col
        else note_base
    )
    out = pd.DataFrame({
        "timestamp": ts_series,
        "cl_mg_l": cl_vals,
        "source": source_label,
        "note": notes,
    }).dropna(subset=["timestamp", "cl_mg_l"])
    out["timestamp"] = pd.to_datetime(out["timestamp"]).astype("datetime64[ns]")
    return out.sort_values("timestamp").reset_index(drop=True)


def resolve_epd_csv_resources(
    package_api_url: str,
    fallback_tpl: str,
    max_years: int = 2,
) -> List[Tuple[str, str]]:
    """透過 data.gov.hk CKAN API 自動偵測最新年份官方水質 CSV 連結，失敗時採年份後備。"""
    resources: List[Tuple[int, str]] = []
    try:
        payload = fetch_json_url(package_api_url, timeout_s=10)
        res_list = payload.get("result", {}).get("resources", [])
        if isinstance(res_list, list):
            for r in res_list:
                url = str(r.get("url", "")).strip()
                fmt = str(r.get("format", "")).strip().upper()
                name = str(r.get("name", ""))
                if not url or (fmt and fmt != "CSV" and not url.lower().endswith(".csv")):
                    continue
                m = re.search(r"(20\d{2})", url) or re.search(r"(20\d{2})", name)
                if m:
                    resources.append((int(m.group(1)), url))
    except Exception:
        pass

    if resources:
        seen = set()
        ordered: List[Tuple[str, str]] = []
        for yr, url in sorted(resources, key=lambda x: x[0], reverse=True):
            if yr in seen:
                continue
            seen.add(yr)
            ordered.append((str(yr), url))
            if len(ordered) >= max_years:
                break
        return ordered

    cur_year = now_macau_naive().year
    fallback_years = list(dict.fromkeys([cur_year, cur_year - 1, cur_year - 2, 2025, 2024]))
    return [(str(y), fallback_tpl.format(year=y)) for y in fallback_years[: max_years + 2]]


def fetch_latest_epd_csv(
    package_api_url: str,
    fallback_tpl: str,
    years_to_load: int = 1,
    timeout_s: int = 20,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """自動下載香港環保署最新可用年份官方水質 CSV 並回傳原始表格與來源紀錄。"""
    candidates = resolve_epd_csv_resources(
        package_api_url, fallback_tpl, max_years=years_to_load + 3
    )
    loaded_frames: List[pd.DataFrame] = []
    loaded_sources: List[str] = []
    errors: List[str] = []

    for yr_label, csv_url in candidates:
        if len(loaded_frames) >= years_to_load:
            break
        try:
            content, enc = fetch_url_bytes(csv_url, timeout_s=timeout_s)
            df = read_csv_bytes(content, enc)
            if df.empty:
                errors.append(f"{yr_label} 年檔案為空")
                continue
            df["資料年份"] = yr_label
            loaded_frames.append(df)
            loaded_sources.append(f"{yr_label} 年（{csv_url}）")
        except Exception as exc:
            errors.append(f"{yr_label} 年：{exc}")

    if not loaded_frames:
        return pd.DataFrame(), loaded_sources, errors
    return pd.concat(loaded_frames, ignore_index=True), loaded_sources, errors


def fetch_dspa_api_raw_df(token: Optional[str] = None, timeout_s: int = 15) -> Tuple[pd.DataFrame, str]:
    """從澳門數據開放平台（data.gov.mo）下載水質自動監測站原始表格（支援 ZIP / JSON / CSV）。"""
    import requests
    headers = dict(HTTP_HEADERS)
    params: Dict[str, str] = {}
    tk = (token or "").strip()
    if tk:
        headers["Authorization"] = f"APPCODE {tk}"
        params["token"] = tk

    resp = requests.get(MO_DSPA_API_URL, params=params, headers=headers, timeout=timeout_s)
    resp.raise_for_status()
    content = resp.content
    ctype = (resp.headers.get("Content-Type") or "").lower()

    # 若官方端點回傳 ZIP 壓縮檔，自動解壓第一個 CSV/JSON
    if content[:2] == b"PK" or "zip" in ctype:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".csv", ".json"))]
            if not names:
                return pd.DataFrame(), "ZIP 檔內無 CSV/JSON 資料"
            inner = zf.read(names[0])
            if names[0].lower().endswith(".json"):
                parsed = json.loads(decode_http_bytes(inner))
                records = parsed if isinstance(parsed, list) else (parsed.get("data") or parsed.get("records") or [])
                raw_df = pd.DataFrame(records)
            else:
                raw_df = read_csv_bytes(inner)
    elif "json" in ctype or content.lstrip()[:1] in (b"{", b"["):
        parsed = json.loads(decode_http_bytes(content, resp.encoding))
        if isinstance(parsed, dict) and parsed.get("code") not in (None, 0, "0", 200, "200") and not parsed.get("data"):
            return pd.DataFrame(), f"官方 API 回應：{parsed.get('msg') or parsed.get('message') or '需有效授權金鑰'}"
        records = parsed if isinstance(parsed, list) else (parsed.get("data") or parsed.get("records") or [])
        raw_df = pd.DataFrame(records)
    else:
        raw_df = read_csv_bytes(content, resp.encoding)

    if raw_df.empty:
        return raw_df, "已連線官方端點，但回傳資料表為空"
    return raw_df, f"成功下載 {len(raw_df)} 列官方資料"


def fetch_dspa_api_records(token: Optional[str] = None, timeout_s: int = 15) -> Tuple[pd.DataFrame, str]:
    """嘗試直接從澳門數據開放平台（data.gov.mo）下載水質自動監測站資料並萃取為鹹度時序。"""
    raw_df, msg = fetch_dspa_api_raw_df(token=token, timeout_s=timeout_s)
    if raw_df.empty:
        return pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"]), msg

    extracted = _extract_wq_records_to_sal_hist(raw_df, "澳門 data.gov.mo API")
    if extracted.empty:
        return extracted, f"已下載（{len(raw_df)} 列），但欄位中無鹽度／氯化物／電導率數值（欄位：{list(raw_df.columns)[:8]}）"
    return extracted, f"成功取得 {len(extracted)} 筆官方水質紀錄"


def _load_local_csv(path: str, required_cols: List[str]) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=required_cols)
    try:
        df = pd.read_csv(path)
        if not set(required_cols).issubset(df.columns):
            return pd.DataFrame(columns=required_cols)
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").astype("datetime64[ns]")
        return df.dropna(subset=["timestamp"]).reset_index(drop=True)
    except Exception:
        return pd.DataFrame(columns=required_cols)


def _save_local_csv(df: pd.DataFrame, path: str) -> None:
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8-sig")
    except OSError:
        # 雲端唯讀環境自動忽略本機寫檔，改以 session_state 保存
        pass


def merge_ai_tide_history(existing: pd.DataFrame, new_rows: pd.DataFrame, max_rows: int = 1000) -> pd.DataFrame:
    frames = [df for df in (existing, new_rows) if df is not None and not df.empty]
    if not frames:
        return pd.DataFrame(columns=["station_code", "timestamp", "obs_m", "astro_m", "residual_m"])
    merged = pd.concat(frames, ignore_index=True)
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce").astype("datetime64[ns]")
    merged = merged.dropna(subset=["station_code", "timestamp", "obs_m", "astro_m", "residual_m"])
    merged = merged.drop_duplicates(subset=["station_code", "timestamp"], keep="last")
    return merged.sort_values(["station_code", "timestamp"]).tail(max_rows).reset_index(drop=True)


def merge_ai_sal_history(existing: pd.DataFrame, new_rows: pd.DataFrame, max_rows: int = 500) -> pd.DataFrame:
    frames = [df for df in (existing, new_rows) if df is not None and not df.empty]
    if not frames:
        return pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"])
    merged = pd.concat(frames, ignore_index=True)
    merged["timestamp"] = pd.to_datetime(merged["timestamp"], errors="coerce").astype("datetime64[ns]")
    merged["cl_mg_l"] = pd.to_numeric(merged["cl_mg_l"], errors="coerce")
    merged = merged.dropna(subset=["timestamp", "cl_mg_l"])
    merged["ts_hour_key"] = merged["timestamp"].dt.floor("h")
    merged = merged.drop_duplicates(subset=["source", "ts_hour_key"], keep="last").drop(columns=["ts_hour_key"])
    return merged.sort_values("timestamp").tail(max_rows).reset_index(drop=True)


def predict_tide_24h(
    obs_station_name: str,
    obs_ts: Optional[pd.Timestamp],
    obs_height_m: Optional[float],
    station_code: str,
    tide_res_hist: pd.DataFrame,
    hhot_df: pd.DataFrame,
    hlt_df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    結合官方天文潮（HHOT）與官方實測水位殘差（Δh = obs - astro）進行未來 24 小時融合預測。
    若同站累積 ≥3 筆歷史殘差，啟用指數加權線性趨勢回歸（EWLS）外推；否則採阻尼持續性模型。
    """
    now_ts = now_macau_naive()
    anchor_ts = obs_ts if (obs_ts is not None and pd.notna(obs_ts)) else now_ts

    astro_now = float("nan")
    residual = float("nan")
    if not hhot_df.empty:
        h_sorted = hhot_df.dropna(subset=["timestamp", "astro_m"]).sort_values("timestamp")
        x_epoch = (h_sorted["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=float)
        y_astro = h_sorted["astro_m"].to_numpy(dtype=float)
        t_epoch = (anchor_ts - pd.Timestamp("1970-01-01")).total_seconds()
        if len(x_epoch) >= 2 and x_epoch[0] - 3600 <= t_epoch <= x_epoch[-1] + 3600:
            astro_now = float(np.interp(t_epoch, x_epoch, y_astro))
            if obs_height_m is not None and np.isfinite(obs_height_m):
                residual = float(obs_height_m - astro_now)

    # 篩選最近 12 小時同站殘差序列
    mode_label = "阻尼持續性殘差模型"
    slope_per_h = 0.0
    base_rmse = 0.09
    recent_n = 0

    if not tide_res_hist.empty and np.isfinite(residual):
        st_hist = tide_res_hist[tide_res_hist["station_code"] == station_code].copy()
        st_hist = st_hist[(anchor_ts - st_hist["timestamp"]).dt.total_seconds().between(-60, 12 * 3600)]
        recent_n = len(st_hist)
        if recent_n >= 3:
            xs = (st_hist["timestamp"] - anchor_ts).dt.total_seconds().to_numpy(dtype=float) / 3600.0
            ys = st_hist["residual_m"].to_numpy(dtype=float)
            ws = np.exp(xs / 4.0)
            sw = float(np.sum(ws))
            sx = float(np.sum(ws * xs))
            sy = float(np.sum(ws * ys))
            sxx = float(np.sum(ws * xs * xs))
            sxy = float(np.sum(ws * xs * ys))
            denom = sw * sxx - sx * sx
            if abs(denom) > 1e-6:
                slope_per_h = float(np.clip((sw * sxy - sx * sy) / denom, -0.18, 0.18))
                intercept = (sy - slope_per_h * sx) / sw
                rmse = math.sqrt(float(np.mean((ys - (intercept + slope_per_h * xs)) ** 2)))
                base_rmse = float(np.clip(rmse, 0.06, 0.35))
                mode_label = f"加權線性趨勢＋天文潮融合 (n={recent_n})"

    # 產生未來 24 小時（每 30 分鐘）融合預測曲線
    fc_rows: List[Dict[str, Any]] = []
    if not hhot_df.empty:
        h_sorted = hhot_df.dropna(subset=["timestamp", "astro_m"]).sort_values("timestamp")
        x_epoch = (h_sorted["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy(dtype=float)
        y_astro = h_sorted["astro_m"].to_numpy(dtype=float)
        base_res = residual if np.isfinite(residual) else 0.0

        for step_m in range(0, 24 * 60 + 1, 30):
            ts = anchor_ts + pd.Timedelta(minutes=step_m)
            t_epoch = (ts - pd.Timestamp("1970-01-01")).total_seconds()
            if t_epoch < x_epoch[0] - 1800 or t_epoch > x_epoch[-1] + 1800:
                continue
            tau = step_m / 60.0
            astro = float(np.interp(t_epoch, x_epoch, y_astro))
            pred_res = (
                (base_res + slope_per_h * min(tau, 3.0) * 0.65) * math.exp(-tau / 9.0)
                if np.isfinite(residual)
                else 0.0
            )
            pred_m = astro + pred_res
            sigma = (base_rmse * math.sqrt(1.0 + tau * 0.45)) if np.isfinite(residual) else 0.12
            fc_rows.append({
                "timestamp": ts,
                "lead_h": round(tau, 1),
                "astro_m": round(astro, 3),
                "pred_m": round(pred_m, 3),
                "pred_res_m": round(pred_res, 3),
                "ci_lo_m": round(pred_m - 1.65 * sigma, 3),
                "ci_hi_m": round(pred_m + 1.65 * sigma, 3),
            })

    fc_df = pd.DataFrame(fc_rows)
    peak6_m = peak24_m = tide_range_24 = float("nan")
    peak24_ts = None
    if not fc_df.empty:
        sub6 = fc_df[fc_df["lead_h"] <= 6.0]
        if not sub6.empty:
            peak6_m = float(sub6["pred_m"].max())
        idx_max = int(fc_df["pred_m"].idxmax())
        peak24_m = float(fc_df.loc[idx_max, "pred_m"])
        peak24_ts = fc_df.loc[idx_max, "timestamp"]
        tide_range_24 = float(fc_df["astro_m"].max() - fc_df["astro_m"].min())

    # 調整官方高低潮時刻表
    hlt_adj = hlt_df.copy()
    if not hlt_adj.empty:
        hlt_adj = hlt_adj[hlt_adj["timestamp"] >= anchor_ts - pd.Timedelta(minutes=30)].head(6).copy()
        base_res = residual if np.isfinite(residual) else 0.0
        taus = np.maximum(0.0, (hlt_adj["timestamp"] - anchor_ts).dt.total_seconds() / 3600.0)
        hlt_adj["ai_pred_m"] = np.round(hlt_adj["astro_m"] + base_res * np.exp(-taus / 9.0), 2)

    return {
        "station_name": obs_station_name,
        "obs_ts": anchor_ts if (obs_height_m is not None and np.isfinite(obs_height_m)) else None,
        "obs_m": obs_height_m if (obs_height_m is not None and np.isfinite(obs_height_m)) else float("nan"),
        "astro_now_m": astro_now,
        "residual_m": residual,
        "slope_m_per_h": slope_per_h,
        "recent_n": recent_n,
        "mode_label": mode_label,
        "fc_df": fc_df,
        "hlt_adj": hlt_adj,
        "peak6_m": peak6_m,
        "peak24_m": peak24_m,
        "peak24_ts": peak24_ts,
        "tide_range_24_m": tide_range_24,
    }


def predict_salinity_trend(sal_hist: pd.DataFrame, dsama_info: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    對官方鹹度／氯化物歷史紀錄執行 Holt 阻尼雙重指數平滑短期趨勢預測。
    累積筆數不足 3 筆時，僅提供官方現況與閾值對照。
    """
    hist = sal_hist.dropna(subset=["timestamp", "cl_mg_l"]).sort_values("timestamp").reset_index(drop=True) if not sal_hist.empty else pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"])
    current_cl = (
        float(dsama_info["max_mg_l"])
        if dsama_info is not None
        else (float(hist["cl_mg_l"].iloc[-1]) if not hist.empty else float("nan"))
    )

    if len(hist) < 3:
        return {
            "mode": "snapshot" if (not hist.empty or dsama_info is not None) else "none",
            "mode_label": "官方現況對照閾值（累積 ≥3 筆後自動啟用趨勢預測）" if (not hist.empty or dsama_info is not None) else "待取得官方鹹度資料",
            "current_cl": current_cl,
            "hist_df": hist.tail(30),
            "fc_df": pd.DataFrame(columns=["timestamp", "cl_mg_l", "series"]),
            "pred_max_cl": current_cl,
            "trend_per_step": 0.0,
        }

    vals = hist["cl_mg_l"].to_numpy(dtype=float)
    alpha, beta, phi = 0.55, 0.25, 0.85
    level = vals[0]
    trend = vals[1] - vals[0]
    for v in vals[1:]:
        prev_level = level
        level = alpha * v + (1.0 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * trend

    diffs_h = hist["timestamp"].diff().dt.total_seconds().dropna() / 3600.0
    valid_diffs = diffs_h[diffs_h > 0.2]
    step_h = float(np.clip(valid_diffs.median(), 1.0, 168.0)) if not valid_diffs.empty else 24.0
    last_ts = hist["timestamp"].iloc[-1]

    fc_rows = []
    for k in range(1, 6):
        damped_factor = (1.0 - (phi ** k)) / (1.0 - phi)
        val = max(0.0, level + damped_factor * phi * trend)
        fc_rows.append({
            "timestamp": last_ts + pd.Timedelta(hours=k * step_h),
            "cl_mg_l": round(val, 2),
            "series": "Holt 短期預測",
        })
    fc_df = pd.DataFrame(fc_rows)
    pred_max = max(current_cl if np.isfinite(current_cl) else 0.0, float(fc_df["cl_mg_l"].max()))

    return {
        "mode": "holt",
        "mode_label": f"Holt 阻尼雙重指數平滑 (n={len(hist)}, 步長≈{step_h:.1f}h)",
        "current_cl": current_cl,
        "hist_df": hist.tail(30),
        "fc_df": fc_df,
        "pred_max_cl": pred_max,
        "trend_per_step": round(float(trend), 2),
    }


def evaluate_ai_risk_and_alerts(
    tide_fc: Dict[str, Any],
    sal_fc: Dict[str, Any],
    warnings_dict: Dict[str, Any],
    forecast9d_dict: Dict[str, Any],
    solar_df: pd.DataFrame,
    cl_thresh: float,
    surge_thresh: float,
    tide_warn: float,
) -> Dict[str, Any]:
    """整合潮位殘差、鹹度餘裕、官方天氣警告與 9 日預報，產出綜合風險指數與分級警示。"""
    alerts: List[Dict[str, str]] = []
    factors: List[Dict[str, Any]] = []
    weights: List[Tuple[float, float]] = []

    # 1) 鹹度風險
    eval_cl = float(sal_fc.get("current_cl", float("nan")))
    pred_max_cl = float(sal_fc.get("pred_max_cl", eval_cl))
    if np.isfinite(eval_cl):
        ratio = eval_cl / max(cl_thresh, 1e-6)
        sal_score = float(np.clip(ratio * 100.0, 0.0, 100.0))
        weights.append((0.30, sal_score))
        factors.append({"風險因子": "官方原水鹹度距閾值餘裕（DSAMA / DSPA）", "評估數值": f"上界 {eval_cl:.0f} mg/L（閾值 {cl_thresh:.0f} mg/L，佔 {ratio*100:.0f}%）", "分項指數": round(sal_score)})
        if eval_cl >= cl_thresh or (np.isfinite(pred_max_cl) and pred_max_cl >= cl_thresh):
            extra = f"，短期預測可達 {pred_max_cl:.0f} mg/L" if np.isfinite(pred_max_cl) and pred_max_cl > eval_cl + 0.5 else ""
            alerts.append({
                "level": "red",
                "title": "鹹度警報：已達／預計超過飲用水氯化物警示閾值",
                "body": f"官方基準值 {eval_cl:.0f} mg/L{extra}（閾值 {cl_thresh:.0f} mg/L）。建議縮短「波智浮」EC 採樣間隔至 5 分鐘，密切監測鹹潮上溯進度。",
            })
        elif eval_cl >= cl_thresh * 0.8 or (np.isfinite(pred_max_cl) and pred_max_cl >= cl_thresh * 0.8):
            alerts.append({
                "level": "amber",
                "title": "鹹度預警：接近飲用水警示閾值",
                "body": f"官方原水鹹度上界 {eval_cl:.0f} mg/L，距 {cl_thresh:.0f} mg/L 僅餘 {cl_thresh - eval_cl:.0f} mg/L。漲潮滯後期間建議加強觀測。",
            })
        else:
            alerts.append({
                "level": "green",
                "title": "鹹度狀態正常：低於警戒閾值",
                "body": f"目前官方原水／水質氯化物為 {eval_cl:.0f} mg/L，距閾值尚有 {cl_thresh - eval_cl:.0f} mg/L 餘裕。",
            })
    else:
        factors.append({"風險因子": "官方原水鹹度距閾值餘裕（DSAMA / DSPA）", "評估數值": "尚未取得官方鹹度數值", "分項指數": 0})

    # 2) 氣象增水殘差 Δh
    res_m = float(tide_fc.get("residual_m", float("nan")))
    if np.isfinite(res_m):
        surge_score = 10.0 if res_m <= 0 else float(np.clip((res_m / max(surge_thresh, 0.05)) * 75.0, 10.0, 100.0))
        weights.append((0.20, surge_score))
        factors.append({"風險因子": "風暴潮／氣象增水殘差（Δh）", "評估數值": f"Δh = {res_m:+.2f} m（預警 {surge_thresh:.2f} m）", "分項指數": round(surge_score)})
        if res_m >= surge_thresh:
            alerts.append({
                "level": "red",
                "title": "潮位異常增水警報（疑似風暴潮／氣象增水）",
                "body": f"實測潮高較官方天文潮高出 {res_m:+.2f} m，已達預警值 {surge_thresh:.2f} m。建議檢查浮球錨定安全，並留意強潮推升河口鹹水楔。",
            })
        elif res_m >= surge_thresh * 0.5:
            alerts.append({
                "level": "amber",
                "title": "潮位偏高注意（實測高於天文潮預測）",
                "body": f"目前水位殘差 {res_m:+.2f} m，可能受季候風或低氣壓影響，建議持續追蹤未來 3 小時變化。",
            })
    else:
        factors.append({"風險因子": "風暴潮／氣象增水殘差（Δh）", "評估數值": "待取得實測與天文潮對齊", "分項指數": 0})

    # 3) 24h 天文潮差與峰值
    tr_24 = float(tide_fc.get("tide_range_24_m", float("nan")))
    peak24 = float(tide_fc.get("peak24_m", float("nan")))
    peak24_ts = tide_fc.get("peak24_ts")
    if np.isfinite(tr_24):
        range_score = float(np.clip(((tr_24 - 1.0) / 1.8) * 100.0, 15.0, 100.0))
        weights.append((0.30, range_score))
        factors.append({"風險因子": "天文潮差與漲潮推力（HHOT）", "評估數值": f"24h 天文潮差 {tr_24:.2f} m", "分項指數": round(range_score)})
        if np.isfinite(peak24) and peak24 >= tide_warn and peak24_ts is not None:
            alerts.append({
                "level": "amber",
                "title": "高潮警戒水位提示（未來 24 小時）",
                "body": f"AI 預測將於 {peak24_ts:%m-%d %H:%M} 達最高潮 {peak24:.2f} m，已達警戒高度 {tide_warn:.2f} m。",
            })
    else:
        factors.append({"風險因子": "天文潮差與漲潮推力（HHOT）", "評估數值": "待取得 HHOT 天文潮", "分項指數": 0})

    # 4) 天氣警告與 9 日預報
    has_severe_wx = False
    if isinstance(warnings_dict, dict):
        for w_key, w_obj in warnings_dict.items():
            if not isinstance(w_obj, dict) or not w_obj.get("code"):
                continue
            code = str(w_obj.get("code", ""))
            name = str(w_obj.get("name", code))
            upd = str(w_obj.get("updateTime", ""))[:16].replace("T", " ")
            is_typhoon = (w_key == "WTCSGNL") or code.upper().startswith("TC")
            is_heavy_rain = code in ("WRAINR", "WRAINB")
            is_severe = is_typhoon or is_heavy_rain
            if is_severe:
                has_severe_wx = True
            alerts.append({
                "level": "red" if is_severe else "amber",
                "title": f"官方天氣警告生效：{name}",
                "body": f"香港天文台發出 {name}（更新：{upd or '即時'}）。" + ("請注意強風巨浪與風暴潮增水，建議切換省電保底頻率。" if is_typhoon else "請留意降雨對太陽能補電與淡水徑流稀釋的影響。"),
            })

    w_forecast = forecast9d_dict.get("weatherForecast") if isinstance(forecast9d_dict, dict) else None
    if isinstance(w_forecast, list) and w_forecast:
        days5 = w_forecast[:5]
        rainy_days = sum(1 for d in days5 if re.search(r"雨|rain", str(d.get("forecastWeather", "")), re.I))
        windy = any(re.search(r"[5-9]|烈風|強風|gale|fresh", str(d.get("forecastWind", "")), re.I) for d in days5)
        wx_score = float(np.clip((5 - rainy_days) * 16 + (20 if windy else 0), 10.0, 100.0))
        weights.append((0.20, wx_score))
        factors.append({"風險因子": "未來 5 日降雨與風勢（HKO 預報）", "評估數值": f"有雨 {rainy_days}/5 天｜{'風勢偏強' if windy else '風勢緩和'}", "分項指數": round(wx_score)})
    else:
        factors.append({"風險因子": "未來 5 日降雨與風勢（HKO 預報）", "評估數值": "待取得 9 日天氣預報", "分項指數": 0})

    # 5) 太陽輻射雙能源環境提示
    if not solar_df.empty:
        avg_wm2 = float(solar_df["global_wm2"].mean())
        hr_now = now_macau_naive().hour
        if has_severe_wx or (9 <= hr_now <= 16 and avg_wm2 < 120.0):
            alerts.append({
                "level": "amber",
                "title": "雙能源供電提醒：日間太陽輻射偏弱",
                "body": f"目前官方站點平均太陽總輻射僅 {avg_wm2:.0f} W/m²，建議啟用 MOSFET 斷電並拉長上傳間隔以維持電池電量。",
            })

    if not alerts:
        alerts.append({
            "level": "info",
            "title": "目前無異常警示",
            "body": "已下載之官方數據處於平穩範圍；建議持續累計觀測以提升短期趨勢預測準確度。",
        })

    w_sum = sum(w for w, _ in weights)
    score = int(round(sum(w * v for w, v in weights) / w_sum)) if w_sum > 0 else None
    if score is None:
        risk_label = "資料不足"
    elif score >= 70:
        risk_label = "高風險（密切關注鹹潮）"
    elif score >= 45:
        risk_label = "中度風險（留意大潮變化）"
    else:
        risk_label = "低風險（狀態平穩）"

    return {
        "score": score,
        "label": risk_label,
        "factors": pd.DataFrame(factors),
        "alerts": alerts,
    }


# ==================================================================
# 六、命令列驗證模式（python app-v5.py --cli）
# ==================================================================
def print_cli_report() -> None:
    print("=== 波智浮 核心模組檢查 ===")
    print("\n1) PSS-78 標準液換算對照 (25°C)：")
    print(build_calibration_table().to_string(index=False))

    print("\n2) 連線官方實時潮汐 CSV 測試：")
    for label, url in [("香港天文台", HKO_TIDE_CSV_URL), ("香港海事處", MD_TIDE_CSV_URL)]:
        try:
            content, enc = fetch_url_bytes(url, timeout_s=10)
            raw = read_csv_bytes(content, enc)
            norm, mapping = normalize_tide_df(raw, label)
            print(f"  [OK] {label}: {len(norm)} 筆 | 欄位對應={mapping}")
        except Exception as exc:
            print(f"  [無法連線] {label}: {exc}")

    print("\n3) 雙能源收支確定性檢查（預設：5W 太陽能、2.5 h 日照、60 mW 實測波能、3.2V 6Ah LiFePO4）：")
    for mode in ("all", "rule", "ai"):
        r = evaluate_power_budget(
            solar_w=5.0, peak_sun_h=2.5, solar_derating=0.50,
            wave_avg_mw=60.0, wave_eff=0.70,
            batt_v=3.2, batt_ah=6.0, batt_usable_frac=0.80,
            sleep_mw=0.5, sample_interval_min=10, sensor_power_mw=150.0, sensor_on_s=3.0,
            sensor_always_on=False, comm_mode="LoRa", upload_mode=mode,
        )
        print(f"  LoRa-{mode:4s}: 日耗 {r['load_gross_Wh']} Wh | 日收 {r['total_in_Wh']} Wh | 無光無浪續航 {r['autonomy_days']} 天")


# ==================================================================
# 七、Streamlit 互動網頁介面（streamlit run app-v5.py）
# ==================================================================
def run_streamlit_app() -> None:
    import altair as alt
    import streamlit as st

    st.set_page_config(page_title="波智浮｜監測系統", layout="wide")
    st.title("🌊 波智浮｜監測與雙能源評估系統")
    st.caption("資料來源：官方公開介面、本機累積歷史檔或匯入之實測 CSV。")

    @st.cache_data(ttl=300, show_spinner=False)
    def cached_fetch_bytes(url: str) -> Tuple[bytes, Optional[str]]:
        return fetch_url_bytes(url, timeout_s=15)

    @st.cache_data(ttl=300, show_spinner=False)
    def cached_fetch_json(url: str, params_items: Tuple[Tuple[str, str], ...] = ()) -> Dict[str, Any]:
        return fetch_json_url(url, params=dict(params_items) if params_items else None, timeout_s=15)

    @st.cache_data(ttl=1800, show_spinner=False)
    def cached_fetch_epd_wq(dataset_kind: str, years_to_load: int = 1) -> Tuple[pd.DataFrame, List[str], List[str]]:
        if dataset_kind == "river":
            return fetch_latest_epd_csv(HK_EPD_RIVER_API_URL, HK_EPD_RIVER_CSV_TPL, years_to_load=years_to_load)
        return fetch_latest_epd_csv(HK_EPD_MARINE_API_URL, HK_EPD_MARINE_CSV_TPL, years_to_load=years_to_load)

    @st.cache_data(ttl=600, show_spinner=False)
    def cached_fetch_dspa_raw(token: str) -> Tuple[pd.DataFrame, str]:
        return fetch_dspa_api_raw_df(token=token)

    with st.sidebar:
        st.header("全域設定")
        cl_thresh = st.number_input("飲用水氯化物警示閾值 (mg/L)", min_value=10.0, value=250.0, step=10.0)
        thresh_psu = chloride_to_salinity_psu(cl_thresh)
        st.caption(f"換算約當實用鹽度：**{thresh_psu:.3f} PSU**（EC25 ≈ {invert_ec25_for_salinity(thresh_psu, 25.0):.3f} mS/cm）")
        if st.button("🔄 立即重新抓取官方實時數據"):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.markdown("**官方公開數據入口**")
        st.markdown(
            f"- [香港天文台實時潮汐 CSV]({HKO_TIDE_CSV_URL})\n"
            f"- [香港海事處實時潮汐 CSV]({MD_TIDE_CSV_URL})\n"
            f"- [澳門海事局供澳原水鹹度]({MO_SALINITY_PAGE_URL})\n"
            f"- [澳門海事局實況潮汐圖]({MO_TIDE_CHART_URL})\n"
            f"- [澳門 data.gov.mo 水質自動站]({MO_DATA_GOV_WQ_URL})\n"
            f"- [澳門自來水每日水質報告]({MO_WATER_REPORT_URL})\n"
            f"- [香港環保署歷史海水水質]({HK_EPD_WQ_URL})\n"
            f"- [香港環保署歷史河溪水質]({HK_EPD_RIVER_WQ_URL})"
        )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1️⃣ 官方實時潮汐監測",
        "2️⃣ 澳門鹹度與真實多站對比",
        "3️⃣ 鹽度換算與實測校準",
        "4️⃣ 雙能源自給自足評估",
        "5️⃣ AI 預測與警示提示",
    ])

    # ================================================================
    # Tab 1: 官方實時潮汐（香港天文台 + 香港海事處 + 本地累積歷史）
    # ================================================================
    with tab1:
        st.subheader("珠江口東側官方實時潮汐")
        st.caption("註：香港天文台與海事處公開 CSV 採用當地潮高基準面（如海圖基準面），跨區域與澳門內港對比前請先核對基準面差異。")

        col_s1, col_s2 = st.columns(2)
        use_hko = col_s1.checkbox("連線香港天文台 (ALL_tc.csv，每 5 分鐘更新)", value=True)
        use_md = col_s2.checkbox("連線香港海事處 (All_tc.csv，每 10 分鐘更新)", value=True)

        tide_frames: List[pd.DataFrame] = []
        fetch_status: List[str] = []

        if os.path.exists(LOCAL_TIDE_HISTORY_PATH):
            try:
                hist_df = pd.read_csv(LOCAL_TIDE_HISTORY_PATH)
                if {"source", "station", "timestamp", "height_m"}.issubset(hist_df.columns):
                    hist_df["timestamp"] = pd.to_datetime(hist_df["timestamp"], errors="coerce").astype("datetime64[ns]")
                    hist_df["height_m"] = pd.to_numeric(hist_df["height_m"], errors="coerce")
                    hist_df = hist_df.dropna(subset=["station", "timestamp", "height_m"])
                    tide_frames.append(hist_df[["source", "station", "timestamp", "height_m"]])
                    fetch_status.append(f"已載入本地累積歷史檔 `{LOCAL_TIDE_HISTORY_PATH}`：{len(hist_df)} 筆真實紀錄。")
            except Exception as exc:
                st.warning(f"讀取歷史檔 `{LOCAL_TIDE_HISTORY_PATH}` 失敗：{exc}")

        sources_to_fetch = []
        if use_hko:
            sources_to_fetch.append(("香港天文台", HKO_TIDE_CSV_URL))
        if use_md:
            sources_to_fetch.append(("香港海事處", MD_TIDE_CSV_URL))

        for label, url in sources_to_fetch:
            try:
                content, enc = cached_fetch_bytes(url)
                raw_df = read_csv_bytes(content, enc)
                norm_df, mapping = normalize_tide_df(raw_df, label)
                if norm_df.empty:
                    st.warning(f"{label} 已下載 ({len(raw_df)} 列)，但無法自動辨識欄位（目前欄位：{list(raw_df.columns)}）。請展開下方手動對應欄位。")
                    with st.expander(f"手動指定 {label} 欄位對應"):
                        cols = list(raw_df.columns)
                        sc = st.selectbox(f"{label} 測站欄位", cols, key=f"sc_{label}")
                        dc = st.selectbox(f"{label} 日期/時間欄位", cols, key=f"dc_{label}")
                        tc = st.selectbox(f"{label} 獨立時間欄位（若已包含於上一欄請選「無」）", ["無"] + cols, key=f"tc_{label}")
                        hc = st.selectbox(f"{label} 潮高欄位", cols, key=f"hc_{label}")
                        norm_df, _ = normalize_tide_df(raw_df, label, sc, dc, None if tc == "無" else tc, hc)
                if not norm_df.empty:
                    tide_frames.append(norm_df)
                    latest_ts = norm_df["timestamp"].max()
                    fetch_status.append(f"{label}：成功取得 {len(norm_df)} 筆（{norm_df['station'].nunique()} 站，最新時間：{latest_ts:%Y-%m-%d %H:%M}）")
            except Exception as exc:
                st.error(f"無法連線 {label}（{url}）：{exc}")

        uploaded_tide = st.file_uploader("（選填）匯入已累積的真實潮汐 CSV 以檢視連續漲退潮曲線", type=["csv"], key="tide_upload")
        if uploaded_tide is not None:
            try:
                u_raw = read_csv_bytes(uploaded_tide.getvalue())
                u_norm, _ = normalize_tide_df(u_raw, "匯入真實CSV")
                if u_norm.empty:
                    st.warning(f"匯入 CSV 欄位無法自動辨識：{list(u_raw.columns)}")
                else:
                    tide_frames.append(u_norm)
                    fetch_status.append(f"已匯入真實潮汐 CSV：{len(u_norm)} 筆")
            except Exception as exc:
                st.error(f"讀取上傳潮汐 CSV 失敗：{exc}")

        for msg in fetch_status:
            st.caption("✅ " + msg)

        if tide_frames:
            combined_now = pd.concat(tide_frames, ignore_index=True)
            if "tide_session_hist" in st.session_state:
                combined_now = pd.concat([st.session_state["tide_session_hist"], combined_now], ignore_index=True)
            combined_now = (
                combined_now.drop_duplicates(subset=["source", "station", "timestamp"], keep="last")
                .sort_values(["source", "station", "timestamp"])
                .reset_index(drop=True)
            )
            st.session_state["tide_session_hist"] = combined_now

            tide_df = classify_tide_states(combined_now)
            latest_df = tide_df.sort_values("timestamp").groupby(["source", "station"], as_index=False).tail(1)

            st.markdown("#### 各官方測站最新實測潮高")
            cols_kpi = st.columns(min(4, max(1, len(latest_df))))
            for idx, (_, row) in enumerate(latest_df.sort_values(["source", "station"]).head(8).iterrows()):
                delta_str = f"{row['rate_m_per_h']:+.2f} m/h｜{row['tide_state']}" if np.isfinite(row["rate_m_per_h"]) else row["tide_state"]
                cols_kpi[idx % len(cols_kpi)].metric(
                    f"{row['station']} ({row['source']})",
                    f"{row['height_m']:.2f} m",
                    delta_str,
                )

            bar_chart = (
                alt.Chart(latest_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("station:N", title="官方潮汐測站", sort="-y"),
                    y=alt.Y("height_m:Q", title="最新實測潮高 (m)"),
                    color=alt.Color("source:N", title="資料來源"),
                    tooltip=["source", "station", alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M"), alt.Tooltip("height_m:Q", format=".2f"), "tide_state"],
                )
                .properties(height=300, title="各站最新實測潮高橫向對比")
                .interactive()
            )
            st.altair_chart(bar_chart, theme="streamlit")

            multi_stations = tide_df.groupby("station")["timestamp"].nunique()
            has_series = bool((multi_stations >= 2).any())
            if has_series:
                all_stations = sorted(tide_df["station"].unique().tolist())
                default_sel = [s for s in ["大澳", "尖鼻咀", "石壁", "長洲"] if s in all_stations] or all_stations[:3]
                sel_stations = st.multiselect("選擇要繪製連續潮位曲線的測站", all_stations, default=default_sel)
                plot_df = tide_df[tide_df["station"].isin(sel_stations)]
                if not plot_df.empty:
                    line_chart = (
                        alt.Chart(plot_df)
                        .mark_line(point=True)
                        .encode(
                            x=alt.X("timestamp:T", title="觀測時間 (UTC+8)"),
                            y=alt.Y("height_m:Q", title="潮高 (m)"),
                            color=alt.Color("station:N", title="測站"),
                            tooltip=["source", "station", alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M"), alt.Tooltip("height_m:Q", format=".2f"), alt.Tooltip("rate_m_per_h:Q", format=".2f"), "tide_state"],
                        )
                        .properties(height=350, title="真實累積潮位變化曲線")
                        .interactive()
                    )
                    st.altair_chart(line_chart, theme="streamlit")
            else:
                st.info(
                    "目前官方即時 CSV 每個測站僅回傳「最新 1 筆快照」，尚不足以繪製連續漲退潮曲線。"
                    "你可以透過上方匯入已累積的潮汐歷史 CSV（或將歷史檔置於 `data/tide_history.csv`），系統會自動合併並繪製完整潮位曲線與漲退潮速率。"
                )

            st.dataframe(tide_df.sort_values("timestamp", ascending=False).head(50))
            st.download_button(
                "📥 下載目前已累積的真實潮汐紀錄 (CSV)",
                tide_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="bozhifu_official_tide_history.csv",
                mime="text/csv",
            )
        else:
            st.warning("目前沒有可顯示的真實潮汐數據。請檢查上方連線錯誤或手動上傳真實潮汐 CSV。")

    # ================================================================
    # Tab 2: 澳門原水鹹度公告摘錄 + 真實多站點 CSV 橫向對比與佈點評估
    # ================================================================
    with tab2:
        st.subheader("A. 澳門海事及水務局｜供澳原水鹹度資訊頁即時摘錄")
        st.caption(f"來源：{MO_SALINITY_PAGE_URL}（網頁公告形式，系統僅做純文字摘錄與明確數值匹配，請以官網原文為準）")
        try:
            mo_bytes, mo_enc = cached_fetch_bytes(MO_SALINITY_PAGE_URL)
            mo_html = decode_http_bytes(mo_bytes, mo_enc)
            mo_info = extract_macau_salinity_info(mo_html)
            if mo_info["dates_found"]:
                st.caption("頁面出現日期：" + "、".join(mo_info["dates_found"]))
            if not mo_info["parsed_readings"].empty:
                st.dataframe(mo_info["parsed_readings"])
            else:
                st.info("未能在頁面同一行內自動配對出「站名＋mg/L」數值（官網排版可能跨行），請直接展開下方原文核對或點擊側邊欄官方連結查看。")
            with st.expander("展開官網相關文字原文摘錄"):
                if mo_info["relevant_lines"]:
                    for ln in mo_info["relevant_lines"]:
                        st.text(ln)
                else:
                    st.text("（未偵測到關鍵字文字，可能該頁面由前端動態載入或需瀏覽器開啟）")
        except Exception as exc:
            st.error(f"無法直接讀取澳門海事局網頁（可能因雲端海外 IP 連線逾時或官網限制）：{exc}。請直接瀏覽官方網頁查閱，或於下方匯入真實數據 CSV。")

        st.divider()
        st.subheader("B. 官方多站點真實水質自動連線分析與實測佈點評估")
        st.caption(
            "預設自動連線香港環保署（EPD）最新年份公開海水水質 CSV（免金鑰），亦可一鍵切換河溪水質 CSV、"
            "澳門 data.gov.mo 水質自動監測站 API，或選填自行上傳「波智浮」／手持儀實測 CSV。"
            "提醒：單憑一個浮球的鹽度數據無法準確判斷整個河口鹹淡水交界位置。"
        )

        wq_mode_options = [
            "香港環保署 — 海水水質官方 CSV（自動連線最新年份）",
            "香港環保署 — 河溪水質官方 CSV（含氯化物 / 電導率，自動連線）",
            "澳門環保局 — data.gov.mo 水質自動監測站 API（自動連線）",
            "自行上傳本地真實水質 CSV（選填）",
        ]
        sel_wq_c1, sel_wq_c2 = st.columns([2.2, 1.0])
        wq_source = sel_wq_c1.selectbox("資料來源（開啟分頁即自動連線下載官方數據）", wq_mode_options, index=0, key="wq_source_mode")

        wq_raw = pd.DataFrame()
        src_tag = "marine"
        wq_status_msg = ""

        if wq_source.startswith("香港環保署 — 海水水質"):
            src_tag = "marine"
            years_opt = sel_wq_c2.selectbox("載入最新年數", [1, 2], index=0, key="wq_marine_years")
            with st.spinner("正在自動連線香港環保署下載最新海水水質官方 CSV…"):
                wq_raw, loaded_srcs, epd_errs = cached_fetch_epd_wq("marine", years_to_load=int(years_opt))
            if not wq_raw.empty:
                wq_status_msg = f"已自動連線香港環保署官方海水水質 CSV：{'、'.join(loaded_srcs)}（共 {len(wq_raw)} 列）"
            else:
                st.error("無法自動連線香港環保署海水水質 CSV：" + ("；".join(epd_errs)[:200] or "請檢查網路連線"))

        elif wq_source.startswith("香港環保署 — 河溪水質"):
            src_tag = "river"
            years_opt = sel_wq_c2.selectbox("載入最新年數", [1, 2], index=0, key="wq_river_years")
            with st.spinner("正在自動連線香港環保署下載最新河溪水質官方 CSV…"):
                wq_raw, loaded_srcs, epd_errs = cached_fetch_epd_wq("river", years_to_load=int(years_opt))
            if not wq_raw.empty:
                wq_status_msg = f"已自動連線香港環保署官方河溪水質 CSV：{'、'.join(loaded_srcs)}（共 {len(wq_raw)} 列）"
            else:
                st.error("無法自動連線香港環保署河溪水質 CSV：" + ("；".join(epd_errs)[:200] or "請檢查網路連線"))

        elif wq_source.startswith("澳門環保局"):
            src_tag = "dspa"
            shared_token = st.session_state.get("ai_dspa_token", "")
            inline_token = sel_wq_c2.text_input(
                "data.gov.mo 金鑰（選填）",
                value=shared_token,
                type="password",
                help="若 API 回應需授權，請填入 data.gov.mo APPCODE。",
                key="wq_dspa_token_inline",
            )
            try:
                with st.spinner("正在自動連線澳門 data.gov.mo 水質自動監測站 API…"):
                    wq_raw, dspa_msg = cached_fetch_dspa_raw(inline_token.strip())
                if not wq_raw.empty:
                    wq_status_msg = f"已自動連線澳門 data.gov.mo：{dspa_msg}"
                else:
                    st.warning(f"澳門 data.gov.mo 暫未取得資料：{dspa_msg}")
            except Exception as exc:
                st.error(f"連線澳門 data.gov.mo API 失敗：{exc}（若官網要求授權金鑰，請於右上欄填入後重試，或改選香港環保署官方 CSV）")

        else:
            src_tag = "upload"
            sel_wq_c2.caption("支援含站點、日期、鹽度/氯化物/EC 之 CSV")
            wq_file = st.file_uploader("匯入真實水質／鹽度 CSV 檔案", type=["csv"], key="wq_upload")
            if wq_file is not None:
                try:
                    wq_raw = read_csv_bytes(wq_file.getvalue())
                    wq_status_msg = f"已匯入本地檔案 `{wq_file.name}`（共 {len(wq_raw)} 列）"
                except Exception as exc:
                    st.error(f"解析上傳水質 CSV 失敗：{exc}")

        if not wq_raw.empty:
            try:
                st.success("✅ " + wq_status_msg)
                wq_cols = list(wq_raw.columns)

                # 官方海水／河溪資料提供「水質管制區」與「水層深度」快速篩選（預設聚焦鄰近澳門／珠江口之表層水域）
                wcz_col = detect_column(wq_cols, ["水質管制區", "water control zone"])
                depth_col = detect_column(wq_cols, ["深度", "depth"])
                filtered_raw = wq_raw.copy()

                if wcz_col or depth_col:
                    f_c1, f_c2 = st.columns([2.0, 1.0])
                    if wcz_col:
                        all_wcz = sorted(filtered_raw[wcz_col].dropna().astype(str).str.strip().unique().tolist())
                        pref_wcz = (
                            [z for z in ["后海灣", "西部緩衝區"] if z in all_wcz]
                            if src_tag == "river"
                            else [z for z in ["后海灣", "西北水域"] if z in all_wcz]
                        )
                        default_wcz = pref_wcz or all_wcz[:2]
                        sel_wcz = f_c1.multiselect(
                            "篩選水質管制區（預設鄰近珠江口／澳門一側）",
                            all_wcz,
                            default=default_wcz,
                            key=f"wq_wcz_{src_tag}",
                        )
                        if sel_wcz:
                            filtered_raw = filtered_raw[filtered_raw[wcz_col].astype(str).str.strip().isin(sel_wcz)]
                    if depth_col:
                        all_depths = sorted(filtered_raw[depth_col].dropna().astype(str).str.strip().unique().tolist())
                        default_depths = [d for d in ["面層", "Surface"] if d in all_depths] or all_depths[:1]
                        sel_depths = f_c2.multiselect(
                            "篩選水層深度（浮球監測對應面層）",
                            all_depths,
                            default=default_depths,
                            key=f"wq_depth_{src_tag}",
                        )
                        if sel_depths:
                            filtered_raw = filtered_raw[filtered_raw[depth_col].astype(str).str.strip().isin(sel_depths)]

                if filtered_raw.empty:
                    st.warning("目前篩選條件下無資料，請調整上方水質管制區或水層深度。")
                else:
                    st.caption(f"篩選後 {len(filtered_raw)} 列｜欄位：{wq_cols}")
                    c_map1, c_map2, c_map3, c_map4 = st.columns(4)
                    det_st = detect_column(wq_cols, ["監測站", "站", "station", "location", "地區"]) or wq_cols[0]
                    det_tm = detect_column(wq_cols, ["日期時間", "日期", "時間", "date", "time"]) or "無"
                    if src_tag == "river":
                        det_val = detect_column(wq_cols, ["氯化物", "chloride", "鹽度", "salinity", "電導率", "conductivity", "ec"]) or wq_cols[-1]
                    else:
                        det_val = detect_column(wq_cols, ["鹽度", "salinity", "氯化物", "chloride", "cl", "電導率", "conductivity", "ec"]) or wq_cols[-1]
                    det_unit = detect_wq_unit(det_val)
                    unit_choices = ["PSU (實用鹽度)", "mg/L (氯化物 Cl⁻)", "mS/cm (電導率 EC25)", "µS/cm (電導率 EC25)"]

                    st_col = c_map1.selectbox("站點欄位", wq_cols, index=wq_cols.index(det_st), key=f"wq_st_{src_tag}")
                    tm_opts = ["無"] + wq_cols
                    tm_col = c_map2.selectbox("時間欄位", tm_opts, index=tm_opts.index(det_tm) if det_tm in tm_opts else 0, key=f"wq_tm_{src_tag}")
                    val_col = c_map3.selectbox("鹹度/鹽度/電導率數值欄位", wq_cols, index=wq_cols.index(det_val), key=f"wq_val_{src_tag}")
                    unit_type = c_map4.selectbox(
                        "原始欄位單位",
                        unit_choices,
                        index=unit_choices.index(det_unit) if det_unit in unit_choices else 0,
                        key=f"wq_unit_{src_tag}",
                    )

                    # 若同時選取多個水層深度，自動標註於站名避免折線圖跨層交錯
                    station_series = filtered_raw[st_col].astype(str).str.strip()
                    if depth_col and filtered_raw[depth_col].astype(str).str.strip().nunique() > 1:
                        station_series = station_series + " (" + filtered_raw[depth_col].astype(str).str.strip() + ")"

                    wq_work = pd.DataFrame({
                        "station": station_series,
                        "timestamp": parse_flexible_datetime(filtered_raw, tm_col) if tm_col != "無" else pd.NaT,
                        "salinity_psu": convert_to_psu(filtered_raw[val_col], unit_type),
                    }).dropna(subset=["station", "salinity_psu"])

                    if wq_work.empty:
                        st.error("選取的欄位沒有可轉換的有效數值（註：低於檢出限如 '<10' 之紀錄不予估算填補）。")
                    else:
                        summary_df = analyze_real_stations(
                            wq_work,
                            station_col="station",
                            time_col="timestamp" if tm_col != "無" else None,
                            psu_col="salinity_psu",
                            cl_threshold_mg_l=cl_thresh,
                        )
                        st.markdown("#### 真實監測站統計與實測佈點優先序（依實測鹽度擺幅與閾值穿越排序）")
                        st.dataframe(summary_df)
                        st.download_button(
                            "📥 下載官方多站點佈點評估統計 (CSV)",
                            summary_df.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"bozhifu_official_wq_summary_{src_tag}.csv",
                            mime="text/csv",
                        )

                        s_chart = (
                            alt.Chart(summary_df.head(25))
                            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#0284c7")
                            .encode(
                                x=alt.X("站點名稱:N", sort="-y"),
                                y=alt.Y("實測擺幅 ΔS (PSU):Q", title="實測鹽度擺幅 ΔS (PSU)"),
                                tooltip=list(summary_df.columns),
                            )
                            .properties(height=280, title="各官方監測站鹽度擺幅比較（前 25 站）")
                            .interactive()
                        )
                        st.altair_chart(s_chart, theme="streamlit")

                        if tm_col != "無" and wq_work["timestamp"].notna().any():
                            ordered_stations = summary_df["站點名稱"].tolist() or sorted(wq_work["station"].unique().tolist())
                            pick_stations = st.multiselect(
                                "選擇站點繪製真實鹽度時間序列（預設前 4 名擺幅最大站點）",
                                ordered_stations,
                                default=ordered_stations[:4],
                                key=f"wq_pick_{src_tag}",
                            )
                            sub = wq_work[wq_work["station"].isin(pick_stations)].dropna(subset=["timestamp"])
                            if not sub.empty:
                                ts_chart = (
                                    alt.Chart(sub)
                                    .mark_line(point=True)
                                    .encode(
                                        x=alt.X("timestamp:T", title="採樣/觀測時間"),
                                        y=alt.Y("salinity_psu:Q", title="換算鹽度 (PSU)"),
                                        color=alt.Color("station:N", title="測站"),
                                        tooltip=["station", alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M"), alt.Tooltip("salinity_psu:Q", format=".3f")],
                                    )
                                    .properties(height=340, title="官方真實站點鹽度時間序列")
                                )
                                rule = alt.Chart(pd.DataFrame({"y": [thresh_psu]})).mark_rule(color="#dc2626", strokeDash=[5, 5]).encode(y="y:Q")
                                st.altair_chart((ts_chart + rule).interactive(), theme="streamlit")

                                if "tide_session_hist" in st.session_state and len(pick_stations) == 1:
                                    th = st.session_state["tide_session_hist"]
                                    if th.groupby("station")["timestamp"].nunique().max() >= 2:
                                        with st.expander("與 Tab 1 已累積真實潮汐曲線進行時間對齊疊圖"):
                                            t_st = st.selectbox("選擇參考潮汐測站", sorted(th["station"].unique().tolist()), key=f"wq_tide_st_{src_tag}")
                                            t_sub = th[th["station"] == t_st][["timestamp", "height_m"]].copy()
                                            t_sub["timestamp"] = t_sub["timestamp"].astype("datetime64[ns]")
                                            t_sub = t_sub.sort_values("timestamp")
                                            s_sub = sub[["timestamp", "salinity_psu"]].copy()
                                            s_sub["timestamp"] = s_sub["timestamp"].astype("datetime64[ns]")
                                            s_sub = s_sub.sort_values("timestamp")
                                            merged = pd.merge_asof(
                                                s_sub, t_sub, on="timestamp", direction="nearest", tolerance=pd.Timedelta("60min")
                                            ).dropna(subset=["height_m"])
                                            if len(merged) >= 2:
                                                base = alt.Chart(merged).encode(x=alt.X("timestamp:T", title="對齊時間"))
                                                l_s = base.mark_line(color="#0284c7", point=True).encode(y=alt.Y("salinity_psu:Q", title="鹽度 (PSU)"))
                                                l_t = base.mark_line(color="#64748b", strokeDash=[4, 4]).encode(y=alt.Y("height_m:Q", title="潮高 (m)"))
                                                st.altair_chart(alt.layer(l_s, l_t).resolve_scale(y="independent").properties(height=320).interactive(), theme="streamlit")
                                            else:
                                                st.caption("兩組真實數據的時間範圍重疊筆數不足（需 60 分鐘內對齊至少 2 筆）。")
            except Exception as exc:
                st.error(f"分析官方水質數據失敗：{exc}")
        elif src_tag == "upload":
            st.info("請選擇要上傳的真實水質 CSV 檔案，或切換回上方官方自動連線來源。")

    # ================================================================
    # Tab 3: UNESCO PSS-78 鹽度換算、溫度補償與感測器實測校準
    # ================================================================
    with tab3:
        st.subheader("單點電導率 → 溫度補償 EC25 → 實用鹽度與氯離子換算")
        c_in1, c_in2 = st.columns(2)
        ec_in = c_in1.number_input("實測電導率 EC (mS/cm)", min_value=0.0, max_value=80.0, value=1.413, step=0.1, format="%.3f")
        temp_in = c_in2.number_input("實測水溫 T (°C)", min_value=0.0, max_value=40.0, value=25.0, step=0.5)
        ec25 = ec_to_ec25(ec_in, temp_in)
        sal = pss78_salinity(ec_in, temp_in)
        cl_est = salinity_to_chloride_mg_l(sal)

        m1, m2, m3 = st.columns(3)
        m1.metric("折算 EC25 (25°C)", f"{ec25:.3f} mS/cm")
        m2.metric("實用鹽度 (PSS-78)", f"{sal:.3f} PSU")
        m3.metric("估算氯離子 Cl⁻", f"{cl_est:.1f} mg/L")
        if sal < 2.0:
            st.caption("⚠️ 目前鹽度 < 2 PSU，低於標準 PSS-78 官方適用下限；系統已採平滑歸零處理，建議現場搭配 KCl 標準液標定修正。")

        st.markdown("#### 標準液與參考點對照表 (25°C)")
        st.dataframe(build_calibration_table())

        st.divider()
        st.subheader("批次換算與第三階段感測器校準誤差驗證（上傳真實實驗 CSV）")
        cal_file = st.file_uploader("上傳感測器實測 CSV（含電導率與水溫；若含標準儀器參考值可同步計算 RMSE/MAE/Bias/R²）", type=["csv"], key="cal_upload")
        if cal_file is not None:
            try:
                cal_raw = read_csv_bytes(cal_file.getvalue())
                cc = list(cal_raw.columns)
                k1, k2, k3, k4 = st.columns(4)
                ec_col = k1.selectbox("電導率欄位", cc)
                ec_unit = k2.selectbox("電導率單位", ["mS/cm", "µS/cm"])
                t_col = k3.selectbox("水溫欄位 (°C)", cc)
                ref_col = k4.selectbox("標準儀器參考鹽度欄位 (PSU，可選)", ["無"] + cc)

                ec_vals = clean_numeric_series(cal_raw[ec_col]) / (1000.0 if ec_unit == "µS/cm" else 1.0)
                t_vals = clean_numeric_series(cal_raw[t_col])
                res_df = cal_raw.copy()
                res_df["EC25_mS_cm"] = [round(ec_to_ec25(e, t), 4) if np.isfinite(e) and np.isfinite(t) else np.nan for e, t in zip(ec_vals, t_vals)]
                res_df["Salinity_PSU"] = [round(pss78_salinity(e, t), 4) if np.isfinite(e) and np.isfinite(t) else np.nan for e, t in zip(ec_vals, t_vals)]
                res_df["Est_Chloride_mg_L"] = [round(salinity_to_chloride_mg_l(s), 1) if np.isfinite(s) else np.nan for s in res_df["Salinity_PSU"]]

                if ref_col != "無":
                    ref_vals = clean_numeric_series(cal_raw[ref_col])
                    met = calc_metrics(ref_vals.to_numpy(), res_df["Salinity_PSU"].to_numpy())
                    st.success(f"對照筆數 n={met['n']}｜RMSE = {met['RMSE']:.4f} PSU｜MAE = {met['MAE']:.4f} PSU｜Bias = {met['Bias']:+.4f} PSU｜R² = {met['R2']:.4f}")

                st.dataframe(res_df.head(50))
                st.download_button(
                    "📥 下載批次換算結果 CSV",
                    res_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="bozhifu_salinity_converted.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"批次換算失敗：{exc}")

    # ================================================================
    # Tab 4: 雙能源自給自足評估（實時太陽輻射快照 + 實測數據輸入）
    # ================================================================
    with tab4:
        st.subheader("A. 香港天文台即時太陽輻射快照（參考端點，非整日累積日照）")
        try:
            sol_bytes, sol_enc = cached_fetch_bytes(HKO_SOLAR_CSV_URL)
            sol_raw = read_csv_bytes(sol_bytes, sol_enc)
            sol_df, sol_map = normalize_solar_df(sol_raw)
            if sol_df.empty:
                st.warning(f"已下載太陽輻射 CSV，但無法自動辨識欄位（實際欄位：{list(sol_raw.columns)}）。")
            else:
                latest_sol = sol_df.sort_values("timestamp").groupby("station", as_index=False).tail(1)
                st.caption(f"最新觀測時間：{latest_sol['timestamp'].max():%Y-%m-%d %H:%M}（註：此為即時 W/m² 參考值；每日能量評估請用下方「實測日照 CSV 積分」或當地氣象統計值）")
                st.dataframe(latest_sol[["station", "timestamp", "global_wm2", "direct_wm2", "diffuse_wm2"]])
        except Exception as exc:
            st.warning(f"無法連線太陽輻射參考端點（{HKO_SOLAR_CSV_URL}）：{exc}。可改用下方自行輸入或上傳實測太陽輻射 CSV。")

        st.divider()
        st.subheader("B. 匯入真實多日太陽輻射 CSV 自動積分計算等效日照時數 (PSH)")
        sol_upload = st.file_uploader("上傳太陽輻射時間序列 CSV（含時間與 W/m²）", type=["csv"], key="solar_upload")
        real_daily_psh = pd.DataFrame()
        default_psh = 2.5
        if sol_upload is not None:
            try:
                sr = read_csv_bytes(sol_upload.getvalue())
                scols = list(sr.columns)
                s1, s2 = st.columns(2)
                st_time_col = s1.selectbox("時間欄位", scols, key="sol_t")
                st_wm2_col = s2.selectbox("全域輻射欄位 (W/m²)", scols, key="sol_w")
                real_daily_psh = integrate_daily_psh(sr, st_time_col, st_wm2_col)
                if not real_daily_psh.empty:
                    default_psh = float(real_daily_psh["psh_h"].mean())
                    st.success(f"已完成 {len(real_daily_psh)} 日真實輻射梯形積分，平均等效日照時數 = {default_psh:.3f} h/天")
                    st.dataframe(real_daily_psh)
                else:
                    st.warning("無法積分出有效日期（請確認每日本地時間至少有 2 筆相鄰輻射紀錄）。")
            except Exception as exc:
                st.error(f"讀取太陽輻射 CSV 失敗：{exc}")

        st.divider()
        st.subheader("C. 硬體實測功率輸入與雙能源確定性收支計算")
        p1, p2, p3 = st.columns(3)
        solar_w = p1.number_input("太陽能板額定功率 (W)", min_value=0.0, max_value=100.0, value=5.0, step=0.5)
        peak_sun = p1.number_input("有效等效日照時數 (h/天，來源見上方)", min_value=0.0, max_value=10.0, value=min(10.0, max(0.0, round(default_psh, 2))), step=0.25)
        solar_derating = p1.slider("太陽能系統折減係數（鹽霧/傾角/充電損耗）", 0.10, 0.90, 0.50, step=0.05)

        wave_mw = p2.number_input("水波發電實測平均輸出 (mW，填寫水槽測試值)", min_value=0.0, max_value=2000.0, value=60.0, step=10.0)
        wave_eff = p2.slider("整流＋穩壓＋充電綜合效率", 0.10, 0.95, 0.70, step=0.05)
        batt_v = p2.number_input("電池標稱電壓 (V)", min_value=1.2, max_value=24.0, value=3.2, step=0.1)
        batt_ah = p2.number_input("電池容量 (Ah)", min_value=0.5, max_value=100.0, value=6.0, step=0.5)

        comm = p3.selectbox("無線通信模組", list(COMM_SPECS.keys()))
        upload = p3.selectbox("上傳策略（對應第二階段對照實驗）", list(UPLOAD_RATIOS.keys()), format_func=lambda k: UPLOAD_LABELS[k])
        sample_min = p3.number_input("採樣間隔 (分鐘)", min_value=1, max_value=120, value=10, step=1)
        always_on = p3.checkbox("對照反例：感測器常開（未接 MOSFET 斷電）", value=False)

        res = evaluate_power_budget(
            solar_w=solar_w, peak_sun_h=peak_sun, solar_derating=solar_derating,
            wave_avg_mw=wave_mw, wave_eff=wave_eff,
            batt_v=batt_v, batt_ah=batt_ah, batt_usable_frac=0.80,
            sleep_mw=0.5, sample_interval_min=int(sample_min),
            sensor_power_mw=150.0, sensor_on_s=3.0,
            sensor_always_on=always_on, comm_mode=comm, upload_mode=upload,
        )

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("日均總發電 (保守淨額)", f"{res['total_in_Wh']:.3f} Wh")
        k2.metric("日均總耗電 (含損耗)", f"{res['load_gross_Wh']:.4f} Wh")
        k3.metric("每日能量餘裕", f"{res['net_margin_Wh']:+.3f} Wh")
        k4.metric("純電池續航 (完全無光無浪)", f"{res['autonomy_days']:.1f} 天")

        bal_df = pd.DataFrame({
            "項目": ["太陽能淨入", "水波能淨入", "系統日總耗"],
            "Wh/天": [res["solar_Wh"], res["wave_Wh"], res["load_gross_Wh"]],
        })
        bal_chart = (
            alt.Chart(bal_df)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("項目:N", sort=None),
                y=alt.Y("Wh/天:Q", title="能量 (Wh / 天)"),
                color=alt.Color("項目:N", scale=alt.Scale(domain=["太陽能淨入", "水波能淨入", "系統日總耗"], range=["#f59e0b", "#0284c7", "#ef4444"]), legend=None),
                tooltip=["項目", alt.Tooltip("Wh/天:Q", format=".4f")],
            )
            .properties(height=280, title="每日確定性收支平衡")
        )
        st.altair_chart(bal_chart, theme="streamlit")

        st.markdown(f"#### {comm} 三種上傳策略耗電對照表（第二階段實驗）")
        cmp_rows = []
        for mode in ["all", "rule", "ai"]:
            r = evaluate_power_budget(
                solar_w=solar_w, peak_sun_h=peak_sun, solar_derating=solar_derating,
                wave_avg_mw=wave_mw, wave_eff=wave_eff,
                batt_v=batt_v, batt_ah=batt_ah, batt_usable_frac=0.80,
                sleep_mw=0.5, sample_interval_min=int(sample_min),
                sensor_power_mw=150.0, sensor_on_s=3.0,
                sensor_always_on=always_on, comm_mode=comm, upload_mode=mode,
            )
            cmp_rows.append({
                "上傳策略": UPLOAD_LABELS[mode],
                "休眠耗電 (mWh/天)": r["sleep_mWh"],
                "感測耗電 (mWh/天)": r["sensor_mWh"],
                "通信耗電 (mWh/天)": r["comm_mWh"],
                "含損耗日總耗 (Wh/天)": r["load_gross_Wh"],
                "無光無浪續航 (天)": r["autonomy_days"],
            })
        st.dataframe(pd.DataFrame(cmp_rows))

        if not real_daily_psh.empty:
            soc_df = replay_real_soc(
                real_daily_psh,
                solar_w=solar_w, solar_derating=solar_derating,
                wave_avg_mw=wave_mw, wave_eff=wave_eff,
                load_gross_wh=res["load_gross_Wh"], batt_total_wh=batt_v * batt_ah,
            )
            st.markdown("#### 真實太陽輻射日期序列之電池 SOC 回放")
            soc_chart = (
                alt.Chart(soc_df)
                .mark_line(point=True, color="#10b981")
                .encode(
                    x=alt.X("date:N", title="真實日期"),
                    y=alt.Y("soc_pct:Q", scale=alt.Scale(domain=[0, 100]), title="電池 SOC (%)"),
                    tooltip=["date", "psh_h", "solar_Wh", "wave_Wh", "load_Wh", "soc_pct"],
                )
                .properties(height=280)
                .interactive()
            )
            st.altair_chart(soc_chart, theme="streamlit")

    # ================================================================
    # Tab 5: AI 預測與警示提示（由官方網站自動下載資料並執行預測）
    # ================================================================
    with tab5:
        st.subheader("官方網站資料自動下載、AI 短期預測與風險警示")
        st.caption("直接自香港天文台、香港海事處、澳門海事及水務局及澳門 data.gov.mo 擷取最新資料，結合本機累積序列執行融合預測與分級提示。")

        # 初始化本機與工作階段累積歷史
        if "ai_tide_res_hist" not in st.session_state:
            st.session_state["ai_tide_res_hist"] = _load_local_csv(
                AI_TIDE_HIST_PATH, ["station_code", "timestamp", "obs_m", "astro_m", "residual_m"]
            )
        if "ai_sal_hist" not in st.session_state:
            st.session_state["ai_sal_hist"] = _load_local_csv(
                AI_SAL_HIST_PATH, ["timestamp", "cl_mg_l", "source", "note"]
            )

        c_ai1, c_ai2, c_ai3, c_ai4 = st.columns([1.4, 1.0, 1.0, 1.2])
        station_codes = list(HKO_ASTRO_STATIONS.keys())
        sel_code = c_ai1.selectbox(
            "基準潮汐觀測／預報站（近澳門優先）",
            station_codes,
            format_func=lambda k: f"{HKO_ASTRO_STATIONS[k]['zh']} ({k})",
            key="ai_station_code",
        )
        surge_thresh = c_ai2.slider("潮位增水殘差預警 Δh (m)", 0.20, 1.50, 0.50, step=0.05, key="ai_surge_thresh")
        tide_warn = c_ai3.slider("高潮警戒水位 (m)", 1.80, 4.00, 2.60, step=0.05, key="ai_tide_warn")
        dspa_token = c_ai4.text_input(
            "data.gov.mo 金鑰（選填）",
            value="",
            type="password",
            help="若澳門環保局 API 要求授權金鑰，可在此填入以自動下載水質自動站資料。",
            key="ai_dspa_token",
        )

        btn_c1, btn_c2, _ = st.columns([1.3, 1.3, 3.0])
        if btn_c1.button("🔄 立即重新向官網下載並預測", key="btn_ai_refresh"):
            st.cache_data.clear()
            st.rerun()
        if btn_c2.button("🗑️ 清除本機 AI 歷史紀錄", key="btn_ai_clear"):
            st.session_state["ai_tide_res_hist"] = pd.DataFrame(columns=["station_code", "timestamp", "obs_m", "astro_m", "residual_m"])
            st.session_state["ai_sal_hist"] = pd.DataFrame(columns=["timestamp", "cl_mg_l", "source", "note"])
            _save_local_csv(st.session_state["ai_tide_res_hist"], AI_TIDE_HIST_PATH)
            _save_local_csv(st.session_state["ai_sal_hist"], AI_SAL_HIST_PATH)
            st.rerun()

        # ---------- 1) 從官方網站下載各項資料 ----------
        source_status_rows: List[Dict[str, str]] = []
        now_dt = now_macau_naive()
        tmr_dt = now_dt + pd.Timedelta(days=1)

        # (a) 香港天文台 + 香港海事處實時潮汐 CSV
        obs_frames: List[pd.DataFrame] = []
        for src_label, src_url in [("香港天文台", HKO_TIDE_CSV_URL), ("香港海事處", MD_TIDE_CSV_URL)]:
            try:
                b, enc = cached_fetch_bytes(src_url)
                df_norm, _ = normalize_tide_df(read_csv_bytes(b, enc), src_label)
                if not df_norm.empty:
                    obs_frames.append(df_norm)
                    source_status_rows.append({"官方來源": f"{src_label}實時潮汐 CSV", "狀態": "已連線", "摘要": f"{len(df_norm)} 筆（{df_norm['station'].nunique()} 站，最新 {df_norm['timestamp'].max():%m-%d %H:%M}）"})
                else:
                    source_status_rows.append({"官方來源": f"{src_label}實時潮汐 CSV", "狀態": "格式異常", "摘要": "未辨識到有效潮高欄位"})
            except Exception as exc:
                source_status_rows.append({"官方來源": f"{src_label}實時潮汐 CSV", "狀態": "連線失敗", "摘要": str(exc)[:100]})
        obs_all_df = pd.concat(obs_frames, ignore_index=True) if obs_frames else pd.DataFrame(columns=["source", "station", "timestamp", "height_m"])

        # (b) 香港天文台 HHOT（每小時天文潮）與 HLT（高低潮時刻表）
        hhot_parts: List[pd.DataFrame] = []
        hlt_parts: List[pd.DataFrame] = []
        astro_errors: List[str] = []
        for dt_target in (now_dt, tmr_dt):
            common_params = [
                ("rformat", "json"),
                ("lang", "en"),
                ("station", sel_code),
                ("year", str(dt_target.year)),
                ("month", str(dt_target.month)),
                ("day", str(dt_target.day)),
            ]
            try:
                h_json = cached_fetch_json(HKO_OPENDATA_URL, tuple([("dataType", "HHOT")] + common_params))
                h_df = parse_hko_hhot_df(h_json, dt_target.year)
                if not h_df.empty:
                    hhot_parts.append(h_df)
            except Exception as exc:
                astro_errors.append(f"HHOT {dt_target:%m-%d}: {exc}")
            try:
                l_json = cached_fetch_json(HKO_OPENDATA_URL, tuple([("dataType", "HLT")] + common_params))
                l_df = parse_hko_hlt_df(l_json, dt_target.year)
                if not l_df.empty:
                    hlt_parts.append(l_df)
            except Exception as exc:
                astro_errors.append(f"HLT {dt_target:%m-%d}: {exc}")

        hhot_df = (
            pd.concat(hhot_parts, ignore_index=True).drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
            if hhot_parts else pd.DataFrame(columns=["timestamp", "astro_m"])
        )
        hlt_df = (
            pd.concat(hlt_parts, ignore_index=True).drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
            if hlt_parts else pd.DataFrame(columns=["timestamp", "astro_m", "tide_type"])
        )
        if not hhot_df.empty or not hlt_df.empty:
            source_status_rows.append({"官方來源": f"天文台天文潮 HHOT/HLT ({sel_code})", "狀態": "已連線", "摘要": f"HHOT {len(hhot_df)} 筆｜HLT {len(hlt_df)} 筆"})
        else:
            source_status_rows.append({"官方來源": f"天文台天文潮 HHOT/HLT ({sel_code})", "狀態": "連線失敗", "摘要": "；".join(astro_errors)[:100] or "無資料"})

        # (c) 香港天文台警告、當前天氣、9 日預報
        warnings_dict: Dict[str, Any] = {}
        current_wx: Dict[str, Any] = {}
        forecast9d_dict: Dict[str, Any] = {}
        wx_ok = 0
        wx_err = ""
        for key_name, dtype in [("warnings", "warnsum"), ("current", "rhrread"), ("fnd", "fnd")]:
            try:
                payload = cached_fetch_json(HKO_WEATHER_URL, (("dataType", dtype), ("lang", "tc")))
                if key_name == "warnings":
                    warnings_dict = payload
                elif key_name == "current":
                    current_wx = payload
                else:
                    forecast9d_dict = payload
                wx_ok += 1
            except Exception as exc:
                wx_err = str(exc)[:80]
        if wx_ok > 0:
            active_wc = sum(1 for v in warnings_dict.values() if isinstance(v, dict) and v.get("code"))
            source_status_rows.append({"官方來源": "天文台天氣與警告 API", "狀態": "已連線", "摘要": f"已同步 {wx_ok}/3 項｜生效警告 {active_wc} 項"})
        else:
            source_status_rows.append({"官方來源": "天文台天氣與警告 API", "狀態": "連線失敗", "摘要": wx_err})

        # (d) 香港天文台太陽總輻射快照
        ai_solar_df = pd.DataFrame(columns=["station", "timestamp", "global_wm2"])
        try:
            sb, senc = cached_fetch_bytes(HKO_SOLAR_CSV_URL)
            ai_solar_df, _ = normalize_solar_df(read_csv_bytes(sb, senc))
            if not ai_solar_df.empty:
                latest_sol_ai = ai_solar_df.sort_values("timestamp").groupby("station", as_index=False).tail(1)
                ai_solar_df = latest_sol_ai
                source_status_rows.append({"官方來源": "天文台太陽輻射 CSV", "狀態": "已連線", "摘要": f"{len(ai_solar_df)} 站｜平均 {ai_solar_df['global_wm2'].mean():.0f} W/m²"})
            else:
                source_status_rows.append({"官方來源": "天文台太陽輻射 CSV", "狀態": "格式異常", "摘要": "未辨識輻射欄位"})
        except Exception as exc:
            source_status_rows.append({"官方來源": "天文台太陽輻射 CSV", "狀態": "連線失敗", "摘要": str(exc)[:100]})

        # (e) 澳門海事及水務局供澳原水鹹度公告頁
        dsama_info: Optional[Dict[str, Any]] = None
        try:
            mb, menc = cached_fetch_bytes(MO_SALINITY_PAGE_URL)
            m_html = decode_http_bytes(mb, menc)
            dsama_info = extract_macau_salinity_range(m_html)
            if dsama_info:
                source_status_rows.append({"官方來源": "澳門海事局原水鹹度公告", "狀態": "已連線", "摘要": f"{dsama_info['min_mg_l']:.0f}–{dsama_info['max_mg_l']:.0f} mg/L（{dsama_info['date_text']}）"})
                new_sal = pd.DataFrame([{
                    "timestamp": dsama_info["timestamp"],
                    "cl_mg_l": dsama_info["max_mg_l"],
                    "source": "澳門 DSAMA 公告",
                    "note": f"{dsama_info['min_mg_l']:.0f}-{dsama_info['max_mg_l']:.0f} mg/L ({dsama_info['date_text']})",
                }])
                st.session_state["ai_sal_hist"] = merge_ai_sal_history(st.session_state["ai_sal_hist"], new_sal)
                _save_local_csv(st.session_state["ai_sal_hist"], AI_SAL_HIST_PATH)
            else:
                source_status_rows.append({"官方來源": "澳門海事局原水鹹度公告", "狀態": "需核對格式", "摘要": "已載入網頁但未匹配到數值區間"})
        except Exception as exc:
            source_status_rows.append({"官方來源": "澳門海事局原水鹹度公告", "狀態": "連線受限", "摘要": str(exc)[:100]})

        # (f) 澳門 data.gov.mo 水質自動監測站 API
        try:
            dspa_df, dspa_msg = fetch_dspa_api_records(token=dspa_token)
            if not dspa_df.empty:
                source_status_rows.append({"官方來源": "澳門 data.gov.mo 水質 API", "狀態": "已連線", "摘要": dspa_msg})
                st.session_state["ai_sal_hist"] = merge_ai_sal_history(st.session_state["ai_sal_hist"], dspa_df)
                _save_local_csv(st.session_state["ai_sal_hist"], AI_SAL_HIST_PATH)
            else:
                source_status_rows.append({"官方來源": "澳門 data.gov.mo 水質 API", "狀態": "需金鑰或格式確認", "摘要": dspa_msg[:110]})
        except Exception as exc:
            source_status_rows.append({"官方來源": "澳門 data.gov.mo 水質 API", "狀態": "連線受限", "摘要": f"{str(exc)[:85]}（若需授權請填入上方金鑰）"})

        with st.expander("展開官方資料來源連線狀態", expanded=False):
            st.dataframe(pd.DataFrame(source_status_rows))

        # ---------- 2) 配對選定站點實測潮高並更新殘差歷史 ----------
        st_meta = HKO_ASTRO_STATIONS[sel_code]
        obs_station_name = f"{st_meta['zh']} ({sel_code})"
        obs_ts: Optional[pd.Timestamp] = None
        obs_h: Optional[float] = None
        if not obs_all_df.empty:
            latest_obs = obs_all_df.sort_values("timestamp").groupby(["source", "station"], as_index=False).tail(1)
            mask = (
                latest_obs["station"].str.contains(st_meta["zh"], case=False, na=False)
                | latest_obs["station"].str.contains(st_meta["en"], case=False, na=False)
            )
            matched = latest_obs[mask]
            pick_row = matched.iloc[-1] if not matched.empty else latest_obs.iloc[0]
            obs_station_name = f"{pick_row['station']} ({pick_row['source']})"
            obs_ts = pd.Timestamp(pick_row["timestamp"]).tz_localize(None)
            obs_h = float(pick_row["height_m"])

        # 先試算當前殘差，若有效則寫入歷史供趨勢回歸使用
        prelim_fc = predict_tide_24h(
            obs_station_name, obs_ts, obs_h, sel_code, st.session_state["ai_tide_res_hist"], hhot_df, hlt_df
        )
        if obs_ts is not None and np.isfinite(prelim_fc["residual_m"]) and np.isfinite(prelim_fc["astro_now_m"]):
            new_res_row = pd.DataFrame([{
                "station_code": sel_code,
                "timestamp": obs_ts,
                "obs_m": round(float(obs_h), 3),
                "astro_m": round(float(prelim_fc["astro_now_m"]), 3),
                "residual_m": round(float(prelim_fc["residual_m"]), 3),
            }])
            st.session_state["ai_tide_res_hist"] = merge_ai_tide_history(st.session_state["ai_tide_res_hist"], new_res_row)
            _save_local_csv(st.session_state["ai_tide_res_hist"], AI_TIDE_HIST_PATH)

        # ---------- 3) 執行 AI 預測與風險提示 ----------
        tide_fc = predict_tide_24h(
            obs_station_name, obs_ts, obs_h, sel_code, st.session_state["ai_tide_res_hist"], hhot_df, hlt_df
        )
        sal_fc = predict_salinity_trend(st.session_state["ai_sal_hist"], dsama_info)
        risk_rep = evaluate_ai_risk_and_alerts(
            tide_fc, sal_fc, warnings_dict, forecast9d_dict, ai_solar_df, cl_thresh, surge_thresh, tide_warn
        )

        # ---------- 4) 綜合橫幅與 6 項 KPI ----------
        if risk_rep["score"] is not None:
            if any(a["level"] == "red" for a in risk_rep["alerts"]):
                st.error(f"🔴 AI 綜合警示：{risk_rep['label']}｜鹹潮推進綜合指數：{risk_rep['score']} / 100")
            elif any(a["level"] == "amber" for a in risk_rep["alerts"]):
                st.warning(f"🟡 AI 綜合提示：{risk_rep['label']}｜鹹潮推進綜合指數：{risk_rep['score']} / 100")
            else:
                st.success(f"🟢 AI 綜合評估：{risk_rep['label']}｜鹹潮推進綜合指數：{risk_rep['score']} / 100")
        else:
            st.info("ℹ️ 等待官方資料回應後計算鹹潮推進綜合指數。")

        km1, km2, km3, km4, km5, km6 = st.columns(6)
        km1.metric(
            "官方實測潮高",
            f"{tide_fc['obs_m']:.2f} m" if np.isfinite(tide_fc["obs_m"]) else "--",
            tide_fc["obs_ts"].strftime("%m-%d %H:%M") if tide_fc["obs_ts"] is not None else "待同步",
        )
        km2.metric(
            "氣象增水殘差 Δh",
            f"{tide_fc['residual_m']:+.2f} m" if np.isfinite(tide_fc["residual_m"]) else "--",
            f"天文潮 {tide_fc['astro_now_m']:.2f} m" if np.isfinite(tide_fc["astro_now_m"]) else "待對齊",
        )
        km3.metric(
            "未來 6h 預測峰值",
            f"{tide_fc['peak6_m']:.2f} m" if np.isfinite(tide_fc["peak6_m"]) else "--",
            f"24h 峰值 {tide_fc['peak24_m']:.2f} m" if np.isfinite(tide_fc["peak24_m"]) else "待預測",
        )
        km4.metric(
            "官方鹹度 Cl⁻",
            f"{sal_fc['current_cl']:.0f} mg/L" if np.isfinite(sal_fc["current_cl"]) else "--",
            f"閾值 {cl_thresh:.0f} mg/L",
        )
        km5.metric(
            "24h 鹹潮風險指數",
            f"{risk_rep['score']} / 100" if risk_rep["score"] is not None else "--",
            risk_rep["label"],
        )
        warn_cnt = sum(1 for v in warnings_dict.values() if isinstance(v, dict) and v.get("code"))
        km6.metric(
            "太陽輻射 / 警告",
            f"{ai_solar_df['global_wm2'].mean():.0f} W/m²" if not ai_solar_df.empty else "--",
            f"生效警告 {warn_cnt} 項" if warn_cnt else "無生效警告",
        )

        # ---------- 5) 分級提示與風險因子拆解 ----------
        col_l, col_r = st.columns(2)
        with col_l:
            st.markdown("#### 分級預警與操作提示")
            for al in risk_rep["alerts"]:
                txt = f"**{al['title']}**\n\n{al['body']}"
                if al["level"] == "red":
                    st.error(txt)
                elif al["level"] == "amber":
                    st.warning(txt)
                elif al["level"] == "green":
                    st.success(txt)
                else:
                    st.info(txt)

        with col_r:
            st.markdown("#### AI 鹹潮推進風險因子拆解")
            if risk_rep["score"] is not None:
                st.progress(int(risk_rep["score"]), text=f"綜合風險指數：{risk_rep['score']} / 100")
            st.dataframe(risk_rep["factors"])
            st.caption(
                f"潮位模型：**{tide_fc['mode_label']}**｜鹹度模型：**{sal_fc['mode_label']}**｜"
                f"已累積潮位殘差 {len(st.session_state['ai_tide_res_hist'])} 筆、鹹度紀錄 {len(st.session_state['ai_sal_hist'])} 筆。"
            )

        # ---------- 6) 雙預測視覺化圖表 ----------
        ch_l, ch_r = st.columns(2)
        with ch_l:
            st.markdown(f"#### 未來 24 小時天文潮與 AI 融合潮位預測（{obs_station_name}）")
            fc_df = tide_fc["fc_df"]
            if not fc_df.empty:
                base_t = alt.Chart(fc_df).encode(x=alt.X("timestamp:T", title="預測時間 (UTC+8)"))
                ci_band = base_t.mark_area(opacity=0.18, color="#0B3C5D").encode(
                    y=alt.Y("ci_lo_m:Q", title="潮高 (m)"),
                    y2="ci_hi_m:Q",
                )
                astro_line = base_t.mark_line(strokeDash=[5, 4], color="#1D7A85", strokeWidth=2).encode(
                    y="astro_m:Q",
                    tooltip=[alt.Tooltip("timestamp:T", format="%m-%d %H:%M"), alt.Tooltip("astro_m:Q", title="官方天文潮 (m)", format=".2f")],
                )
                pred_line = base_t.mark_line(color="#0B3C5D", strokeWidth=2.6).encode(
                    y="pred_m:Q",
                    tooltip=[
                        alt.Tooltip("timestamp:T", format="%m-%d %H:%M"),
                        alt.Tooltip("pred_m:Q", title="AI 融合預測 (m)", format=".2f"),
                        alt.Tooltip("astro_m:Q", title="官方天文潮 (m)", format=".2f"),
                        alt.Tooltip("pred_res_m:Q", title="預估殘差 (m)", format="+.2f"),
                    ],
                )
                warn_rule = alt.Chart(pd.DataFrame({"y": [tide_warn]})).mark_rule(color="#C93B3B", strokeDash=[4, 4]).encode(y="y:Q")
                layers = [ci_band, astro_line, pred_line, warn_rule]
                if tide_fc["obs_ts"] is not None and np.isfinite(tide_fc["obs_m"]):
                    obs_pt = alt.Chart(pd.DataFrame([{"timestamp": tide_fc["obs_ts"], "obs_m": tide_fc["obs_m"]}])).mark_point(
                        size=110, filled=True, color="#D9822B", stroke="#ffffff", strokeWidth=1.5
                    ).encode(
                        x="timestamp:T",
                        y="obs_m:Q",
                        tooltip=[alt.Tooltip("timestamp:T", format="%m-%d %H:%M"), alt.Tooltip("obs_m:Q", title="官方實測 (m)", format=".2f")],
                    )
                    layers.append(obs_pt)
                st.altair_chart(alt.layer(*layers).properties(height=340).interactive(), theme="streamlit")
                st.download_button(
                    "📥 匯出未來 24 小時 AI 潮位預測 (CSV)",
                    fc_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name=f"bozhifu_ai_tide_forecast_{sel_code}.csv",
                    mime="text/csv",
                )
            else:
                st.info("暫未取得足夠的官方天文潮預報數據（HHOT）以繪製未來 24 小時曲線。")

        with ch_r:
            st.markdown("#### 官方鹹度／氯化物觀測與短期預測圖")
            if sal_fc["mode"] == "holt":
                h_plot = sal_fc["hist_df"][["timestamp", "cl_mg_l"]].copy()
                h_plot["series"] = "官方觀測 (mg/L)"
                f_plot = sal_fc["fc_df"][["timestamp", "cl_mg_l", "series"]].copy()
                comb_sal = pd.concat([h_plot, f_plot], ignore_index=True)
                sal_chart = (
                    alt.Chart(comb_sal)
                    .mark_line(point=True)
                    .encode(
                        x=alt.X("timestamp:T", title="時間 (UTC+8)"),
                        y=alt.Y("cl_mg_l:Q", title="氯化物 Cl⁻ (mg/L)"),
                        color=alt.Color("series:N", scale=alt.Scale(domain=["官方觀測 (mg/L)", "Holt 短期預測"], range=["#1D7A85", "#D9822B"]), title="序列"),
                        strokeDash=alt.StrokeDash("series:N", scale=alt.Scale(domain=["官方觀測 (mg/L)", "Holt 短期預測"], range=[[1, 0], [5, 4]]), legend=None),
                        tooltip=[alt.Tooltip("timestamp:T", format="%Y-%m-%d %H:%M"), alt.Tooltip("cl_mg_l:Q", format=".1f"), "series"],
                    )
                )
                cl_rule = alt.Chart(pd.DataFrame({"y": [cl_thresh]})).mark_rule(color="#C93B3B", strokeDash=[5, 4]).encode(y="y:Q")
                st.altair_chart((sal_chart + cl_rule).properties(height=340).interactive(), theme="streamlit")
            elif dsama_info is not None:
                rng_df = pd.DataFrame([{
                    "來源": f"澳門供澳原水 ({dsama_info['date_text']})",
                    "下界 (mg/L)": dsama_info["min_mg_l"],
                    "上界 (mg/L)": dsama_info["max_mg_l"],
                }])
                bar_rng = alt.Chart(rng_df).mark_bar(size=60, color="#1D7A85", opacity=0.75, cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                    x=alt.X("來源:N", title=""),
                    y=alt.Y("下界 (mg/L):Q", title="氯化物 Cl⁻ (mg/L)", scale=alt.Scale(domain=[0, max(cl_thresh * 1.25, dsama_info["max_mg_l"] * 1.35)])),
                    y2="上界 (mg/L):Q",
                    tooltip=["來源", "下界 (mg/L)", "上界 (mg/L)"],
                )
                cl_rule = alt.Chart(pd.DataFrame({"y": [cl_thresh]})).mark_rule(color="#C93B3B", strokeDash=[5, 4]).encode(y="y:Q")
                st.altair_chart((bar_rng + cl_rule).properties(height=340), theme="streamlit")
                st.caption("目前累積紀錄少於 3 筆，先呈現最新官方公告區間對照警戒線；累積 ≥3 筆後自動啟用 Holt 趨勢線。")
            else:
                st.info("目前尚未從澳門官方網頁或 data.gov.mo 取得鹹度數值，請確認網路連線或於上方填入 data.gov.mo 金鑰後重試。")

        # ---------- 7) 高低潮時刻表與天氣預報 ----------
        tb_l, tb_r = st.columns(2)
        with tb_l:
            st.markdown("#### 官方未來高低潮時刻表（含 AI 殘差預估）")
            if not tide_fc["hlt_adj"].empty:
                hlt_disp = tide_fc["hlt_adj"].rename(columns={
                    "timestamp": "日期時間 (UTC+8)",
                    "tide_type": "潮型",
                    "astro_m": "天文潮高 (m)",
                    "ai_pred_m": "AI 含殘差預估 (m)",
                })
                st.dataframe(hlt_disp)
            else:
                st.caption("暫無可用之 HKO HLT 高低潮時刻資料。")

        with tb_r:
            st.markdown("#### 官方天氣警告與未來 5 日預報")
            cur_temp = None
            cur_hum = None
            if isinstance(current_wx, dict):
                t_list = current_wx.get("temperature", {}).get("data", [])
                if t_list:
                    pick_t = next((x for x in t_list if "天文台" in str(x.get("place", ""))), t_list[0])
                    cur_temp = pick_t.get("value")
                h_list = current_wx.get("humidity", {}).get("data", [])
                if h_list:
                    cur_hum = h_list[0].get("value")
            if cur_temp is not None or cur_hum is not None:
                st.caption(f"香港天文台目前天氣：氣溫 {cur_temp}°C｜相對濕度 {cur_hum}%")
            w_list = forecast9d_dict.get("weatherForecast") if isinstance(forecast9d_dict, dict) else None
            if isinstance(w_list, list) and w_list:
                wx_rows = [{
                    "日期": re.sub(r"(\d{4})(\d{2})(\d{2})", r"\2/\3", str(d.get("forecastDate", ""))),
                    "天氣概況": d.get("forecastWeather", ""),
                    "氣溫 (°C)": f"{d.get('forecastMintemp', {}).get('value', '')}–{d.get('forecastMaxtemp', {}).get('value', '')}",
                    "風勢": d.get("forecastWind", ""),
                } for d in w_list[:5]]
                st.dataframe(pd.DataFrame(wx_rows))
            else:
                st.caption("暫無可用之 HKO 9 日天氣預報資料。")


if __name__ == "__main__":
    if "--cli" in sys.argv:
        print_cli_report()
    else:
        run_streamlit_app()