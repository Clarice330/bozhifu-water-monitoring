"""
app.py
「波智浮」監測與雙能源評估系統（單一檔案整合版｜零模擬數據）

特點：
  - 完全移除模擬曲線；所有外部連線失敗皆直接顯示錯誤，絕不補入假數據。
  - 讀取香港天文台（HKO）與香港海事處公開實時潮汐 CSV，自動合併歷史檔 data/tide_history.csv。
  - 嘗試讀取澳門海事及水務局供澳原水鹹度公告頁文字（保留原文核對，並支援匯入澳門/香港官方真實 CSV）。
  - 保留 UNESCO PSS-78 鹽度換算、EC25 溫度補償、氯離子估算與感測器實測校準誤差評估（RMSE / MAE / Bias / R²）。
  - 雙能源自給自足評估支援 HKO 即時太陽輻射快照（參考端點）與實測輻射／波能數據 CSV 積分計算。

執行方式：
  1. 安裝套件：
       pip install numpy pandas streamlit requests altair
  2. 啟動網頁：
       streamlit run app.py
  3. 命令列檢查核心公式與連線狀態：
       python app.py --cli
"""

from __future__ import annotations

from html.parser import HTMLParser
import io
import math
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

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
    若間隔過大 (>6 小時) 或僅單筆紀錄，標註為「待累積」，不做虛構推論。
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
    僅摘錄原文明確出現的數值與單位（mg/L 或 毫克/升），不做任何猜測補值。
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
# 四、真實多站點水質分析（取代模擬 0–50 km 鹽水楔掃描）
# ==================================================================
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
# 六、命令列驗證模式（python app.py --cli）
# ==================================================================
def print_cli_report() -> None:
    print("=== 波智浮｜真實數據版 核心模組檢查 ===")
    print("\n1) PSS-78 標準液換算對照 (25°C)：")
    print(build_calibration_table().to_string(index=False))

    print("\n2) 嘗試連線官方實時潮汐 CSV（僅測試，失敗不補假值）：")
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
# 七、Streamlit 互動網頁介面（streamlit run app.py）
# ==================================================================
def run_streamlit_app() -> None:
    import altair as alt
    import streamlit as st

    st.set_page_config(page_title="波智浮｜監測系統", layout="wide")
    st.title("🌊 波智浮｜監測與雙能源評估系統")
    st.caption("零模擬數據版：所有圖表與指標僅來自官方實時介面、本機累積歷史檔或你上傳的實測 CSV；若連線失敗將直接提示錯誤。")

    @st.cache_data(ttl=300, show_spinner=False)
    def cached_fetch_bytes(url: str) -> Tuple[bytes, Optional[str]]:
        return fetch_url_bytes(url, timeout_s=15)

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
            f"- [香港環保署歷史海水水質]({HK_EPD_WQ_URL})"
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "1️⃣ 官方實時潮汐監測",
        "2️⃣ 澳門鹹度與真實多站對比",
        "3️⃣ 鹽度換算與實測校準",
        "4️⃣ 雙能源自給自足評估",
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
        st.subheader("B. 官方多站點真實水質 CSV 分析與實測佈點評估")
        st.caption(
            "適用來源：澳門政府數據開放平台（ECO/BAR/FCK 水質自動站）、香港環保署海水水質歷史 CSV、"
            "或你們的「波智浮」／手持儀實測紀錄。提醒：單憑一個浮球的鹽度數據無法準確判斷整個河口鹹淡水交界位置。"
        )
        wq_file = st.file_uploader("匯入真實水質／鹽度 CSV 檔案", type=["csv"], key="wq_upload")
        if wq_file is not None:
            try:
                wq_raw = read_csv_bytes(wq_file.getvalue())
                wq_cols = list(wq_raw.columns)
                st.caption(f"已讀取 {len(wq_raw)} 列，欄位：{wq_cols}")

                c_map1, c_map2, c_map3, c_map4 = st.columns(4)
                det_st = detect_column(wq_cols, ["站", "station", "location", "地區", "監測站"]) or wq_cols[0]
                det_tm = detect_column(wq_cols, ["日期時間", "日期", "時間", "date", "time"]) or "無"
                det_val = detect_column(wq_cols, ["鹽度", "salinity", "氯化物", "chloride", "cl", "電導率", "conductivity", "ec"]) or wq_cols[-1]

                st_col = c_map1.selectbox("站點欄位", wq_cols, index=wq_cols.index(det_st))
                tm_col = c_map2.selectbox("時間欄位", ["無"] + wq_cols, index=(["無"] + wq_cols).index(det_tm) if det_tm in ["無"] + wq_cols else 0)
                val_col = c_map3.selectbox("鹹度/鹽度/電導率數值欄位", wq_cols, index=wq_cols.index(det_val))
                unit_type = c_map4.selectbox(
                    "原始欄位單位",
                    ["PSU (實用鹽度)", "mg/L (氯化物 Cl⁻)", "mS/cm (電導率 EC25)", "µS/cm (電導率 EC25)"],
                )

                wq_work = pd.DataFrame({
                    "station": wq_raw[st_col].astype(str).str.strip(),
                    "timestamp": parse_flexible_datetime(wq_raw, tm_col) if tm_col != "無" else pd.NaT,
                    "salinity_psu": convert_to_psu(wq_raw[val_col], unit_type),
                }).dropna(subset=["station", "salinity_psu"])

                if wq_work.empty:
                    st.error("選取的欄位沒有可轉換的有效數值。")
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

                    s_chart = (
                        alt.Chart(summary_df)
                        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#0284c7")
                        .encode(
                            x=alt.X("站點名稱:N", sort="-y"),
                            y=alt.Y("實測擺幅 ΔS (PSU):Q", title="實測鹽度擺幅 ΔS (PSU)"),
                            tooltip=list(summary_df.columns),
                        )
                        .properties(height=280, title="各真實監測站鹽度擺幅比較")
                        .interactive()
                    )
                    st.altair_chart(s_chart, theme="streamlit")

                    if tm_col != "無" and wq_work["timestamp"].notna().any():
                        pick_stations = st.multiselect(
                            "選擇站點繪製真實鹽度時間序列",
                            sorted(wq_work["station"].unique().tolist()),
                            default=sorted(wq_work["station"].unique().tolist())[:4],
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
                                .properties(height=340, title="真實站點鹽度時間序列")
                            )
                            rule = alt.Chart(pd.DataFrame({"y": [thresh_psu]})).mark_rule(color="#dc2626", strokeDash=[5, 5]).encode(y="y:Q")
                            st.altair_chart((ts_chart + rule).interactive(), theme="streamlit")

                            if "tide_session_hist" in st.session_state and len(pick_stations) == 1:
                                th = st.session_state["tide_session_hist"]
                                if th.groupby("station")["timestamp"].nunique().max() >= 2:
                                    with st.expander("與 Tab 1 已累積真實潮汐曲線進行時間對齊疊圖"):
                                        t_st = st.selectbox("選擇參考潮汐測站", sorted(th["station"].unique().tolist()))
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
                st.error(f"解析水質 CSV 失敗：{exc}")
        else:
            st.info("尚未上傳真實水質 CSV。建議前往側邊欄「澳門 data.gov.mo 水質自動站」或「香港環保署歷史海水水質」下載真實 CSV 後上傳分析。")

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


if __name__ == "__main__":
    if "--cli" in sys.argv:
        print_cli_report()
    else:
        run_streamlit_app()