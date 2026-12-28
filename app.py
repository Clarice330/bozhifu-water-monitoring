
import streamlit as st
import pandas as pd
import sqlite3
from pathlib import Path
from datetime import datetime
import plotly.express as px

DB = Path(__file__).with_name("bozhifu.db")

st.set_page_config(page_title="波智浮｜智能水質與潮汐監測", page_icon="🌊", layout="wide")

def conn():
    return sqlite3.connect(DB, check_same_thread=False)

def init_db():
    with conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS stations(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT UNIQUE NOT NULL, name TEXT NOT NULL, location TEXT NOT NULL,
            latitude REAL, longitude REAL, water_depth REAL, sensor_height REAL,
            station_type TEXT DEFAULT '河口', notes TEXT, created_at TEXT NOT NULL
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS readings(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            station_code TEXT NOT NULL, observed_at TEXT NOT NULL,
            water_level REAL, salinity REAL, conductivity REAL, temperature REAL,
            ph REAL, turbidity REAL, source TEXT DEFAULT 'CSV匯入',
            FOREIGN KEY(station_code) REFERENCES stations(code)
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS tide_events(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            station_code TEXT NOT NULL, event_at TEXT NOT NULL,
            event_type TEXT NOT NULL, water_level REAL, source TEXT,
            FOREIGN KEY(station_code) REFERENCES stations(code)
        )""")
init_db()

def get_stations():
    return pd.read_sql_query("SELECT * FROM stations ORDER BY code", conn())

def get_readings(code=None):
    q="SELECT * FROM readings"
    params=()
    if code:
        q+=" WHERE station_code=?"; params=(code,)
    q+=" ORDER BY observed_at"
    return pd.read_sql_query(q, conn(), params=params)

st.title("🌊 波智浮｜智能水質與潮汐監測平台")
st.caption("第一版 · 多監測站管理／真實數據匯入／歷史資料庫")
st.info("本版本不會生成假測量值。請匯入監測儀實測資料，或匯入官方潮汐／水位資料；未接入的欄位會保持空白。")

pages = ["總覽", "監測站管理", "數據匯入", "數據分析", "資料格式說明"]
page = st.sidebar.radio("功能選單", pages)
stations = get_stations()

if page == "總覽":
    st.subheader("監測網絡總覽")
    a,b,c = st.columns(3)
    a.metric("已建立監測站", len(stations))
    r=get_readings()
    b.metric("已儲存讀數", len(r))
    c.metric("有數據的監測站", r.station_code.nunique() if not r.empty else 0)
    if stations.empty:
        st.warning("目前尚未建立監測站。請先到「監測站管理」新增第一個站點。")
    else:
        st.dataframe(stations[["code","name","location","latitude","longitude","station_type"]], use_container_width=True, hide_index=True)
    if not r.empty:
        st.markdown("#### 最近一次實測數據")
        latest=r.sort_values("observed_at").groupby("station_code").tail(1)
        st.dataframe(latest[["station_code","observed_at","water_level","salinity","temperature","ph","turbidity","source"]], use_container_width=True, hide_index=True)
    else:
        st.caption("尚無實測數據。數據匯入後，總覽會顯示各站最新讀數。")

elif page == "監測站管理":
    st.subheader("監測站管理")
    with st.expander("＋ 新增監測站", expanded=stations.empty):
        with st.form("add_station"):
            x1,x2=st.columns(2)
            code=x1.text_input("站點代碼 *", placeholder="例如 MAC-EST-01")
            name=x2.text_input("站點名稱 *", placeholder="例如 A河口上游站")
            location=st.text_input("具體位置描述 *", placeholder="例如 澳門某河口／沿岸位置")
            y1,y2,y3=st.columns(3)
            lat=y1.number_input("緯度", value=0.0, format="%.6f")
            lon=y2.number_input("經度", value=0.0, format="%.6f")
            depth=y3.number_input("水深（米）", min_value=0.0, value=0.0)
            z1,z2=st.columns(2)
            height=z1.number_input("感測器安裝高度／基準（米）", min_value=0.0, value=0.0)
            typ=z2.selectbox("站點類型", ["河口","上游河道","近海","沿岸","其他"])
            notes=st.text_area("備註（例如岸邊遮蔽、流速、固定方式）")
            submitted=st.form_submit_button("儲存監測站", type="primary")
            if submitted:
                if not code.strip() or not name.strip() or not location.strip():
                    st.error("站點代碼、名稱及位置描述為必填。")
                else:
                    try:
                        with conn() as db:
                            db.execute("""INSERT INTO stations
                            (code,name,location,latitude,longitude,water_depth,sensor_height,station_type,notes,created_at)
                            VALUES(?,?,?,?,?,?,?,?,?,?)""",
                            (code.strip().upper(),name.strip(),location.strip(),lat or None,lon or None,depth or None,height or None,typ,notes,datetime.now().isoformat(timespec="seconds")))
                        st.success("監測站已新增。")
                        st.rerun()
                    except sqlite3.IntegrityError:
                        st.error("站點代碼已存在，請使用另一個代碼。")
    if not stations.empty:
        st.markdown("#### 已建立站點")
        st.dataframe(stations, use_container_width=True, hide_index=True)
        selected=st.selectbox("選擇要編輯／刪除的站點", stations.code.tolist())
        row=stations[stations.code==selected].iloc[0]
        with st.form("edit_station"):
            e1,e2=st.columns(2)
            ename=e1.text_input("站點名稱", row["name"])
            elocation=e2.text_input("位置描述", row["location"])
            e1,e2,e3=st.columns(3)
            elat=e1.number_input("緯度 ",value=float(row["latitude"] or 0),format="%.6f")
            elon=e2.number_input("經度 ",value=float(row["longitude"] or 0),format="%.6f")
            edepth=e3.number_input("水深（米）",min_value=0.0,value=float(row["water_depth"] or 0))
            eh=e1.number_input("感測器安裝高度／基準（米）",min_value=0.0,value=float(row["sensor_height"] or 0))
            etype=e2.selectbox("站點類型",["河口","上游河道","近海","沿岸","其他"],index=["河口","上游河道","近海","沿岸","其他"].index(row["station_type"]))
            enotes=st.text_area("備註",row["notes"] or "")
            save=st.form_submit_button("更新站點資料")
            if save:
                with conn() as db:
                    db.execute("""UPDATE stations SET name=?,location=?,latitude=?,longitude=?,water_depth=?,sensor_height=?,station_type=?,notes=? WHERE code=?""",
                    (ename,elocation,elat or None,elon or None,edepth or None,eh or None,etype,enotes,selected))
                st.success("站點資料已更新。"); st.rerun()
        if st.button("刪除此站點及其讀數", type="secondary"):
            with conn() as db:
                db.execute("DELETE FROM readings WHERE station_code=?",(selected,))
                db.execute("DELETE FROM tide_events WHERE station_code=?",(selected,))
                db.execute("DELETE FROM stations WHERE code=?",(selected,))
            st.warning("站點及其相關數據已刪除。"); st.rerun()

elif page == "數據匯入":
    st.subheader("匯入真實監測數據")
    if stations.empty:
        st.warning("請先建立至少一個監測站。")
    else:
        codes=stations.code.tolist()
        code=st.selectbox("這批數據屬於哪個監測站？",codes)
        st.markdown("CSV欄位要求：`observed_at` 必須有日期時間；其他欄位可按實際設備提供。")
        st.code("observed_at,water_level,salinity,conductivity,temperature,ph,turbidity\\n2026-12-20 08:00:00,1.25,12.4,18000,22.1,7.8,4.2", language="csv")
        uploaded=st.file_uploader("選擇 CSV 檔案",type=["csv"])
        if uploaded:
            try:
                df=pd.read_csv(uploaded)
                required={"observed_at"}
                if not required.issubset(df.columns):
                    st.error("缺少必要欄位 observed_at。")
                else:
                    allowed=["observed_at","water_level","salinity","conductivity","temperature","ph","turbidity"]
                    missing=[x for x in allowed if x not in df.columns]
                    for col in missing:
                        if col!="observed_at": df[col]=None
                    df=df[allowed].copy()
                    df["observed_at"]=pd.to_datetime(df["observed_at"],errors="coerce")
                    df=df.dropna(subset=["observed_at"])
                    for col in allowed[1:]:
                        df[col]=pd.to_numeric(df[col],errors="coerce")
                    st.write("資料預覽")
                    st.dataframe(df.head(10),use_container_width=True,hide_index=True)
                    if st.button("匯入並儲存至資料庫",type="primary"):
                        records=[]
                        for _,v in df.iterrows():
                            records.append((code,v["observed_at"].isoformat(),*[None if pd.isna(v[x]) else float(v[x]) for x in allowed[1:]],"CSV匯入"))
                        with conn() as db:
                            db.executemany("""INSERT INTO readings
                            (station_code,observed_at,water_level,salinity,conductivity,temperature,ph,turbidity,source)
                            VALUES(?,?,?,?,?,?,?,?,?)""",records)
                        st.success(f"成功匯入 {len(records)} 筆資料。")
            except Exception as e:
                st.error(f"讀取失敗：{e}")

elif page == "數據分析":
    st.subheader("水質及潮汐數據分析")
    if stations.empty:
        st.warning("尚未建立監測站。")
    else:
        code=st.selectbox("選擇監測站",stations.code.tolist())
        df=get_readings(code)
        if df.empty:
            st.info("此站尚無數據。請先匯入真實 CSV 數據。")
        else:
            df["observed_at"]=pd.to_datetime(df["observed_at"])
            metrics=[("water_level","水位（米）"),("salinity","鹽度（‰）"),("conductivity","電導率"),("temperature","水溫（°C）"),("ph","pH"),("turbidity","濁度")]
            available=[(k,v) for k,v in metrics if df[k].notna().any()]
            cols=st.columns(3)
            for i,(k,label) in enumerate(available):
                latest=df.dropna(subset=[k]).iloc[-1][k]
                cols[i%3].metric("最新"+label, f"{latest:.3f}")
                chart=px.line(df.dropna(subset=[k]),x="observed_at",y=k,title=label,markers=True)
                st.plotly_chart(chart,use_container_width=True)
            st.caption("第一版只展示及整理實測資料，尚未對未驗證的資料作AI預測。模型需在取得足夠、連續且經校準的歷史數據後訓練。")
            st.dataframe(df, use_container_width=True, hide_index=True)

else:
    st.subheader("資料格式及監測站設定指引")
    st.markdown("""
### CSV格式
- `observed_at`：測量時間，建議使用 `YYYY-MM-DD HH:MM:SS`
- `water_level`：水位，必須註明統一基準及單位（本版欄位以米記錄）
- `salinity`：鹽度（‰）
- `conductivity`：電導率（請在備註記錄儀器單位）
- `temperature`：水溫（°C）
- `ph`：pH值
- `turbidity`：濁度（請記錄儀器單位）

### 多監測站原則
每個站點使用唯一代碼；每筆讀數必須帶有對應站點代碼及時間。比較不同站點前，須確認水位基準、感測器校準方式、測量深度及單位一致。

### 真實潮汐資料接駁
不同地點可用的官方潮汐資料來源及API不同。請先確定實際研究河口／沿岸位置，才能選擇可靠的潮汐站、核對座標與水位基準，再接駁自動更新。此版本不會把示範值冒充真實數據。
""")
    st.download_button("下載CSV空白範本", data="observed_at,water_level,salinity,conductivity,temperature,ph,turbidity\n", file_name="bozhifu_readings_template.csv", mime="text/csv")

st.sidebar.markdown("---")
st.sidebar.caption("波智浮研究原型 v1.0｜資料儲存在本機 SQLite")
