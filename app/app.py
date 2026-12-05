import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from pathlib import Path
from datetime import timedelta

# ============================================================
# OLIST CUSTOMER SEGMENTATION DASHBOARD
# BI + RFM + K-MEANS + CUSTOMER RISK INDICATOR
# ============================================================

st.set_page_config(
    page_title="Olist | Customer Analytics",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- THEME ----------
BG = "#0B1020"
SIDEBAR = "#171C32"
CARD = "#191F35"
CARD_ALT = "#202744"
PRIMARY = "#6557F5"
BLUE = "#557BFF"
PURPLE = "#A16BFF"
GREEN = "#39D98A"
ORANGE = "#FFB547"
RED = "#FF647C"
MUTED = "#A8B0CC"
WHITE = "#F4F5FF"

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: #0B1020; color: #F4F5FF; }
[data-testid="stHeader"] { background: rgba(11,16,32,0); }
[data-testid="stSidebar"] { background: #171C32; border-right: 1px solid #252B45; }
[data-testid="stSidebar"] * { color: #F4F5FF; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1600px; }
h1,h2,h3,h4,p,label,span { color: #F4F5FF; }
h1 { font-size: 2.1rem !important; font-weight: 800 !important; letter-spacing: -1px; }
h2 { font-size: 1.25rem !important; font-weight: 700 !important; }
div[data-testid="stMetric"] {
    background: linear-gradient(145deg,#202744,#191F35);
    border: 1px solid #2A3150; padding: 18px 18px 14px;
    border-radius: 15px; min-height: 132px;
}
div[data-testid="stMetricLabel"] { color: #B8C0DA !important; }
div[data-testid="stMetricValue"] { color: #F4F5FF !important; font-weight: 800; }
div[data-testid="stMetricDelta"] { font-weight: 600; }
div[data-testid="stPlotlyChart"] { background: transparent; }
.stSelectbox > div > div, .stMultiSelect > div > div,
.stDateInput > div > div, .stNumberInput > div > div {
    background: #202744; color: #F4F5FF; border-color: #343C5D;
}
.stButton > button {
    background: linear-gradient(90deg,#6557F5,#4E46C8); color: white;
    border: 0; border-radius: 10px; font-weight: 600; min-height: 42px;
}
.stButton > button:hover { border: 1px solid #A16BFF; color: white; }
div[data-testid="stFileUploader"] {
    background: #202744; border: 1px dashed #596184; border-radius: 12px; padding: 8px;
}
hr { border-color: #2A3150; }
.small-muted { color: #A8B0CC; font-size: 0.86rem; }
.eyebrow { color: #9285FF; font-size: .82rem; font-weight: 800; letter-spacing: 1px; }
.panel {
    background: linear-gradient(145deg,#1B223A,#171D31);
    border: 1px solid #29314F; border-radius: 16px;
    padding: 17px 18px; margin-bottom: 10px;
}
.kpi-note { color: #A8B0CC; font-size: .78rem; margin-top: 3px; }
.insight {
    background: #202744; border-left: 3px solid #6557F5;
    border-radius: 9px; padding: 12px 13px; margin: 8px 0;
}
div[data-testid="stDataFrame"] { border: 1px solid #29314F; border-radius: 12px; }
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color=WHITE, family="Inter"),
    margin=dict(l=12, r=12, t=42, b=12),
    legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
    xaxis=dict(gridcolor="#2A3150", zerolinecolor="#2A3150"),
    yaxis=dict(gridcolor="#2A3150", zerolinecolor="#2A3150")
)

def style_fig(fig, height=310):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(showline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(showline=False, tickfont=dict(color=MUTED))
    return fig

def money(v):
    return f"R$ {v:,.2f}"

def compact_money(v):
    if abs(v) >= 1_000_000:
        return f"R$ {v/1_000_000:.2f}M"
    if abs(v) >= 1_000:
        return f"R$ {v/1_000:.1f}K"
    return f"R$ {v:,.0f}"

def read_uploaded_files(files):
    result = {}
    for f in files or []:
        key = Path(f.name).stem.lower()
        try:
            result[key] = pd.read_csv(f)
        except Exception as e:
            st.warning(f"Gagal membaca {f.name}: {e}")
    return result

def load_local_files():
    folder = Path("data")
    result = {}
    if folder.exists():
        for p in folder.glob("*.csv"):
            try:
                result[p.stem.lower()] = pd.read_csv(p)
            except Exception:
                pass
    return result

def find_table(tables, key):
    for name, df in tables.items():
        if key in name.lower():
            return df.copy()
    return None

def prepare_data(tables):
    """Gabungkan tabel Olist dengan agregasi payment/item per order agar tidak double count."""
    orders = find_table(tables, "orders")
    customers = find_table(tables, "customers")
    payments = find_table(tables, "order_payments")
    items = find_table(tables, "order_items")

    missing = []
    for name, obj in [("orders", orders), ("customers", customers), ("order_payments", payments)]:
        if obj is None:
            missing.append(name)
    if missing:
        raise ValueError("File wajib belum ditemukan: " + ", ".join(missing))

    required_orders = {"order_id", "customer_id", "order_purchase_timestamp"}
    if not required_orders.issubset(orders.columns):
        raise ValueError("orders harus memiliki kolom: order_id, customer_id, order_purchase_timestamp")
    if not {"customer_id", "customer_unique_id"}.issubset(customers.columns):
        raise ValueError("customers harus memiliki customer_id dan customer_unique_id")
    if not {"order_id", "payment_value"}.issubset(payments.columns):
        raise ValueError("order_payments harus memiliki order_id dan payment_value")

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"], errors="coerce"
    )
    if "order_status" in orders.columns:
        valid_status = ["delivered"]
        usable_orders = orders[orders["order_status"].isin(valid_status)].copy()
        if usable_orders.empty:
            usable_orders = orders[orders["order_status"].isin(["delivered", "shipped", "approved"])].copy()
    else:
        usable_orders = orders.copy()

    pay = payments.groupby("order_id", as_index=False)["payment_value"].sum()
    data = usable_orders.merge(
        customers[["customer_id", "customer_unique_id"] +
                  ([c for c in ["customer_city", "customer_state"] if c in customers.columns])],
        on="customer_id", how="left"
    )
    data = data.merge(pay, on="order_id", how="left")
    data["payment_value"] = data["payment_value"].fillna(0)

    if items is not None and "order_id" in items.columns:
        item_agg = items.groupby("order_id").agg(
            item_count=("order_item_id", "count") if "order_item_id" in items.columns else ("order_id", "size")
        ).reset_index()
        data = data.merge(item_agg, on="order_id", how="left")
    else:
        data["item_count"] = np.nan

    data = data.dropna(subset=["customer_unique_id", "order_purchase_timestamp"])
    if data.empty:
        raise ValueError("Tidak ada transaksi valid setelah proses pembersihan.")

    # Snapshot date = sehari setelah transaksi terakhir yang tersedia
    snapshot = data["order_purchase_timestamp"].max().normalize() + timedelta(days=1)
    rfm = data.groupby("customer_unique_id").agg(
        Recency=("order_purchase_timestamp", lambda x: (snapshot - x.max()).days),
        Frequency=("order_id", "nunique"),
        Monetary=("payment_value", "sum"),
        LastPurchase=("order_purchase_timestamp", "max"),
        CustomerCity=("customer_city", "first") if "customer_city" in data.columns else ("customer_unique_id", "first"),
        CustomerState=("customer_state", "first") if "customer_state" in data.columns else ("customer_unique_id", "first")
    ).reset_index()

    # K-Means atas fitur RFM yang ditransformasi log dan distandardisasi
    features = rfm[["Recency", "Frequency", "Monetary"]].copy()
    features["Recency"] = np.log1p(features["Recency"].clip(lower=0))
    features["Frequency"] = np.log1p(features["Frequency"].clip(lower=0))
    features["Monetary"] = np.log1p(features["Monetary"].clip(lower=0))
    scaler = StandardScaler()
    scaled = scaler.fit_transform(features)

    n_clusters = min(4, max(2, len(rfm) // 2))
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    rfm["Cluster"] = model.fit_predict(scaled)

    # Beri nama segmen berdasarkan karakteristik rata-rata cluster
    profile = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
    # Skor sederhana: recency rendah + frequency tinggi + monetary tinggi
    profile["segment_score"] = (
        -profile["Recency"].rank(pct=True) +
        profile["Frequency"].rank(pct=True) +
        profile["Monetary"].rank(pct=True)
    )
    ordered = profile.sort_values("segment_score", ascending=False).index.tolist()
    labels = ["VIP Customers", "Core Customers", "Potential Customers", "At Risk Customers"]
    mapping = {cluster: labels[i] for i, cluster in enumerate(ordered)}
    rfm["Segment"] = rfm["Cluster"].map(mapping)

    # Risk indicator: transparent rule-based proxy, not supervised churn prediction
    recency_cut = max(90, float(rfm["Recency"].quantile(0.75)))
    freq_cut = float(rfm["Frequency"].median())
    rfm["RiskStatus"] = np.where(
        (rfm["Recency"] >= recency_cut) & (rfm["Frequency"] <= max(2, freq_cut)),
        "High Risk", "Lower Risk"
    )
    rfm["RiskScore"] = np.clip(
        (rfm["Recency"] / max(rfm["Recency"].max(), 1)) * 70 +
        (1 / rfm["Frequency"].clip(lower=1)) * 30, 0, 100
    )

    # Monthly BI trend
    monthly = data.copy()
    monthly["Month"] = monthly["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
    trend = monthly.groupby("Month").agg(
        Revenue=("payment_value", "sum"),
        Orders=("order_id", "nunique")
    ).reset_index()

    # Segment level orders and revenue
    order_segment = data[["order_id", "customer_unique_id", "payment_value"]].drop_duplicates("order_id")
    order_segment = order_segment.merge(
        rfm[["customer_unique_id", "Segment"]], on="customer_unique_id", how="left"
    )
    segment_orders = order_segment.groupby("Segment").agg(
        Orders=("order_id", "nunique"),
        Revenue=("payment_value", "sum"),
        Customers=("customer_unique_id", "nunique")
    ).reset_index()

    # Geographic aggregation
    geo = rfm.groupby("CustomerState").agg(
        Customers=("customer_unique_id", "nunique"),
        Revenue=("Monetary", "sum")
    ).reset_index().rename(columns={"CustomerState": "State"})
    geo = geo[geo["State"].notna() & (geo["State"] != "")]
    return data, rfm, trend, segment_orders, geo, snapshot

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("<div style='font-size:28px;font-weight:800;margin:8px 0 22px'>🛍️ Olist</div>", unsafe_allow_html=True)
    page = st.radio(
        "NAVIGATION",
        ["Overview", "Customer Segmentation", "Prediction", "Recommendations", "Data Explorer"],
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("### Dataset")
    uploaded = st.file_uploader(
        "Upload file CSV Olist (pilih beberapa sekaligus)",
        type=["csv"], accept_multiple_files=True,
        help="Minimal: orders, customers, order_payments. Tambahan: order_items."
    )
    st.caption("Alternatif: letakkan CSV di folder ./data")
    st.markdown("---")
    st.markdown("<div class='small-muted'>OLIST CUSTOMER ANALYTICS<br/>BI • RFM • K-MEANS</div>", unsafe_allow_html=True)

tables = load_local_files()
tables.update(read_uploaded_files(uploaded))

# ---------- HEADER ----------
st.markdown("<div class='eyebrow'>E-COMMERCE ANALYTICS</div>", unsafe_allow_html=True)
st.title("Customer Segmentation Dashboard")
st.markdown(
    "<div class='small-muted'>Understand what happened, why it happened, and which customers should be targeted next.</div>",
    unsafe_allow_html=True
)

if not tables:
    st.info("Upload file CSV Olist melalui sidebar atau simpan file CSV di folder data/. Dashboard akan aktif setelah data dimuat.")
    st.markdown("#### File yang diperlukan")
    st.code("olist_orders_dataset.csv\nolist_customers_dataset.csv\nolist_order_payments_dataset.csv\nolist_order_items_dataset.csv  # opsional")
    st.markdown("#### Catatan")
    st.write("Nama file boleh menggunakan nama standar dataset Olist. Minimal tiga file wajib diperlukan untuk KPI dan RFM.")
    st.stop()

try:
    data, rfm, trend, segment_orders, geo, snapshot = prepare_data(tables)
except Exception as e:
    st.error(f"Data belum dapat diproses: {e}")
    st.stop()

# ---------- GLOBAL FILTERS ----------
with st.expander("⚙️ Filter dashboard", expanded=False):
    min_date = data["order_purchase_timestamp"].min().date()
    max_date = data["order_purchase_timestamp"].max().date()
    c1, c2, c3 = st.columns([1, 1, 1])
    start_date = c1.date_input("Tanggal mulai", value=min_date, min_value=min_date, max_value=max_date)
    end_date = c2.date_input("Tanggal akhir", value=max_date, min_value=min_date, max_value=max_date)
    segments = sorted(rfm["Segment"].dropna().unique().tolist())
    selected_segments = c3.multiselect("Segmen pelanggan", segments, default=segments)

if start_date > end_date:
    st.error("Tanggal mulai tidak boleh melewati tanggal akhir.")
    st.stop()

filtered_data = data[
    data["order_purchase_timestamp"].dt.date.between(start_date, end_date)
].copy()
filtered_rfm = rfm[rfm["Segment"].isin(selected_segments)].copy()
filtered_data = filtered_data[filtered_data["customer_unique_id"].isin(filtered_rfm["customer_unique_id"])]

total_customers = filtered_data["customer_unique_id"].nunique()
total_orders = filtered_data["order_id"].nunique()
total_revenue = filtered_data.drop_duplicates("order_id")["payment_value"].sum()
aov = total_revenue / total_orders if total_orders else 0

# Previous period comparison with same duration
period_days = max((end_date - start_date).days + 1, 1)
prev_start = pd.Timestamp(start_date) - timedelta(days=period_days)
prev_end = pd.Timestamp(start_date) - timedelta(days=1)
previous = data[data["order_purchase_timestamp"].dt.date.between(prev_start.date(), prev_end.date())]
prev_orders = previous["order_id"].nunique()
prev_revenue = previous.drop_duplicates("order_id")["payment_value"].sum()
prev_customers = previous["customer_unique_id"].nunique()

def pct_change(current, previous):
    if previous == 0:
        return None
    return (current - previous) / previous * 100

# ---------- OVERVIEW ----------
if page == "Overview":
    st.markdown("### Business Performance")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{total_customers:,.0f}", f"{pct_change(total_customers, prev_customers):+.1f}%" if pct_change(total_customers, prev_customers) is not None else "N/A")
    k2.metric("Total Orders", f"{total_orders:,.0f}", f"{pct_change(total_orders, prev_orders):+.1f}%" if pct_change(total_orders, prev_orders) is not None else "N/A")
    k3.metric("Total Revenue", compact_money(total_revenue), f"{pct_change(total_revenue, prev_revenue):+.1f}%" if pct_change(total_revenue, prev_revenue) is not None else "N/A")
    k4.metric("Average Order Value", money(aov), help="Total revenue dibagi jumlah order dalam periode terpilih.")

    left, right = st.columns([1.25, 1])
    with left:
        st.markdown("### Sales Trend")
        t = filtered_data.copy()
        t["Month"] = t["order_purchase_timestamp"].dt.to_period("M").dt.to_timestamp()
        t = t.groupby("Month").agg(Revenue=("payment_value", "sum")).reset_index()
        fig = px.line(t, x="Month", y="Revenue", markers=True, labels={"Revenue": "Revenue (R$)", "Month": ""})
        fig.update_traces(line=dict(color=BLUE, width=3), marker=dict(size=7))
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)
    with right:
        st.markdown("### Orders by Segment")
        seg = filtered_data[["order_id", "customer_unique_id"]].drop_duplicates()
        seg = seg.merge(filtered_rfm[["customer_unique_id", "Segment"]], on="customer_unique_id", how="left")
        seg = seg.groupby("Segment")["order_id"].nunique().reset_index(name="Orders")
        fig = px.bar(seg, x="Segment", y="Orders", color="Segment",
                     color_discrete_sequence=[BLUE, PURPLE, ORANGE, GREEN])
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig, 340), use_container_width=True)

    c1, c2 = st.columns([1, 1.2])
    with c1:
        st.markdown("### Customer Segmentation")
        counts = filtered_rfm["Segment"].value_counts().rename_axis("Segment").reset_index(name="Customers")
        fig = px.pie(counts, values="Customers", names="Segment", hole=.68,
                     color_discrete_sequence=[BLUE, PURPLE, ORANGE, GREEN])
        fig.update_traces(textposition="outside", textinfo="percent")
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    with c2:
        st.markdown("### Customer Distribution by State")
        if not geo.empty:
            g = geo.sort_values("Customers", ascending=False).head(12)
            fig = px.bar(g, x="State", y="Customers", color="Customers",
                         color_continuous_scale=["#39316E", "#6557F5", "#A16BFF"])
            fig.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_fig(fig, 320), use_container_width=True)
        else:
            st.info("Kolom customer_state tidak tersedia.")

    st.markdown("### Key Insights")
    at_risk_share = (filtered_rfm["RiskStatus"].eq("High Risk").mean() * 100) if len(filtered_rfm) else 0
    best_seg = segment_orders.sort_values("Revenue", ascending=False).head(1)
    best_name = best_seg.iloc[0]["Segment"] if not best_seg.empty else "Belum tersedia"
    best_revenue = best_seg.iloc[0]["Revenue"] if not best_seg.empty else 0
    a, b, c = st.columns(3)
    with a:
        st.markdown(f"<div class='insight'>🔵 <b>Revenue leader</b><br>{best_name} memiliki kontribusi pendapatan terbesar berdasarkan data yang diproses.</div>", unsafe_allow_html=True)
    with b:
        st.markdown(f"<div class='insight'>🟣 <b>Customer risk</b><br>{at_risk_share:.1f}% pelanggan pada filter saat ini masuk indikator High Risk.</div>", unsafe_allow_html=True)
    with c:
        st.markdown(f"<div class='insight'>🟢 <b>Revenue segment leader</b><br>Kontribusi pendapatan segmen teratas: {compact_money(best_revenue)}.</div>", unsafe_allow_html=True)

# ---------- SEGMENTATION ----------
elif page == "Customer Segmentation":
    st.markdown("### Customer Segmentation | RFM + K-Means")
    st.caption("RFM dihitung pada keseluruhan transaksi valid yang tersedia. Filter segmen digunakan untuk menyaring hasil tampilan.")
    c1, c2, c3 = st.columns(3)
    c1.metric("Customers Analyzed", f"{len(filtered_rfm):,}")
    c2.metric("Average Frequency", f"{filtered_rfm['Frequency'].mean():.2f}" if len(filtered_rfm) else "0")
    c3.metric("Average Monetary", money(filtered_rfm["Monetary"].mean()) if len(filtered_rfm) else "R$ 0")

    seg_counts = filtered_rfm.groupby("Segment").agg(
        Customers=("customer_unique_id", "nunique"),
        AvgRecency=("Recency", "mean"),
        AvgFrequency=("Frequency", "mean"),
        AvgMonetary=("Monetary", "mean")
    ).reset_index()
    left, right = st.columns([1, 1.25])
    with left:
        st.markdown("#### Segment Composition")
        fig = px.pie(seg_counts, names="Segment", values="Customers", hole=.62,
                     color_discrete_sequence=[BLUE, PURPLE, ORANGE, GREEN])
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(style_fig(fig, 350), use_container_width=True)
    with right:
        st.markdown("#### RFM Segment Profile")
        profile_long = seg_counts.melt(
            id_vars="Segment",
            value_vars=["AvgRecency", "AvgFrequency", "AvgMonetary"],
            var_name="Metric", value_name="Average"
        )
        fig = px.bar(profile_long, x="Segment", y="Average", color="Metric", barmode="group",
                     color_discrete_sequence=[BLUE, PURPLE, ORANGE])
        st.plotly_chart(style_fig(fig, 350), use_container_width=True)

    st.markdown("#### Segment Summary")
    display = seg_counts.rename(columns={
        "AvgRecency": "Avg Recency (days)",
        "AvgFrequency": "Avg Frequency",
        "AvgMonetary": "Avg Monetary (R$)"
    })
    st.dataframe(display.style.format({
        "Avg Recency (days)": "{:.1f}",
        "Avg Frequency": "{:.2f}",
        "Avg Monetary (R$)": "R$ {:,.2f}"
    }), use_container_width=True, hide_index=True)

    st.markdown("#### Customer-level RFM")
    show = filtered_rfm[["customer_unique_id", "Recency", "Frequency", "Monetary", "Segment", "RiskStatus"]]
    st.dataframe(show.sort_values("Monetary", ascending=False).head(100), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download hasil segmentasi CSV", show.to_csv(index=False).encode("utf-8"), "olist_customer_segmentation.csv", "text/csv")

# ---------- PREDICTION ----------
elif page == "Prediction":
    st.markdown("### Customer Risk Analysis")
    st.warning("RiskStatus pada versi ini adalah indikator berbasis aturan Recency dan Frequency, bukan probabilitas churn dari supervised machine learning.")
    high = filtered_rfm[filtered_rfm["RiskStatus"] == "High Risk"].copy()
    low = filtered_rfm[filtered_rfm["RiskStatus"] == "Lower Risk"].copy()
    a, b, c = st.columns(3)
    a.metric("High-Risk Customers", f"{len(high):,}")
    b.metric("High-Risk Share", f"{len(high)/len(filtered_rfm)*100:.1f}%" if len(filtered_rfm) else "0%")
    c.metric("Avg. Risk Score", f"{high['RiskScore'].mean():.1f}/100" if len(high) else "0/100")

    l, r = st.columns([1, 1.2])
    with l:
        st.markdown("#### Risk Status")
        risk_counts = filtered_rfm["RiskStatus"].value_counts().rename_axis("Risk").reset_index(name="Customers")
        fig = px.pie(risk_counts, names="Risk", values="Customers", hole=.65,
                     color="Risk", color_discrete_map={"High Risk": RED, "Lower Risk": GREEN})
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)
    with r:
        st.markdown("#### Risk Score Distribution")
        fig = px.histogram(filtered_rfm, x="RiskScore", nbins=20,
                           color="RiskStatus", color_discrete_map={"High Risk": RED, "Lower Risk": BLUE})
        st.plotly_chart(style_fig(fig, 320), use_container_width=True)

    st.markdown("#### Customers to Prioritize")
    risk_table = high.sort_values(["RiskScore", "Monetary"], ascending=False)[
        ["customer_unique_id", "Recency", "Frequency", "Monetary", "RiskScore", "Segment"]
    ]
    st.dataframe(risk_table.head(100), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download daftar pelanggan berisiko", risk_table.to_csv(index=False).encode("utf-8"), "olist_high_risk_customers.csv", "text/csv")

# ---------- RECOMMENDATIONS ----------
elif page == "Recommendations":
    st.markdown("### Business Recommendations")
    st.caption("Rekomendasi dibuat dari profil RFM dan indikator risiko yang dihitung dari data.")
    seg_profile = filtered_rfm.groupby("Segment").agg(
        Customers=("customer_unique_id", "nunique"),
        AvgRecency=("Recency", "mean"),
        AvgFrequency=("Frequency", "mean"),
        AvgMonetary=("Monetary", "mean"),
        HighRisk=("RiskStatus", lambda x: (x == "High Risk").sum())
    ).reset_index()
    recs = {
        "VIP Customers": ("VIP treatment", "Berikan loyalty benefits, early access, dan layanan prioritas untuk menjaga pelanggan bernilai tinggi."),
        "Core Customers": ("Increase engagement", "Gunakan rekomendasi produk, bundling, dan program loyalitas untuk meningkatkan frekuensi pembelian."),
        "Potential Customers": ("Conversion campaign", "Dorong pembelian kedua melalui voucher terbatas, rekomendasi produk, dan komunikasi pascapembelian."),
        "At Risk Customers": ("Win-back campaign", "Prioritaskan kampanye reaktivasi yang personal, misalnya voucher kembali berbelanja dan pengingat produk relevan.")
    }
    for _, row in seg_profile.sort_values("HighRisk", ascending=False).iterrows():
        title, desc = recs.get(row["Segment"], ("Customer campaign", "Evaluasi kebutuhan segmen dan susun kampanye yang sesuai."))
        st.markdown(f"""
        <div class='panel'>
          <div style='display:flex;justify-content:space-between;align-items:center;gap:10px'>
            <h3 style='margin:0'>{row['Segment']}</h3>
            <span style='color:#A99CFF;font-weight:700'>{int(row['Customers']):,} customers</span>
          </div>
          <p style='color:#A8B0CC;margin:8px 0'><b>{title}</b> — {desc}</p>
          <div style='color:#F4F5FF;font-size:.88rem'>
            Avg Recency: {row['AvgRecency']:.1f} days &nbsp; • &nbsp;
            Avg Frequency: {row['AvgFrequency']:.2f} &nbsp; • &nbsp;
            Avg Monetary: {money(row['AvgMonetary'])} &nbsp; • &nbsp;
            High Risk: {int(row['HighRisk']):,}
          </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### Prioritas implementasi")
    priority = pd.DataFrame([
        ["1", "At Risk", "Retention / win-back campaign", "Tinggi"],
        ["2", "Potential", "Dorong transaksi kedua", "Menengah"],
        ["3", "Core", "Loyalty dan cross-selling", "Menengah"],
        ["4", "VIP", "VIP benefits dan relationship", "Tinggi"]
    ], columns=["Prioritas", "Segmen", "Strategi", "Urgensi"])
    st.dataframe(priority, use_container_width=True, hide_index=True)

# ---------- DATA EXPLORER ----------
elif page == "Data Explorer":
    st.markdown("### Data Explorer")
    st.write("Tabel transaksi yang telah dibersihkan dan digabungkan.")
    st.caption(f"Snapshot RFM: {snapshot.date()} | {len(data):,} transaksi | {rfm['customer_unique_id'].nunique():,} pelanggan unik")
    st.dataframe(filtered_data.head(500), use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download data transaksi hasil olahan", filtered_data.to_csv(index=False).encode("utf-8"), "olist_clean_transactions.csv", "text/csv")

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#737D9F;font-size:.75rem'>OLIST CUSTOMER ANALYTICS • Built with Streamlit, Pandas, Plotly & Scikit-learn</div>",
    unsafe_allow_html=True
)
