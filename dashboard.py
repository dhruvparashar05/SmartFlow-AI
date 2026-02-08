import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from datetime import datetime

# ================= PAGE CONFIG =================
st.set_page_config(
    page_title="SmartFlow AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= HELPERS =================
def format_date():
    return datetime.now().strftime("%d %b %y'")

# ================= SESSION STATE =================
if "last_update" not in st.session_state:
    st.session_state.last_update = "No data uploaded"

# ================= LOAD MODELS =================
quality_model = joblib.load("models/quality_model.pkl")
leak_model = joblib.load("models/leak_model.pkl")

# ================= SIDEBAR =================
with st.sidebar:
    st.title("⚙️ Control Panel")

    st.markdown("### Water Quality Settings")
    risk_threshold = st.slider(
        "Risk Threshold",
        min_value=0.3,
        max_value=0.9,
        value=0.6,
        step=0.05
    )

    st.markdown("---")
    st.markdown("### System Info")
    st.caption("Last Data Update")
    st.success(st.session_state.last_update)

# ================= HEADER =================
st.markdown("## 💧 SmartFlow AI – Water Monitoring Dashboard")

k1, k2, k3 = st.columns(3)
k1.metric("System Status", "Active 🟢")
k2.metric("Monitoring Mode", "AI-Powered")
k3.metric("Last Update", st.session_state.last_update)

st.markdown("---")

# ================= TABS =================
tab1, tab2 = st.tabs(["🚰 Water Quality Monitoring", "🛠️ Leak Detection"])

# =================================================
# 🚰 WATER QUALITY TAB
# =================================================
with tab1:
    st.subheader("Upload Water Quality Sensor Data")

    quality_file = st.file_uploader(
        "Upload CSV file",
        type="csv",
        key="quality"
    )

    if quality_file is not None:
        st.session_state.last_update = format_date()

        df = pd.read_csv(quality_file)
        df_features = df.drop("label", axis=1) if "label" in df.columns else df

        # ---- Prediction (Probability Based) ----
        probabilities = quality_model.predict_proba(df_features)[:, 1]
        df["Risk Score"] = probabilities
        df["Prediction"] = [
            "Safe" if p < risk_threshold else "Unsafe"
            for p in probabilities
        ]

        safe_count = (df["Prediction"] == "Safe").sum()
        unsafe_count = (df["Prediction"] == "Unsafe").sum()
        avg_risk = df["Risk Score"].mean()

        # ---- KPIs ----
        c1, c2, c3 = st.columns(3)
        c1.metric("Safe Samples", safe_count)
        c2.metric("Unsafe Samples", unsafe_count)
        c3.metric("Average Risk", f"{avg_risk:.2f}")

        # ---- Charts + Summary ----
        left, right = st.columns([2, 1])

        with left:
            st.subheader("📈 Contamination Risk Distribution")
            st.bar_chart(df["Risk Score"])

        with right:
            st.subheader("📊 Status Summary")
            if unsafe_count > 0:
                st.error("⚠️ Unsafe water detected")
            else:
                st.success("✅ Water quality is safe")

        # ---- Action Panel ----
        st.markdown("### 🛠️ Recommended Action")
        if unsafe_count > 0:
            st.error("Immediate intervention required")
            st.markdown("""
            **Next Steps**
            - Isolate affected water source  
            - Perform chemical & microbial testing  
            - Increase filtration & chlorination  
            - Notify authorities  
            """)
            cost = unsafe_count * 1200
            st.warning(f"💰 Estimated Treatment Cost: ₹{cost:,}")
        else:
            st.success("No corrective action required")

        # ---- Table ----
        st.subheader("📋 Prediction Results")
        st.dataframe(df)

# =================================================
# 🛠️ LEAK DETECTION TAB
# =================================================
with tab2:
    st.subheader("Upload Flow & Pressure Sensor Data")

    leak_file = st.file_uploader(
        "Upload CSV file",
        type="csv",
        key="leak"
    )

    if leak_file is not None:
        st.session_state.last_update = format_date()

        leak_df = pd.read_csv(leak_file)

        required_cols = ["Flow Rate (L/s)", "Pressure (bar)"]
        if not all(col in leak_df.columns for col in required_cols):
            st.error("❌ Invalid CSV format")
            st.info("Required columns: Flow Rate (L/s), Pressure (bar)")
        else:
            anomaly = leak_model.predict(leak_df[required_cols])
            leak_df["Leak"] = anomaly

            leak_count = (leak_df["Leak"] == -1).sum()

            # ---- KPIs ----
            c1, c2, c3 = st.columns(3)
            c1.metric("Total Records", len(leak_df))
            c2.metric("Leak Points", leak_count)
            c3.metric(
                "Pipeline Status",
                "Leak Detected ❌" if leak_count > 0 else "Normal ✅"
            )

            # ---- Charts ----
            g1, g2 = st.columns(2)

            with g1:
                st.subheader("Flow Rate")
                st.line_chart(leak_df["Flow Rate (L/s)"])

            with g2:
                st.subheader("Pressure")
                st.line_chart(leak_df["Pressure (bar)"])

            # ---- Action Panel ----
            st.markdown("### 🛠️ Recommended Action")
            if leak_count > 0:
                st.error("Leak detected – immediate repair needed")
                st.markdown("""
                **Next Steps**
                - Dispatch maintenance team  
                - Isolate pipeline segment  
                - Repair or replace damaged section  
                - Re-validate pressure  
                """)
                loss = leak_count * 500
                st.warning(f"💰 Estimated Water Loss: ₹{loss:,} per day")
            else:
                st.success("Pipeline operating normally")

            # ---- Table ----
            st.subheader("📋 Leak Detection Results")
            st.dataframe(leak_df)

# ================= FOOTER =================
st.markdown("---")
st.caption("SmartFlow AI • Sustainable Water Intelligence")
