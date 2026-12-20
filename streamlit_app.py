
import streamlit as st
import pandas as pd
import cv2
from pathlib import Path
from io import BytesIO
from datetime import datetime

import app as backend

st.set_page_config(
    page_title="Corrosion Guard",
    page_icon="🚢",
    layout="wide"
)

st.title("🚢 AI Marine Corrosion Monitoring")
st.subheader("Corrosion Guard")
st.caption("AI-powered marine corrosion inspection and monitoring")

# Inspection settings
st.sidebar.header("Inspection Settings")

asset = st.sidebar.text_input(
    "Ship / Asset Name",
    value="Hull section A"
)

source = st.sidebar.selectbox(
    "Coverage measurement",
    ["auto", "unet", "boxes"]
)

filter_mode = st.sidebar.selectbox(
    "Rust colour filter",
    ["strict", "off"]
)

st.sidebar.info(
    "Upload a ship inspection image to analyse corrosion."
)

uploaded = st.file_uploader(
    "Upload ship inspection image",
    type=["jpg", "jpeg", "png"]
)

if uploaded is not None:
    st.image(uploaded, caption="Uploaded inspection image",
             use_container_width=True)

    if st.button("🔍 Analyse Corrosion", type="primary"):
        with st.spinner("Running YOLO11n and U-Net analysis..."):
            try:
                client = backend.app.test_client()

                response = client.post(
                    "/api/analyze",
                    data={
                        "image": (
                            BytesIO(uploaded.getvalue()),
                            uploaded.name
                        ),
                        "asset": asset,
                        "source": source,
                        "filter": filter_mode
                    },
                    content_type="multipart/form-data"
                )

                result = response.get_json()

                if response.status_code != 200:
                    st.error(result.get("error", "Analysis failed"))
                    for note in result.get("notes", []):
                        st.warning(note)
                else:
                    st.session_state["last_result"] = result

            except Exception as e:
                st.error(f"Analysis error: {e}")

# Display latest analysis
result = st.session_state.get("last_result")

if result:
    st.divider()
    st.header("📊 Corrosion Analysis Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Corrosion Coverage",
        f"{result['coverage']}%"
    )

    col2.metric(
        "Risk Level",
        result["risk"]
    )

    col3.metric(
        "YOLO Regions",
        len(result["boxes"])
    )

    st.subheader("Processed Inspection Image")

    filename = Path(result["image"]).name
    image_path = backend.IMG / filename

    if image_path.exists():
        processed = cv2.imread(str(image_path))
        if processed is not None:
            processed = cv2.cvtColor(
                processed, cv2.COLOR_BGR2RGB
            )
            st.image(
                processed,
                caption="Corrosion detection and segmentation",
                use_container_width=True
            )

    st.subheader("Inspection Recommendation")
    st.info(result["advice"])

    with st.expander("Model details"):
        st.write("Measurement source:", result["source"])
        st.write("YOLO box coverage:", result["cov_box"])
        st.write("U-Net segmentation coverage:", result["cov_seg"])
        st.write("Accepted YOLO regions:", result["boxes"])
        st.write("Filtered regions:", result["ignored"])

        for note in result.get("notes", []):
            st.warning(note)

# Inspection history
st.divider()
st.header("📚 Inspection History")

try:
    history = backend.rows(asset)

    if history:
        df = pd.DataFrame(history)

        df["Inspection Date"] = df["ts"].apply(
            lambda x: datetime.fromtimestamp(x).strftime(
                "%d-%m-%Y %H:%M"
            )
        )

        st.dataframe(
            df[["Inspection Date", "coverage", "risk", "n", "src"]],
            use_container_width=True
        )

        st.subheader("Corrosion Coverage Trend")

        chart_df = df[["ts", "coverage"]].copy()
        chart_df["Date"] = pd.to_datetime(
            chart_df["ts"], unit="s"
        )
        chart_df = chart_df.set_index("Date")

        st.line_chart(chart_df["coverage"])

        forecast = backend.forecast(history)

        st.subheader("Future Corrosion Forecast")

        if forecast["ready"]:
            st.write("Estimated coverage growth:", forecast["slope"], "% per inspection")
            st.write("Forecast:", forecast["predicted"])
            st.caption(
                "This is a trend estimate from recorded inspections, "
                "not a guaranteed prediction."
            )
        else:
            st.info(
                f"Need {forecast['needed']} more inspection(s) "
                "to calculate a forecast."
            )

    else:
        st.info("No inspection history available for this asset yet.")

except Exception as e:
    st.warning(f"Could not load inspection history: {e}")

st.divider()
st.caption("Corrosion Guard | AI Marine Corrosion Monitoring")
