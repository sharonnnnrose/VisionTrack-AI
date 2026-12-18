
import streamlit as st
import tempfile
import os
import cv2
import pandas as pd
import json

from app.video_processor import VideoProcessor


# PAGE CONFIGURATION
st.set_page_config(
    page_title="VisionTrack AI",
    page_icon="V",
    layout="wide"
)


# CREAM + BLACK THEME
st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp,
[data-testid="stAppViewContainer"] {
    background-color: #F7F3E9 !important;
    color: #171717 !important;
}

/* HEADER */
[data-testid="stHeader"] {
    background-color: #F7F3E9 !important;
}

/* BLACK SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #171717 !important;
}

[data-testid="stSidebar"] * {
    color: #F7F3E9 !important;
}

/* HEADINGS */
h1, h2, h3 {
    color: #171717 !important;
    font-family: Georgia, serif;
}

/* MAIN TEXT */
[data-testid="stAppViewContainer"] p,
[data-testid="stAppViewContainer"] label {
    color: #171717 !important;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background-color: #EDE6D8 !important;
    border: 1px solid #D9CEBA !important;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #171717 !important;
}

/* VIDEO UPLOADER */
[data-testid="stFileUploader"] {
    background-color: #EDE6D8 !important;
    border: 1px solid #D9CEBA !important;
    border-radius: 12px;
    padding: 15px;
}

/* BLACK BUTTONS WITH WHITE TEXT */
.stButton > button,
.stDownloadButton > button {
    background-color: #171717 !important;
    color: #FFFFFF !important;
    border: 1px solid #171717 !important;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button *,
.stDownloadButton > button * {
    color: #FFFFFF !important;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #39352F !important;
    color: #FFFFFF !important;
}

/* SUCCESS MESSAGE - BLACK WITH WHITE TEXT */
div[data-testid="stAlert"][kind="success"] {
    background-color: #171717 !important;
    border: 1px solid #171717 !important;
}

div[data-testid="stAlert"][kind="success"] p,
div[data-testid="stAlert"][kind="success"] span {
    color: #FFFFFF !important;
}

/* DATAFRAME */
[data-testid="stDataFrame"] {
    background-color: #EDE6D8 !important;
    border: 1px solid #D9CEBA !important;
    border-radius: 10px;
}

/* LAYOUT */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* DIVIDER */
hr {
    border-color: #D9CEBA !important;
}

</style>
""", unsafe_allow_html=True)


# HEADER
st.title("VisionTrack AI")

st.subheader(
    "AI-Powered Video Intelligence and Analytics"
)

st.caption(
    "OBJECT DETECTION  |  TRACKING  |  VIDEO ANALYTICS"
)

st.divider()


# SIDEBAR
with st.sidebar:

    st.title("VisionTrack AI")

    st.caption("Video Intelligence Platform")

    st.divider()

    st.markdown("### Dashboard")

    st.markdown("""
    - Video Analysis
    - Object Analytics
    - Zone Analytics
    - Line Crossing
    - Heatmap
    - Export Reports
    """)

    st.divider()

    st.caption(
        "Powered by YOLO, ByteTrack and OpenCV"
    )


# VIDEO UPLOAD
st.header("Video Analysis")

uploaded_file = st.file_uploader(
    "Upload your video",
    type=["mp4", "avi", "mov"]
)


if uploaded_file:

    st.video(uploaded_file)

    if st.button("Start Object Detection"):

        video_path = None

        try:

            # SAVE TEMPORARY VIDEO
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_file:

                temp_file.write(uploaded_file.getvalue())
                video_path = temp_file.name

            processor = VideoProcessor()

            display_area = st.empty()

            # VIDEO INFORMATION
            video_info = cv2.VideoCapture(video_path)

            total_frames = int(
                video_info.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            fps = video_info.get(cv2.CAP_PROP_FPS)

            width = int(
                video_info.get(cv2.CAP_PROP_FRAME_WIDTH)
            )

            height = int(
                video_info.get(cv2.CAP_PROP_FRAME_HEIGHT)
            )

            duration = (
                total_frames / fps
                if fps > 0
                else 0
            )

            video_info.release()

            # PROCESSING PROGRESS
            st.info("Processing video...")

            progress_bar = st.progress(0)

            status_text = st.empty()

            processed_frames = 0

            for frame in processor.process_video(video_path):

                processed_frames += 1

                if total_frames > 0:

                    progress = min(
                        processed_frames / total_frames,
                        1.0
                    )

                    progress_bar.progress(progress)

                status_text.text(
                    f"Processing frame {processed_frames} of {total_frames}"
                )

                frame_rgb = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                display_area.image(
                    frame_rgb,
                    channels="RGB",
                    use_container_width=True
                )

            progress_bar.progress(1.0)

            status_text.success(
                "Processing completed!"
            )

            st.success(
                "Video analysis completed!"
            )

            st.divider()

            # VIDEO INFORMATION
            st.header("Video Information")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric(
                "Resolution",
                f"{width} × {height}"
            )

            col2.metric(
                "FPS",
                f"{fps:.2f}"
            )

            col3.metric(
                "Total Frames",
                total_frames
            )

            col4.metric(
                "Duration",
                f"{duration:.2f} sec"
            )

            st.divider()

            # OBJECT ANALYTICS
            st.header("Object Analytics")

            counts = processor.counter.get_counts(
                processor.detector.model.names
            )

            if counts:

                columns = st.columns(
                    min(len(counts), 4)
                )

                for index, (name, count) in enumerate(
                    counts.items()
                ):

                    with columns[index % len(columns)]:

                        st.metric(
                            name,
                            count
                        )

            else:

                st.info("No objects were tracked.")

            st.divider()

            # ZONE ANALYTICS
            st.header("Zone Analytics")

            st.metric(
                "Object detections inside zone (across frames)",
                processor.zone_counts
            )

            st.divider()

            # LINE CROSSING ANALYTICS
            st.header("Line Crossing Analytics")

            line_counts = processor.line_crossing.get_counts()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "IN",
                line_counts["in"]
            )

            col2.metric(
                "OUT",
                line_counts["out"]
            )

            col3.metric(
                "Total Crossings",
                line_counts["in"] + line_counts["out"]
            )

            st.divider()

            # HEATMAP ANALYTICS
            st.header("Heatmap Analytics")

            if processor.final_heatmap is not None:

                heatmap_rgb = cv2.cvtColor(
                    processor.final_heatmap,
                    cv2.COLOR_BGR2RGB
                )

                st.image(
                    heatmap_rgb,
                    caption="Object Detection Heatmap",
                    use_container_width=True
                )

            st.divider()

            # EXPORT ANALYTICS
            st.header("Export Analytics")

            export_data = []

            for name, count in counts.items():

                export_data.append({
                    "Analytics": "Object Count",
                    "Category": name,
                    "Value": count
                })

            export_data.append({
                "Analytics": "Zone Analytics",
                "Category": "Detections inside zone",
                "Value": processor.zone_counts
            })

            export_data.extend([
                {
                    "Analytics": "Line Crossing",
                    "Category": "IN",
                    "Value": line_counts["in"]
                },
                {
                    "Analytics": "Line Crossing",
                    "Category": "OUT",
                    "Value": line_counts["out"]
                },
                {
                    "Analytics": "Line Crossing",
                    "Category": "Total Crossings",
                    "Value": (
                        line_counts["in"] + line_counts["out"]
                    )
                }
            ])

            analytics_df = pd.DataFrame(export_data)

            st.dataframe(
                analytics_df,
                use_container_width=True
            )

            # CSV DOWNLOAD
            csv_data = analytics_df.to_csv(index=False)

            st.download_button(
                label="Download Analytics as CSV",
                data=csv_data,
                file_name="visiontrack_analytics.csv",
                mime="text/csv"
            )

            # JSON DOWNLOAD
            json_data = json.dumps(
                export_data,
                indent=4
            )

            st.download_button(
                label="Download Analytics as JSON",
                data=json_data,
                file_name="visiontrack_analytics.json",
                mime="application/json"
            )

        except Exception as error:

            st.error(
                f"Processing failed: {error}"
            )

        finally:

            if video_path and os.path.exists(video_path):
                os.remove(video_path)


# FOOTER
st.divider()

st.caption(
    "VisionTrack AI | Intelligent Video Analytics"
)
