"""Underwater bubble detection and measurement - Streamlit app.

    streamlit run app.py
"""
import os
import tempfile
import time

import cv2
import streamlit as st

from bubbles.detector import ClassicalDetector, YoloDetector
from bubbles.pipeline import Result, VideoWriter, process_video, summarise, video_info
from bubbles.tracker import TrackerConfig

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "bubbles_yolo.pt")

st.set_page_config(page_title="Bubble Detection and Measurement", layout="wide")
st.title("Underwater Bubble Detection and Measurement")

with st.sidebar:
    st.header("Settings")
    model_name = st.selectbox("Detector", ["YOLOv8", "OpenCV (classical)"])
    conf = st.slider("Confidence threshold", 0.1, 0.9, 0.4, 0.05)
    width = st.select_slider("Processing width (px)", [640, 960, 1280], 960)


def load_detector():
    if model_name == "YOLOv8" and os.path.exists(MODEL_PATH):
        return YoloDetector(MODEL_PATH, conf=conf)
    if model_name == "YOLOv8":
        st.warning("models/bubbles_yolo.pt not found, using the OpenCV detector instead.")
    return ClassicalDetector()


def show_dashboard(slots, s):
    values = [
        ("Total bubbles detected", f"{s.total_unique}"),
        ("Currently visible", f"{s.visible_now}"),
        ("Average size", f"{s.avg_size_px:.1f} px"),
        ("Average speed", f"{s.avg_speed_pxs:.1f} px/s"),
        ("Maximum size", f"{s.max_size_px:.1f} px"),
        ("Maximum speed", f"{s.max_speed_pxs:.1f} px/s"),
    ]
    for slot, (label, value) in zip(slots, values):
        slot.metric(label, value)


def dashboard_slots():
    top, bottom = st.columns(3), st.columns(3)
    return [c.empty() for c in top + bottom]


# 1. Video upload
upload = st.file_uploader("Upload video (MP4)", type=["mp4"])
if upload is None:
    st.stop()

if st.session_state.get("video_name") != upload.name:
    path = os.path.join(tempfile.gettempdir(), f"upload_{int(time.time())}.mp4")
    with open(path, "wb") as f:
        f.write(upload.getbuffer())
    st.session_state.update(video_path=path, video_name=upload.name)
    st.session_state.pop("result", None)

video_path = st.session_state["video_path"]
fps, n_frames, w, h = video_info(video_path)
if n_frames <= 0:
    st.error("Could not read this video file.")
    st.stop()

col_in, col_out = st.columns(2)
with col_in:
    st.subheader("Input")
    st.video(video_path)
    st.caption(f"{w}x{h}, {fps:.0f} fps, {n_frames / fps:.1f} s")

# 2-5. Detection, tracking, size and speed
if st.button("Process video", type="primary"):
    detector = load_detector()
    result = Result()
    out_path = os.path.join(tempfile.gettempdir(), f"output_{int(time.time())}.mp4")
    writer = None

    with col_out:
        st.subheader("Processing")
        frame_view = st.empty()
    st.subheader("Analytics")
    slots = dashboard_slots()
    progress = st.progress(0.0)

    for i, frame, summary in process_video(video_path, detector, TrackerConfig(),
                                           max_width=width, result=result):
        if writer is None:
            writer = VideoWriter(out_path, fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
        if i % 2 == 0:
            frame_view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), width="stretch")
            show_dashboard(slots, summary)
        progress.progress(min(1.0, (i + 1) / n_frames))
    if writer:
        writer.close()

    last_visible = result.frame_stats[-1].visible if result.frame_stats else 0
    result.summary = summarise(result.tracks, last_visible)
    st.session_state.update(result=result, out_path=out_path)
    st.rerun()

# Results
result = st.session_state.get("result")
if result is not None:
    with col_out:
        st.subheader("Output")
        st.video(st.session_state["out_path"])
        with open(st.session_state["out_path"], "rb") as f:
            st.download_button("Download processed video", f, "bubbles_output.mp4", "video/mp4")

    # 6. Analytics dashboard
    st.subheader("Analytics")
    show_dashboard(dashboard_slots(), result.summary)
