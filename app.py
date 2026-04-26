from __future__ import annotations

import pandas as pd
import streamlit as st
from PIL import Image

from src.detector import load_model, run_detection
from src.image_utils import pil_to_bytes


st.set_page_config(
    page_title="YOLO Object Detection Web App",
    page_icon="🎯",
    layout="wide",
)

st.title("YOLO Object Detection Web App")
st.write(
    "Upload an image, run object detection with a pretrained YOLO model, "
    "and review detected objects with confidence scores."
)

with st.sidebar:
    st.header("Settings")

    model_name = st.selectbox(
        "Model",
        options=["yolov8n.pt", "yolov8s.pt"],
        index=0,
        help="YOLOv8n is faster. YOLOv8s is usually more accurate but slower.",
    )

    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.35,
        step=0.05,
    )

    st.info(
        "The model runs locally on your machine. The first run may take longer "
        "because the pretrained model needs to be downloaded."
    )

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is None:
    st.warning("Upload a JPG or PNG image to start detection.")
    st.stop()

image = Image.open(uploaded_file).convert("RGB")

left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Original Image")
    st.image(image, use_container_width=True)

model = load_model(model_name)

with st.spinner("Running object detection..."):
    annotated_image, detections = run_detection(
        model=model,
        image=image,
        confidence=confidence,
    )

with right_col:
    st.subheader("Detected Image")
    st.image(annotated_image, use_container_width=True)

st.subheader("Detection Results")

if detections:
    df = pd.DataFrame(detections)
    st.dataframe(df, use_container_width=True)

    image_bytes = pil_to_bytes(annotated_image)
    st.download_button(
        label="Download detected image",
        data=image_bytes,
        file_name="detected_image.png",
        mime="image/png",
    )
else:
    st.info(
        "No objects were detected above the selected confidence threshold. "
        "Try lowering the confidence threshold or using a clearer image."
    )

st.divider()
st.caption("Portfolio project: Python, Streamlit, Ultralytics YOLO, OpenCV/Pillow.")
