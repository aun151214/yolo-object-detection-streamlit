from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO


@st.cache_resource
def load_model(model_name: str) -> YOLO:
    """
    Load a pretrained YOLO model.

    The first run may download the model weights automatically.
    Streamlit caches the loaded model so repeated detections are faster.
    """
    return YOLO(model_name)


def run_detection(model: YOLO, image: Image.Image, confidence: float) -> tuple[Image.Image, list[dict[str, Any]]]:
    """
    Run object detection on a PIL image and return:
    1. An annotated PIL image
    2. A list of detection dictionaries
    """
    results = model.predict(
        source=image,
        conf=confidence,
        verbose=False,
    )

    result = results[0]
    annotated_array = result.plot()
    annotated_image = Image.fromarray(np.asarray(annotated_array)[..., ::-1])

    detections: list[dict[str, Any]] = []

    if result.boxes is None:
        return annotated_image, detections

    class_names = result.names

    for box in result.boxes:
        class_id = int(box.cls[0].item())
        confidence_score = float(box.conf[0].item())
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        detections.append(
            {
                "class": class_names[class_id],
                "confidence": round(confidence_score, 3),
                "x1": round(x1, 1),
                "y1": round(y1, 1),
                "x2": round(x2, 1),
                "y2": round(y2, 1),
            }
        )

    return annotated_image, detections
