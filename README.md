# YOLO Object Detection Web App

A simple computer vision web app built with Python, Streamlit, and Ultralytics YOLO.

The app allows users to upload an image, run object detection with a pretrained YOLO model, view detected objects with confidence scores, and download the annotated output image.

## Project Purpose

Object detection models are useful when users need to identify and localize objects in images. This project demonstrates a practical image-based detection workflow with a simple user interface, making it easier to test YOLO predictions without using command-line tools.

## Features

- Upload JPG or PNG images
- Run object detection using pretrained YOLO models
- Adjust the confidence threshold from the sidebar
- Display the original image and detected image side by side
- Show detected classes, confidence scores, and bounding box coordinates
- Download the annotated output image
- Clean and simple Python project structure

## Tech Stack

- Python
- Streamlit
- Ultralytics YOLO
- OpenCV
- Pillow
- Pandas
- Git and GitHub

## Demo Screenshots

### App Home

![App Home](assets/app_home.PNG)

### Multiple Object Detection Example

![Multiple Object Detection](assets/Multiple_objects_detected.PNG)

### Car Detection Example

![Car Detection](assets/car_detected_image.PNG)

### Detection Results Table

![Detection Results Table](assets/detected_table.png)

### Downloaded Detected Image

![Downloaded Detected Image](assets/detected_image.png)

## Folder Structure

```text
yolo_object_detection_webapp/
├── app.py
├── requirements.txt
├── README.md
├── assets/
│   └── README.md
├── sample_images/
│   └── README.md
├── src/
│   ├── detector.py
│   └── image_utils.py
└── tests/
    └── test_image_utils.py
```

## How It Works

1. The user uploads an image.
2. The app loads a pretrained YOLO model.
3. The model predicts objects in the uploaded image.
4. The app draws bounding boxes on the image.
5. The detected class names, confidence scores, and box coordinates are shown in a table.
6. The user can download the annotated output image.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
streamlit run app.py
```

## Important Python Version Note

For this project, Python 3.11 is recommended because PyTorch and Ultralytics dependencies are usually more stable with Python 3.11 than with the newest Python releases.

If you have Python 3.11 installed on Windows, you can create the environment with:

```bash
py -3.11 -m venv .venv
```

## Example Use Cases

This type of app can be adapted for:

- Product detection
- Vehicle detection
- Safety monitoring
- Retail shelf analysis
- Image inspection workflows
- Prototype demos for computer vision projects

## Limitations

- This is a portfolio prototype, not a production-ready monitoring system.
- The default pretrained YOLO model detects common COCO classes only.
- Custom object detection requires a custom labeled dataset and model training.
- Accuracy depends on image quality, object size, lighting, and model choice.
- Large images or heavier models may run slowly on CPU.

## Future Improvements

- Add support for custom YOLO model upload
- Add video detection
- Add webcam detection
- Add object counting by class
- Add cropped object export
- Add deployment on Streamlit Cloud
- Add support for custom-trained models

## Author

Aun Ali  
Applied AI, Machine Learning, and Computer Vision Developer  
GitHub: https://github.com/aun151214
