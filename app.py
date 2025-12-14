import streamlit as st
import cv2
from ultralytics import YOLO
import easyocr
import tempfile
import numpy as np
import pandas as pd

st.title("Smart Traffic System – ATCC + ANPR")

# -----------------------------
# Sidebar
# -----------------------------
mode = st.sidebar.selectbox("Select Mode", ["ATCC - Vehicle Counting", "ANPR - Number Plate Recognition"])

uploaded_file = st.file_uploader("Upload Image / Video", type=["jpg", "jpeg", "png", "mp4", "avi", "mov"])

# Lazy-load models to avoid heavy startup and handle missing files
VEHICLE_MODEL = None
PLATE_MODEL = None
OCR = None

def load_vehicle_model():
    global VEHICLE_MODEL
    if VEHICLE_MODEL is None:
        try:
            VEHICLE_MODEL = YOLO("yolov8n.pt")
        except Exception as e:
            st.error(f"Failed to load vehicle model: {e}")
    return VEHICLE_MODEL

def load_plate_model():
    global PLATE_MODEL
    if PLATE_MODEL is None:
        try:
            PLATE_MODEL = YOLO("models/anpr_detector.pt")
        except Exception as e:
            st.error(f"Failed to load plate model: {e}")
    return PLATE_MODEL

def load_ocr():
    global OCR
    if OCR is None:
        try:
            OCR = easyocr.Reader(['en'], gpu=False)
        except Exception as e:
            st.error(f"Failed to initialize OCR: {e}")
    return OCR

vehicle_classes = ["car", "truck", "bus", "motorcycle", "motorbike", "bicycle"]

def count_vehicles_yolo(frame):
    model = load_vehicle_model()
    if model is None:
        st.warning("Vehicle model not loaded. Install or place 'yolov8n.pt' in the project root.")
        return frame, {k:0 for k in ["car","truck","bus","motorcycle","bicycle"]}, 0

    results = model(frame, verbose=False)
    boxes = results[0].boxes

    summary = {
        "car": 0,
        "truck": 0,
        "bus": 0,
        "motorcycle": 0,
        "bicycle": 0
    }

    for box in boxes:
        cls = int(box.cls[0])
        name = VEHICLE_MODEL.names[cls].lower()

        # Normalize motorbike name
        if name == "motorbike":
            name = "motorcycle"

        if name in summary:
            summary[name] += 1

            # Draw boxes
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.putText(frame, name, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0,255,0), 2)

    total = sum(summary.values())
    return frame, summary, total


def run_anpr(frame):
    model = load_plate_model()
    ocr = load_ocr()

    if model is None:
        st.warning("Plate model not loaded. Place 'models/anpr_detector.pt' in the models/ folder.")
        return frame, {"plate":"NoModel"}

    if ocr is None:
        st.warning("OCR not initialized.")
        return frame, {"plate":"NoOCR"}

    plate_results = model(frame, conf=0.3, verbose=False)

    if len(plate_results[0].boxes) == 0:
        return frame, {"plate":"No Plate Found"}

    box = plate_results[0].boxes[0]
    x1, y1, x2, y2 = map(int, box.xyxy[0])
    plate_img = frame[y1:y2, x1:x2]

    text = ocr.readtext(plate_img, detail=0)
    plate_text = text[0] if text else "Not Readable"

    cv2.rectangle(frame, (x1,y1), (x2,y2), (255,0,0), 2)
    cv2.putText(frame, plate_text, (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,0,0), 2)

    # Parse plate and attempt registry lookup
    parsed, state_code, district = parse_plate(plate_text)
    state_name = STATE_CODES.get(state_code, "Unknown")
    registry = lookup_registry(parsed)

    info = {
        "plate": plate_text,
        "normalized": parsed,
        "state_code": state_code,
        "state": state_name,
        "district": district,
        "registry": registry,
    }

    return frame, info


# Plate parsing and registry lookup
import re
STATE_CODES = {
    "DL": "Delhi",
    "MH": "Maharashtra",
    "UP": "Uttar Pradesh",
    "TN": "Tamil Nadu",
    "KA": "Karnataka",
    "CH": "Chandigarh",
    "RJ": "Rajasthan",
    "PB": "Punjab",
    "WB": "West Bengal",
    "HR": "Haryana",
    "GJ": "Gujarat",
    "KL": "Kerala",
}

def parse_plate(text):
    if not text:
        return "", "", ""
    s = re.sub(r'[^A-Za-z0-9]', '', str(text)).upper()
    state = s[:2] if len(s) >= 2 else ""
    district = s[2:4] if len(s) >= 4 else ""
    return s, state, district

def lookup_registry(normalized_plate):
    try:
        import os
        csv_path = os.path.join(os.getcwd(), "plate_registry.csv")
        if not os.path.exists(csv_path):
            return None
        df = pd.read_csv(csv_path, dtype=str)
        df['plate_norm'] = df['plate'].str.replace(r'[^A-Za-z0-9]', '', regex=True).str.upper()
        row = df[df['plate_norm'] == normalized_plate]
        if row.empty:
            return None
        rec = row.iloc[0].to_dict()
        # Remove helper column
        rec.pop('plate_norm', None)
        return rec
    except Exception:
        return None



# -----------------------------
# RUN BUTTON
# -----------------------------
if uploaded_file:
    ext = uploaded_file.name.split(".")[-1].lower()

    # IMAGE MODE
    if ext in ["jpg", "jpeg", "png"]:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if mode == "ATCC - Vehicle Counting":
            out_img, summary, total = count_vehicles_yolo(frame)

            st.image(out_img, channels="BGR")

            st.subheader("Vehicle Summary")
            df = pd.DataFrame(summary.items(), columns=["Vehicle Type", "Count"])
            st.dataframe(df)

            st.success(f"Total Vehicles: {total}")

        elif mode == "ANPR - Number Plate Recognition":
            out_img, plate_info = run_anpr(frame)
            st.image(out_img, channels="BGR")

            if isinstance(plate_info, dict):
                st.subheader("Detected Plate")
                st.write(plate_info.get('plate', ''))
                st.write("Normalized:", plate_info.get('normalized', ''))
                st.write("State:", plate_info.get('state', 'Unknown'))
                if plate_info.get('registry') is not None:
                    st.subheader("Vehicle Registration Data")
                    st.dataframe(pd.DataFrame([plate_info.get('registry')]))
                else:
                    st.info("No registry entry found for this plate (local CSV lookup).")
            else:
                st.success(f"Detected Plate: {plate_info}")


    # VIDEO MODE
    else:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix="."+ext)
        tmp.write(uploaded_file.read())
        video_path = tmp.name

        cap = cv2.VideoCapture(video_path)
        stframe = st.empty()

        # Running summary
        summary_total = {
            "car": 0,
            "truck": 0,
            "bus": 0,
            "motorcycle": 0,
            "bicycle": 0
        }

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if mode == "ATCC - Vehicle Counting":
                processed, summary, total = count_vehicles_yolo(frame)

                # Add totals
                for key in summary_total:
                    summary_total[key] += summary[key]

                stframe.image(processed, channels="BGR")

            else:
                processed, plate = run_anpr(frame)
                stframe.image(processed, channels="BGR")

        cap.release()

        if mode == "ATCC - Vehicle Counting":
            st.subheader("Final Vehicle Summary")
            df = pd.DataFrame(summary_total.items(), columns=["Vehicle Type", "Count"])
            st.dataframe(df)
            st.success(f"Total Vehicles: {sum(summary_total.values())}")
