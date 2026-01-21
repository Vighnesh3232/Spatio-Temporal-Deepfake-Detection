import streamlit as st
import torch
import cv2
import tempfile
import numpy as np

from src.models.fgstcn import FGSTCN
from src.utils.face_detector import FaceDetector

# -------------------------------
# Config
# -------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "checkpoints/fgstcn_r2plus1d18_cached.pt"
T = 16
SIZE = 224

# -------------------------------
# Load model
# -------------------------------
@st.cache_resource
def load_model():
    model = FGSTCN().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    return model

model = load_model()
face_detector = FaceDetector(device=DEVICE)

# -------------------------------
# Helper functions
# -------------------------------
def extract_frames(video_path, max_frames=64):
    cap = cv2.VideoCapture(video_path)
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame)
    cap.release()
    return frames

def build_face_clip(frames):
    faces = []
    for frame in frames:
        boxes, probs = face_detector.detect(frame)
        if boxes is not None and len(boxes) > 0:
            x1, y1, x2, y2 = boxes[0].astype(int)
            face = frame[y1:y2, x1:x2]
            face = cv2.resize(face, (SIZE, SIZE))
            faces.append(face / 255.0)

    if len(faces) < T:
        raise ValueError("Not enough face frames detected")

    clip = np.stack(faces[:T], axis=0)           # [T,H,W,3]
    clip = np.transpose(clip, (3, 0, 1, 2))      # [3,T,H,W]
    clip = torch.tensor(clip, dtype=torch.float32).unsqueeze(0)
    return clip

# -------------------------------
# Streamlit UI
# -------------------------------
st.set_page_config(page_title="Deepfake Video Detector", layout="centered")

st.title("🎭 Deepfake Video Detector")
st.write("Upload a video to check whether it is **Real** or **AI-generated (Deepfake)**.")

uploaded_file = st.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp:
        tmp.write(uploaded_file.read())
        video_path = tmp.name

    st.video(video_path)
    st.info("Processing video...")

    try:
        frames = extract_frames(video_path)
        clip = build_face_clip(frames).to(DEVICE)

        with torch.no_grad():
            logits, _ = model(clip)
            probs = torch.softmax(logits, dim=1)[0]
            confidence = probs[1].item()

        if confidence > 0.5:
            st.error(f"🟥 **FAKE video detected**\n\nConfidence: **{confidence:.2f}**")
        else:
            st.success(f"🟩 **REAL video detected**\n\nConfidence: **{1-confidence:.2f}**")

    except Exception as e:
        st.warning(str(e))
