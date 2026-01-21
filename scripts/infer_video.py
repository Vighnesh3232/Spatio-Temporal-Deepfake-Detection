import sys
import cv2
import torch
import numpy as np
from torchvision.transforms.functional import resize
from torch.nn.functional import softmax

from src.models.fgstcn import FGSTCN
from src.utils.face_detector import FaceDetector


def load_video_frames(video_path, max_frames=64):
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


def build_face_clip(frames, T=16, size=224):
    detector = FaceDetector()
    face_frames = []

    step = max(1, len(frames) // T)

    for i in range(0, len(frames), step):
        if len(face_frames) >= T:
            break

        frame = frames[i]
        boxes, probs = detector.detect(frame)

        if len(boxes) == 0:
            continue

        x1, y1, x2, y2 = map(int, boxes[0])
        face = frame[y1:y2, x1:x2]

        if face.size == 0:
            continue

        face = cv2.resize(face, (size, size))
        face = face.astype(np.float32) / 255.0
        face_frames.append(face)

    # ---- fallback: pad with last face if needed ----
    if len(face_frames) == 0:
        raise ValueError("No face detected in video")

    while len(face_frames) < T:
        face_frames.append(face_frames[-1])


    clip = np.stack(face_frames[:T], axis=0)  # [T,H,W,3]
    clip = np.transpose(clip, (3, 0, 1, 2))   # [3,T,H,W]
    return torch.from_numpy(clip).unsqueeze(0)


def main(video_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = FGSTCN().to(device)
    model.load_state_dict(
        torch.load("checkpoints/fgstcn_r2plus1d18_cached.pt", map_location=device)
    )
    model.eval()

    frames = load_video_frames(video_path)
    clip = build_face_clip(frames).to(device)

    with torch.no_grad():
        logits, _ = model(clip)
        probs = softmax(logits, dim=1)
        conf, pred = torch.max(probs, dim=1)

    label = "FAKE" if pred.item() == 1 else "REAL"
    print(f"Prediction: {label}")
    print(f"Confidence: {conf.item():.3f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer_video.py <video_path>")
        sys.exit(1)

    main(sys.argv[1])
