import cv2
from src.utils.face_detector import FaceDetector

video_path = r"D:\ARM Research\FF++_Dataset\FaceForensics++_C23\original\507.mp4"

cap = cv2.VideoCapture(video_path)
ok, frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError("Could not read frame from video")

frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

detector = FaceDetector()
boxes, probs = detector.detect(frame_rgb)

print("Detected faces:", len(boxes))
if len(boxes) > 0:
    print("First box:", boxes[0], "prob:", probs[0])
