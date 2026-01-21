import numpy as np
from src.utils.face_clip_extractor import extract_face_clip

video_path = r"D:\ARM Research\FF++_Dataset\FaceForensics++_C23\original\507.mp4"

clip = extract_face_clip(video_path, T=16, out_size=224)
print("clip shape:", clip.shape, "dtype:", clip.dtype, "min/max:", float(clip.min()), float(clip.max()))
