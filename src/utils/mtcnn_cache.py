import torch
from facenet_pytorch import MTCNN

_MTCNN = None

def get_mtcnn(device=None):
    global _MTCNN
    if _MTCNN is None:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        _MTCNN = MTCNN(
            image_size=224,
            margin=20,
            keep_all=True,
            device=dev
        )
    return _MTCNN
