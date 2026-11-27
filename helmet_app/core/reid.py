"""core/reid.py
Mô-đun so sánh nhận diện khuôn mặt / đặc trưng ngoại hình người vi phạm (Person Re-Identification):
Sử dụng mạng nơ-ron MobileNetV3 trích xuất vector đặc trưng 576 chiều (Deep Visual Embedding)
để so sánh đối sánh ngoại hình giữa các khung hình và các góc quay khác nhau (camera cut/scene switch).
Giúp hệ thống gom đúng 1 người vi phạm xuyên suốt các phân cảnh của video clip.
"""
import cv2
import torch
import torchvision.models as models
import torchvision.transforms as T

_reid_model = None
_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_reid_model():
    global _reid_model
    if _reid_model is None:
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        m.classifier = torch.nn.Identity()
        m.eval()
        _reid_model = m
    return _reid_model


def extract_feature(crop):
    """
    Trích xuất vector đặc trưng chuẩn hóa L2 từ ảnh crop người vi phạm.
    """
    if crop is None or crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return None
    try:
        model = get_reid_model()
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tensor = _transform(rgb).unsqueeze(0)
        with torch.no_grad():
            emb = model(tensor)
            emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
        return emb
    except Exception:
        return None


def compute_similarity(emb1, emb2):
    """
    Tính độ tương đồng Cosine giữa 2 vector đặc trưng (từ 0.0 đến 1.0).
    """
    if emb1 is None or emb2 is None:
        return 0.0
    try:
        sim = torch.cosine_similarity(emb1, emb2).item()
        return max(0.0, float(sim))
    except Exception:
        return 0.0
