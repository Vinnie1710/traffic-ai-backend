# models/combined.py
# Mô hình YOLO GỘP 3 loại (weights_demo/3loaivpgt.pt), thay cho 3 mô hình riêng trước đây:
#   - Đèn giao thông : green/red/yellow + _light / _left_arrow / _right_arrow (9 lớp)
#   - Vạch dừng      : stop_line
#   - Mũ bảo hiểm    : helmet / no_helmet
# Chạy 1 lần trên mỗi khung hình rồi TÁCH kết quả theo tên lớp thành 3 Results riêng, để phần còn lại của
# pipeline (parse_traffic_lights, StoplineStabilizer, HelmetViolationDetector, draw_detections) dùng như cũ.
import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

from models.weights import COMBINED_WEIGHTS
from models.yolo_types import INFER_KW, as_results, to_numpy

model = YOLO(COMBINED_WEIGHTS)

LIGHT_CLASSES = {
    "green_left_arrow", "green_light", "green_right_arrow",
    "red_left_arrow", "red_light", "red_right_arrow",
    "yellow_left_arrow", "yellow_light", "yellow_right_arrow",
}
STOP_LINE_CLASSES = {"stop_line"}
HELMET_CLASSES = {"helmet", "no_helmet"}

GROUPS = {
    "Traffic Light": LIGHT_CLASSES,
    "Stop Line": STOP_LINE_CLASSES,
    "Helmet": HELMET_CLASSES,
}


def detect_combined(image, conf=0.25) -> dict[str, list[Results]]:
    """
    Chạy mô hình gộp 1 lần, trả về {"Traffic Light": [Results], "Stop Line": [Results], "Helmet": [Results]}.
    Mỗi Results chỉ giữ các khung thuộc nhóm đó (names vẫn là bảng tên lớp đầy đủ của mô hình gộp,
    nên mọi chỗ đọc nhãn bằng names[cls] vẫn đúng).
    """
    r = as_results(model.predict(source=image, conf=conf, verbose=False, **INFER_KW))[0]
    names = r.names
    cls = to_numpy(r.boxes.cls).astype(int) if r.boxes is not None and len(r.boxes) else np.zeros(0, dtype=int)
    out = {}
    for key, wanted in GROUPS.items():
        idx = np.array([i for i, c in enumerate(cls) if names.get(int(c)) in wanted], dtype=int)
        out[key] = [r[idx]]
    return out


def detect_traffic_light(image) -> list[Results]:
    """Chỉ các khung đèn giao thông (tương thích với models/traffic_light.py cũ)."""
    return detect_combined(image)["Traffic Light"]


def detect_stopline(image) -> list[Results]:
    """Chỉ các khung vạch dừng (tương thích với models/stop_line.py cũ)."""
    return detect_combined(image)["Stop Line"]


def detect_helmet(image) -> list[Results]:
    """Chỉ các khung đầu người helmet / no_helmet (tương thích với models/helmet.py cũ)."""
    return detect_combined(image)["Helmet"]
