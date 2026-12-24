# models/license_plate.py
# Mô hình dò vị trí biển số (LICENSE_PLATE_WEIGHTS). utils/plate_reader.py chạy nó trên vùng đuôi từng xe của khung gốc;
# đọc chữ trên ảnh cắt biển do models/ocr.py làm.
from ultralytics import YOLO
from ultralytics.engine.results import Results

from models.weights import LICENSE_PLATE_WEIGHTS
from models.runtime import INFER_KW, as_results, graph_yolo

model = YOLO(LICENSE_PLATE_WEIGHTS)
# Vùng đuôi xe mỗi xe 1 cỡ -> ảnh vào mô hình có nhiều kích thước; mỗi kích thước tốn 1 CUDA graph, tối đa 48 graph.
MAX_GRAPHS = 48


def detect_plates(image, conf) -> list[Results]:
    """Dò biển số trên ảnh `image` (BGR). Phần tính toán mạng chạy bằng CUDA graph (models/runtime.py)."""
    res = as_results(model.predict(image, conf=conf, verbose=False, **INFER_KW))
    graph_yolo(model, "mô hình dò biển", max_graphs=MAX_GRAPHS)
    return res
