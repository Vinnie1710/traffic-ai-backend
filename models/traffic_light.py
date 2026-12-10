# models/traffic_light.py
# Đèn giao thông (TRAFFIC_LIGHT_WEIGHTS, xem models/weights.py): 9 lớp green/red/yellow + _light / _left_arrow /
# _right_arrow. Lọc theo TÊN lớp khi dự đoán (tham số classes): dùng mô hình gộp có thêm lớp khác (stop_line,
# helmet...) thì kết quả vẫn chỉ chứa đèn.
from ultralytics import YOLO
from ultralytics.engine.results import Results

from models.weights import TRAFFIC_LIGHT_WEIGHTS
from models.yolo_types import INFER_KW, as_results
from utils.traffic_violation import LIGHT_LABELS

model = YOLO(TRAFFIC_LIGHT_WEIGHTS)

CLASSES = sorted(LIGHT_LABELS)       # các lớp hệ thống dùng (api/analyze.py liệt kê trên trang Phân tích video)
_CLASS_IDS = [i for i, name in model.names.items() if name in LIGHT_LABELS]


def detect_traffic_light(image, conf=0.25) -> list[Results]:
    return as_results(model.predict(source=image, conf=conf, classes=_CLASS_IDS, verbose=False, **INFER_KW))
