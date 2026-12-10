# models/traffic_light.py
# Đèn giao thông (mặc định weights/dengiaothong (1).pt — xem models/weights.py): 9 lớp đèn
# green/red/yellow + _light / _left_arrow / _right_arrow.
# Vẫn lọc theo TÊN lớp khi dự đoán (tham số classes): đổi sang mô hình gộp có thêm lớp khác (stop_line, helmet...)
# qua COMBINED_WEIGHTS thì kết quả vẫn chỉ chứa đèn.
from ultralytics import YOLO
from ultralytics.engine.results import Results

from models.weights import TRAFFIC_LIGHT_WEIGHTS
from models.yolo_types import INFER_KW, as_results

model = YOLO(TRAFFIC_LIGHT_WEIGHTS)

CLASSES = [
    "green_left_arrow", "green_light", "green_right_arrow",
    "red_left_arrow", "red_light", "red_right_arrow",
    "yellow_left_arrow", "yellow_light", "yellow_right_arrow",
]
_CLASS_IDS = [i for i, name in model.names.items() if name in CLASSES]


def detect_traffic_light(image, conf=0.25) -> list[Results]:
    return as_results(model.predict(source=image, conf=conf, classes=_CLASS_IDS, verbose=False, **INFER_KW))
