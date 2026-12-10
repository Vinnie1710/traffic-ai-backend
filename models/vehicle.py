# models/vehicle.py
# Phát hiện phương tiện (VEHICLE_WEIGHTS) + theo dõi ID qua các khung hình bằng ByteTrack.
from ultralytics import YOLO
from ultralytics.engine.results import Results

from models.weights import VEHICLE_WEIGHTS
from models.yolo_types import INFER_KW, as_results

model = YOLO(VEHICLE_WEIGHTS)


def track_vehicles(image) -> list[Results]:
    """persist=True: giữ ID xe giữa các lần gọi (utils/pipeline.reset_vehicle_tracker xoá khi sang video mới)."""
    return as_results(model.track(source=image, persist=True, tracker="bytetrack.yaml", conf=0.25, verbose=False,
                                  **INFER_KW))
