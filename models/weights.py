# models/weights.py
# Nơi khai báo DUY NHẤT đường dẫn file trọng số của các mô hình YOLO.
#   - Đường dẫn được đổi thành tuyệt đối theo thư mục backend -> chạy server từ thư mục nào cũng được.
#   - Đổi mô hình: đặt biến môi trường tương ứng trong .env (đường dẫn tuyệt đối hoặc tương đối với thư mục backend).
#   - Module này không nạp PyTorch / Ultralytics nên đọc được cả khi chỉ cần thông tin (VD: /system/status).
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _resolve(env_name: str, default: str) -> str:
    path = os.getenv(env_name, "").strip() or default
    return os.path.normpath(path if os.path.isabs(path) else os.path.join(BASE_DIR, path))


VEHICLE_WEIGHTS = _resolve("VEHICLE_WEIGHTS", "weights/sieuphuongtien.pt")
LICENSE_PLATE_WEIGHTS = _resolve("LICENSE_PLATE_WEIGHTS", "weights/biensoxe (1).pt")
# Đọc chữ biển số: mô hình OCR biển số fast-plate-ocr cct-s-v2-global (ONNX, MIT) — xem models/ocr.py
OCR_WEIGHTS = _resolve("OCR_WEIGHTS", "weights/cct_s_v2_global.onnx")

# Đèn giao thông: mô hình riêng dengiaothong, 9 lớp đèn (models/traffic_light.py).
# Biến môi trường giữ tên COMBINED_WEIGHTS như cũ để .env đang có vẫn dùng được.
TRAFFIC_LIGHT_WEIGHTS = _resolve("COMBINED_WEIGHTS", "weights/dengiaothong (1).pt")


def weight_label(path: str) -> str:
    """Tên hiển thị / lưu DB của file trọng số: 'weights/sieuphuongtien.pt' (tương đối với backend),
    hoặc chỉ tên file nếu nằm ngoài thư mục backend."""
    try:
        rel = os.path.relpath(path, BASE_DIR)
    except ValueError:          # Windows: khác ổ đĩa
        rel = os.path.basename(path)
    if rel.startswith(".."):
        rel = os.path.basename(path)
    return rel.replace(os.sep, "/")
