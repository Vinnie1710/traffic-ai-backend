# utils/labels.py
# Nhãn tiếng Việt dùng chung cho DB, API, báo cáo, main.py và thanh bên video kết quả.
# Không import database / torch -> main.py và utils/* dùng được mà không kết nối SQL Server.
import unicodedata
from typing import Optional

# Danh mục loại vi phạm: mã -> (tên, mô tả). database/seed_data.py nạp bảng violation_types từ đây;
# thuật toán (utils/traffic_violation.py, _mark_violation) gắn mã này cho từng xe vi phạm.
VIOLATION_TYPES = {
    "RED_LIGHT": ("Vượt đèn đỏ", "Đi thẳng / rẽ trái / rẽ phải khi đèn đỏ"),
    "STOP_LINE": ("Không dừng đúng vạch khi đèn đỏ", "Vượt qua vạch dừng và dừng lại trong giao lộ khi đèn đỏ"),
}


def fold_text(text: Optional[str]) -> str:
    """Bỏ dấu tiếng Việt + chữ thường: 'Vượt đèn đỏ' -> 'vuot den do'."""
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFD", text)
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower()



# (từ khoá trong tên lớp YOLO / dữ liệu cũ đã bỏ dấu, nhãn hiển thị) — xét theo thứ tự.
# Lớp của mô hình phương tiện: bicycle, bus, car, motorcycle, truck, van.
_VEHICLE_KEYWORDS = [
    (("motor", "xe may"), "Xe máy"),
    (("bicycle", "xe dap"), "Xe đạp"),
    (("bus", "buyt", "khach", "16 cho"), "Xe buýt"),
    (("container",), "Xe container"),
    (("fire", "cuu hoa"), "Xe cứu hỏa"),
    (("truck", "xe tai"), "Xe tải"),
    (("car", "van", "sedan", "o to", "oto", "xe hoi"), "Ô tô"),
]


def vehicle_label(raw: Optional[str]) -> Optional[str]:
    """Tên lớp YOLO / dữ liệu cũ -> tên loại xe tiếng Việt: 'motorcycle' -> 'Xe máy'. None nếu không rõ."""
    t = fold_text(raw).replace("_", " ").strip()
    if not t or t in ("xe", "unknown"):
        return None
    for keywords, label in _VEHICLE_KEYWORDS:
        if any(k in t for k in keywords):
            return label
    return (raw or "").strip() or None
