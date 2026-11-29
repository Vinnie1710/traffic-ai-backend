# models/traffic_light.py
# Đèn giao thông nay lấy từ mô hình GỘP 3 loại (models/combined.py, weights_demo/3loaivpgt.pt).
# Giữ module này để code cũ "from models.traffic_light import ..." vẫn chạy; không nạp file weights riêng nữa.
from models.combined import detect_traffic_light, model  # noqa: F401
