# models/stop_line.py
# Vạch dừng nay lấy từ mô hình GỘP 3 loại (models/combined.py, weights_demo/3loaivpgt.pt).
# Giữ module này để code cũ "from models.stop_line import ..." vẫn chạy; không nạp file weights riêng nữa.
from models.combined import detect_stopline, model  # noqa: F401
