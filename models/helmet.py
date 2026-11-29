# models/helmet.py
# Mũ bảo hiểm nay lấy từ mô hình GỘP 3 loại (models/combined.py, weights_demo/3loaivpgt.pt).
# Giữ module này để code cũ "from models.helmet import ..." vẫn chạy; không nạp file weights riêng nữa.
from models.combined import detect_helmet, model  # noqa: F401
