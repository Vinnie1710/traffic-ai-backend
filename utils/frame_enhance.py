# utils/frame_enhance.py
# Tăng nét / cân bằng sáng mỗi khung hình 1280x720 trước khi đưa vào các mô hình YOLO
# (CLAHE nhẹ kênh sáng + làm nét). Ảnh biển số đưa thẳng vào OCR, không qua bước này (models/ocr.py).
import cv2
import numpy as np


def _sharpen_kernel(amount: float) -> np.ndarray:
    """Lọc làm nét 3x3: tâm 1 + 4*amount, 4 điểm kề -amount (tổng = 1, không đổi độ sáng)."""
    return np.array([[0.0, -amount, 0.0],
                     [-amount, 1.0 + 4.0 * amount, -amount],
                     [0.0, -amount, 0.0]], dtype=np.float32)


def _clahe_lightness(img: np.ndarray, clip_limit: float, tile_grid: tuple) -> np.ndarray:
    """CLAHE chỉ trên kênh sáng L (không gian LAB) -> không làm đổi màu xe / đèn."""
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l_ch = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid).apply(l_ch)
    return cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)


def enhance_frame(frame: np.ndarray, sharpen_amount: float = 0.30, contrast_clip: float = 1.4) -> np.ndarray:
    """Khung hình BGR -> cân bằng sáng cục bộ (CLAHE 8x8) rồi làm nét."""
    if frame is None or frame.size == 0:
        return frame
    out = frame
    if contrast_clip > 1.0:
        out = _clahe_lightness(out, contrast_clip, (8, 8))
    if sharpen_amount > 0:
        out = cv2.filter2D(out, -1, _sharpen_kernel(sharpen_amount))
    return out
