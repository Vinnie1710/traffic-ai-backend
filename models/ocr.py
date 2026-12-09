# models/ocr.py — đọc chữ trên ảnh cắt biển số: mô hình YOLO nhận diện TỪNG KÝ TỰ (weights_demo/kytu.pt),
# rồi ghép các ký tự theo vị trí thành chuỗi (biển 2 dòng: "dòng trên-dòng dưới").
import cv2
import numpy as np
from ultralytics import YOLO

from models.weights import OCR_WEIGHTS
from models.yolo_types import INFER_KW, as_results, to_numpy

ocr_model = YOLO(OCR_WEIGHTS)

OCR_MIN_CROP_WIDTH = 140      # ảnh biển hẹp hơn -> phóng to trước khi OCR
TWO_LINE_RATIO = 0.35         # tâm ký tự lệch dọc > 0.35 chiều cao ký tự -> biển 2 dòng
LINE_SEPARATOR = "-"          # nối dòng trên và dòng dưới


# ───────────────────────── Tăng nét ảnh biển trước khi OCR ─────────────────────────
def _gamma_lut(gamma: float) -> np.ndarray:
    return np.array([((i / 255.0) ** (1.0 / gamma)) * 255 for i in range(256)], dtype=np.uint8)


# Bù gamma theo độ sáng trung bình của biển: chói nắng -> kéo chữ đậm lại, bóng râm -> nâng sáng
_LUT_BRIGHT, _LUT_DARK, _LUT_NORMAL = _gamma_lut(0.82), _gamma_lut(1.25), _gamma_lut(0.95)
_SHARPEN = np.array([[0.0, -0.35, 0.0], [-0.35, 2.4, -0.35], [0.0, -0.35, 0.0]], dtype=np.float32)


def enhance_plate_crop(crop: np.ndarray, target_width: int = 160) -> np.ndarray:
    """Phóng to (Lanczos-4) nếu hẹp hơn target_width -> bù gamma kênh sáng (trung bình > 185: 0.82, < 85: 1.25,
    còn lại 0.95) -> CLAHE nhẹ (1.8, lưới 4x4) -> làm nét viền chữ."""
    if crop is None or crop.size == 0:
        return crop
    h, w = crop.shape[:2]
    if h < 4 or w < 4:
        return crop
    if w < target_width:
        scale = float(target_width) / float(w)
        crop = cv2.resize(crop, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LANCZOS4)
    l_ch, a_ch, b_ch = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB))
    mean_lum = float(np.mean(l_ch))
    l_ch = cv2.LUT(l_ch, _LUT_BRIGHT if mean_lum > 185 else _LUT_DARK if mean_lum < 85 else _LUT_NORMAL)
    l_ch = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(4, 4)).apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge([l_ch, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    return cv2.filter2D(enhanced, -1, _SHARPEN)


# ───────────────────────── Ghép ký tự thành chuỗi ─────────────────────────
def chars_to_text(boxes, classes, names, two_line_ratio=TWO_LINE_RATIO):
    """Khung các ký tự -> chuỗi biển số. Biển 2 dòng -> "dòng trên-dòng dưới"; biển 1 dòng -> trái sang phải."""
    if len(boxes) == 0:
        return ""
    cx = (boxes[:, 0] + boxes[:, 2]) / 2.0
    cy = (boxes[:, 1] + boxes[:, 3]) / 2.0
    mean_h = float(np.mean(boxes[:, 3] - boxes[:, 1]))
    if len(boxes) >= 2 and (cy.max() - cy.min()) > two_line_ratio * mean_h:
        split = (cy.max() + cy.min()) / 2.0
        lines = [np.where(cy < split)[0], np.where(cy >= split)[0]]
    else:
        lines = [np.arange(len(boxes))]
    parts = []
    for idx in lines:
        idx = idx[np.argsort(cx[idx])]
        line_str = "".join(str(names[int(classes[i])]) for i in idx if int(classes[i]) in names)
        if line_str:
            parts.append(line_str)
    return LINE_SEPARATOR.join(parts)


def _read_one(plate_img, conf_thresh=0.10, iou_thresh=0.45):
    if plate_img is None or plate_img.size == 0 or min(plate_img.shape[:2]) < 5:
        return None, 0.0
    crop_in = enhance_plate_crop(plate_img, target_width=max(OCR_MIN_CROP_WIDTH, plate_img.shape[1]))
    try:
        results = as_results(ocr_model.predict(source=crop_in, conf=conf_thresh, iou=iou_thresh,
                                               agnostic_nms=True, verbose=False, **INFER_KW))
    except Exception:
        return None, 0.0
    det = results[0].boxes if results else None
    if det is None or len(det) < 2:
        return None, 0.0
    text = chars_to_text(to_numpy(det.xyxy), to_numpy(det.cls), ocr_model.names)
    if not text:
        return None, 0.0
    return text, float(np.mean(to_numpy(det.conf)))


def read_plates(plate_imgs) -> list:
    """Đọc từng ảnh một (mỗi ảnh 1 lần chạy YOLO). Trả về [(chuỗi biển số, độ tin cậy 0..1) hoặc (None, 0.0)]."""
    return [_read_one(img) for img in plate_imgs]


def read_plate_details(plate_img) -> tuple:
    """Đọc 1 ảnh cắt biển số. Trả về (chuỗi biển số, độ tin cậy 0..1) hoặc (None, 0.0)."""
    return _read_one(plate_img)
