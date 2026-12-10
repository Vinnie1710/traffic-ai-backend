# models/ocr.py — đọc chữ trên ảnh cắt biển số (do mô hình dò biển LICENSE_PLATE_WEIGHTS cắt ra) bằng mô hình OCR biển số.
#
# Mô hình: cct-s-v2-global của fast-plate-ocr (MIT, https://github.com/ankandrew/fast-plate-ocr), huấn luyện trên biển
# số nhiều nước, có Việt Nam. Ảnh cắt SÁT biển số (1 hoặc 2 dòng) -> 128x64 RGB -> đọc CẢ CHUỖI một lần: 10 ô ký tự,
# '_' = ô trống. Trên 33 biển có đáp án (video mẫu) đọc đúng hoàn toàn 85%, đúng 96% ký tự.
# Mọi biển của 1 khung hình đọc chung 1 lần chạy (read_plates): ~12 ms cho tới 8 biển trên GPU.
#
# File .onnx được chuyển sang PyTorch (onnx2torch) để chạy trên GPU bằng chính PyTorch CUDA của YOLO, rồi "đóng băng"
# với lô cố định OCR_BATCH (torch.jit.trace): đồ thị gốc tính lại kích thước ở mỗi bước nên chạy trực tiếp rất chậm.
import re
import warnings

import cv2
import numpy as np
import onnx
import torch
from onnx2torch import convert

from models.weights import OCR_WEIGHTS
from models.yolo_types import DEVICE

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
PAD_CHAR = "_"
MAX_SLOTS = 10
IMG_W, IMG_H = 128, 64
OCR_BATCH = 8                 # lô cố định của đồ thị đã đóng băng; nhiều biển hơn -> chạy nhiều lô

_device = torch.device("cpu" if DEVICE == "cpu" else f"cuda:{DEVICE}")


def _load_model():
    """-> (mô hình đã đóng băng, vị trí đầu ra biển số). Mô hình có thể có thêm đầu ra 'region' (nước của biển số,
    không dùng) -> chọn đầu ra biển số theo hình dạng (lô, MAX_SLOTS, số ký tự), không phụ thuộc thứ tự."""
    net = convert(onnx.load(OCR_WEIGHTS)).eval().to(_device)
    example = torch.zeros((OCR_BATCH, IMG_H, IMG_W, 3), dtype=torch.uint8, device=_device)
    with warnings.catch_warnings(), torch.inference_mode():
        warnings.simplefilter("ignore")              # cảnh báo "trace cố định kích thước": đúng ý muốn
        # Không cần .eval() sau trace: mô-đun trace chép cờ training từ net (đã .eval() ở trên) — freeze đòi eval
        traced = torch.jit.freeze(torch.jit.trace(net, example, check_trace=False))
        out = traced(example)
    outs = list(out) if isinstance(out, (list, tuple)) else [out]
    shape = (OCR_BATCH, MAX_SLOTS, len(ALPHABET))
    idx = next((i for i, o in enumerate(outs) if tuple(o.shape) == shape), None)
    if idx is None:
        raise RuntimeError(f"Mô hình OCR {OCR_WEIGHTS} không có đầu ra hình dạng {shape}: "
                           f"{[tuple(o.shape) for o in outs]}")
    return traced, (idx if len(outs) > 1 else None)


ocr_model, _PLATE_OUT = _load_model()

# Biển số Việt Nam: mã tỉnh 2 số + sê-ri 1–2 chữ (+ 1 số, biển xe máy) + 4–5 số -> chèn '-' giữa sê-ri và số thứ tự.
# Ưu tiên phần số 5 chữ số (biển hiện hành): 30E06972 -> 30E-06972, 29Y148985 -> 29Y1-48985.
_VN_PLATE = re.compile(r"^(\d{2}[A-Z]{1,2}\d??)(\d{4,5})$")


def format_plate(text: str) -> str:
    m = _VN_PLATE.match(text)
    return f"{m.group(1)}-{m.group(2)}" if m else text


def _prepare(img: np.ndarray) -> np.ndarray:
    """Ảnh BGR -> 128x64 RGB uint8 (thu nhỏ: INTER_AREA giữ nét chữ; phóng to: INTER_LINEAR)."""
    shrink = img.shape[1] > IMG_W or img.shape[0] > IMG_H
    img = cv2.resize(img, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_plates(plate_imgs, min_chars: int = 2) -> list:
    """
    Đọc NHIỀU ảnh cắt biển số (BGR) trong ít lần chạy mô hình nhất.
    Trả về [(chuỗi biển số đã định dạng, độ tin cậy trung bình các ký tự 0..1) hoặc (None, 0.0)] theo thứ tự ảnh vào.
    """
    out: list[tuple[str | None, float]] = [(None, 0.0)] * len(plate_imgs)
    idx = [i for i, img in enumerate(plate_imgs) if img is not None and img.size > 0 and min(img.shape[:2]) >= 5]
    if not idx:
        return out
    batch = np.stack([_prepare(plate_imgs[i]) for i in idx])
    probs = []
    with torch.inference_mode():
        for s in range(0, len(batch), OCR_BATCH):
            chunk = batch[s:s + OCR_BATCH]
            n = len(chunk)
            if n < OCR_BATCH:                          # đồ thị đóng băng cần đủ lô -> thêm ảnh trống
                chunk = np.concatenate([chunk, np.zeros((OCR_BATCH - n, IMG_H, IMG_W, 3), np.uint8)])
            res = ocr_model(torch.from_numpy(chunk).to(_device))
            res = res if _PLATE_OUT is None else res[_PLATE_OUT]
            probs.append(res[:n].float().cpu().numpy())
    probs = np.concatenate(probs)                      # (số biển, 10 ô, 37 ký tự) — đã qua softmax

    for i, p in zip(idx, probs):
        best = p.argmax(-1)
        chars = [ALPHABET[k] for k in best]
        keep = [j for j, c in enumerate(chars) if c != PAD_CHAR]
        if len(keep) < min_chars:
            continue
        text = "".join(chars[j] for j in keep)
        out[i] = (format_plate(text), float(np.mean(p[keep, best[keep]])))
    return out


def read_plate_details(plate_img) -> tuple:
    """Đọc 1 ảnh cắt biển số. Trả về (chuỗi biển số, độ tin cậy 0..1) hoặc (None, 0.0)."""
    return read_plates([plate_img])[0]
