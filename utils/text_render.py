# utils/text_render.py
# Vẽ chữ tiếng Việt có dấu lên khung hình OpenCV bằng Pillow + font IBM Plex (assets/fonts).
# cv2.putText chỉ vẽ được ASCII -> dùng module này cho thanh bên và bảng thông tin trên video kết quả.
import os
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

_FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")


@lru_cache(maxsize=None)
def _font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    """kind: 'sans' | 'sans-medium' | 'mono' | 'mono-medium'."""
    if kind.startswith("sans"):
        f = ImageFont.truetype(os.path.join(_FONT_DIR, "IBMPlexSans-Variable.ttf"), size)
        f.set_variation_by_axes([500 if kind.endswith("medium") else 400, 100])   # [độ đậm, độ rộng]
        return f
    name = "IBMPlexMono-Medium.ttf" if kind.endswith("medium") else "IBMPlexMono-Regular.ttf"
    return ImageFont.truetype(os.path.join(_FONT_DIR, name), size)


class TextLayer:
    """
    Gom các dòng chữ của 1 frame rồi vẽ một lượt bằng Pillow (có dấu tiếng Việt).
    Toạ độ (x, y) là đường chân chữ (baseline) bên trái, giống cv2.putText.
    """

    def __init__(self):
        self.items = []

    def add(self, x, y, text, color, size=13, kind="sans", align="left"):
        if text:
            self.items.append((x, y, str(text), color, size, kind, align))

    @staticmethod
    def width(text, size=13, kind="sans"):
        return int(round(_font(kind, size).getlength(str(text))))

    @classmethod
    def fit(cls, text, max_w, size=13, kind="sans"):
        """Cắt bớt kèm dấu … nếu chuỗi dài hơn max_w pixel."""
        text = str(text)
        if cls.width(text, size, kind) <= max_w:
            return text
        while text and cls.width(text + "…", size, kind) > max_w:
            text = text[:-1]
        return text.rstrip() + "…"

    def flush(self, canvas, x0, x1):
        """Vẽ toàn bộ chữ lên vùng canvas[:, x0:x1] (canvas BGR; màu truyền vào cũng là BGR)."""
        if not self.items:
            return
        img = Image.fromarray(np.ascontiguousarray(canvas[:, x0:x1]))   # kênh BGR giữ nguyên, màu cũng theo BGR
        draw = ImageDraw.Draw(img)
        for x, y, text, color, size, kind, align in self.items:
            draw.text((x - x0, y), text, font=_font(kind, size), fill=tuple(int(c) for c in color),
                      anchor="rs" if align == "right" else "ls")
        canvas[:, x0:x1] = np.asarray(img)
        self.items.clear()
