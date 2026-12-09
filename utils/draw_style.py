# utils/draw_style.py
# Bảng màu + hình vẽ dùng chung cho phần vẽ lên video kết quả: thanh bên (violation_sidebar.py) và bảng thống kê
# HUD (traffic_violation.py). Cùng token màu với giao diện web: --bg-deep, --card, --raised, --line, --t1/--t2/--t3,
# --signal, --positive. Màu theo thứ tự BGR của OpenCV.
import cv2

C_BG = (13, 9, 8)              # #08090d nền thanh bên / nền bảng HUD
C_CARD = (25, 20, 18)          # #121419 thẻ
C_RAISED = (36, 29, 26)        # #1a1d24 ô ảnh trống
C_LINE = (34, 31, 29)          # đường kẻ mảnh trên nền thanh bên
C_LINE_HUD = (48, 44, 41)      # viền bảng HUD (sáng hơn một chút vì nằm đè lên video)
C_T1 = (243, 239, 237)         # #edeff3 chữ chính
C_T2 = (179, 168, 164)         # #a4a8b3 chữ phụ
C_T3 = (143, 130, 125)         # #7d828f chữ mờ, meta
C_SIGNAL = (77, 72, 229)       # #e5484d vi phạm
C_OK = (138, 195, 76)          # #4cc38a hợp lệ / nhận diện được


def rounded_rect(img, pt1, pt2, color, thickness=1, r=6, fill=None):
    """Hình chữ nhật góc bo tròn bán kính r: viền màu `color` (thickness 0 = không viền), nền `fill` nếu có."""
    x1, y1 = pt1
    x2, y2 = pt2
    if fill is not None:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), fill, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), fill, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, fill, -1, cv2.LINE_AA)
    if thickness > 0:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def dot(img, x, y, color, r=3):
    """Chấm tròn đặc (đánh dấu trạng thái)."""
    cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
