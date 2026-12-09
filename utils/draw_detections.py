# utils/draw_detections.py
# Vẽ khung đèn tín hiệu lên video kết quả (khung biển số không vẽ để khỏi che biển — biển số hiện trên thanh bên).
import cv2

from utils.traffic_violation import LIGHT_CONF_THRESH


def draw_detections(frame, traffic_light_result):
    """Khung đèn giao thông màu theo trạng thái (đỏ / xanh / vàng), vẽ tại chỗ lên `frame` và trả về frame đó.
    Chỉ vẽ đèn đủ độ tin cậy mà luật vượt đèn đỏ dùng (LIGHT_CONF_THRESH) -> khung đèn trên video khớp kết luận."""
    res = traffic_light_result[0]
    for box in res.boxes if res.boxes is not None else []:
        if float(box.conf[0]) < LIGHT_CONF_THRESH:
            continue
        label = res.names[int(box.cls[0])]
        color = (0, 0, 255) if "red" in label else (0, 255, 0) if "green" in label else (0, 215, 255)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cv2.rectangle(frame, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), color, 1)   # đèn ở xa rất nhỏ -> nới khung 3 px
    return frame
