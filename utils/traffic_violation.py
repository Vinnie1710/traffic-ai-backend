# utils/traffic_violation.py
# Luật vượt đèn đỏ dựa trên các VÙNG vẽ sẵn cho từng địa điểm. Giải thích đầy đủ + số liệu: traffic_violation.md
#   - bottom: làn chờ, MÉP TRÊN = VẠCH DỪNG; chỉ xe xuất hiện ở đây mới được theo dõi
#   - straight: phần giao lộ ngay sau làn chờ
#   - left / right: lối ra rẽ trái / rẽ phải
#   - lights: ROI đèn tín hiệu; màu đọc từ điểm ảnh trong ROI (LightReader), không dùng mô hình nhận diện đèn
# "Qua vạch" = RỜI KHỎI làn chờ (không dùng AI phát hiện vạch dừng).
#
#   APPROACHING  xe trong làn chờ
#        │       ra ngoài làn chờ CROSS_CONFIRM_FRAMES khung liên tiếp -> đã qua vạch, ghi lại đèn LÚC QUA VẠCH
#        ▼
#   OBSERVING    xác định hướng đi, VÙNG RẼ ĐƯỢC ƯU TIÊN:
#        │       - vào vùng rẽ trái / rẽ phải -> rẽ
#        │       - đi hết vùng đi thẳng mà không vào vùng rẽ -> đi thẳng
#        │       - mất dấu giữa chừng -> đoán theo vị trí cuối (_mark_lost); không chắc thì chỉ phạt khi đèn cấm MỌI hướng
#        ▼
#   VIOLATION / LEGITIMATE (rẽ hợp lệ) / LEGAL_PASS (đi thẳng hợp lệ): so hướng đi với đèn lúc qua vạch
#
#   IGNORED      xe chưa từng vào làn chờ (hướng khác, vỉa hè, làn ngược chiều) -> không xét
#
# Lỗi "không dừng đúng vạch": qua vạch (hoặc đầu xe đè lên vạch) khi đèn đỏ rồi đứng yên quá observe_seconds.
# Dùng đèn LÚC QUA VẠCH, không phải đèn hiện tại: xe vào giao lộ khi đèn xanh rồi đèn mới chuyển đỏ là hợp lệ.
import math
from collections import deque

import cv2
import numpy as np

# ───────────────────────────── Tham số ─────────────────────────────
LIGHT_CONFIRM_SEC = 0.5      # 1 màu phải thấy >= LIGHT_CONFIRM_HITS lần trong 0.5 s mới tính (chống nhầm thoáng qua)
LIGHT_CONFIRM_HITS = 3
LIGHT_HOLD_SEC = 5.0         # bóng đèn tạm không thấy (LED nháy, bị che) vẫn coi là sáng thêm 5 s
# Điểm ảnh của bóng đèn ĐANG SÁNG (thang HSV của OpenCV). Frontend (zone-editor/light-color.ts) dùng ĐÚNG các ngưỡng
# này để tô viền ROI lúc vẽ: đổi một bên phải đổi bên kia.
LIGHT_MIN_V = 170            # độ sáng tối thiểu
LIGHT_MIN_S = 80             # độ đậm màu tối thiểu
LIGHT_MIN_AREA = 0.03        # màu thắng phải chiếm >= 3% diện tích ROI, ít hơn = đèn tắt / không đọc được
# Sắc độ OpenCV 0..179: đỏ quanh 0 (gồm 165..179), vàng (đèn LED vàng lên hình ngả cam), xanh (LED xanh ngả xanh ngọc)
LIGHT_HUE_BANDS = {"red": ((0, 8), (165, 179)), "yellow": ((9, 32),), "green": ((40, 100),)}

LINE_BAND_PX = 6             # tâm đáy xe phải ra ngoài làn chờ quá 6 px mới tính là "đã ra khỏi" (chống rung khung)
CROSS_CONFIRM_FRAMES = 3     # số khung liên tiếp ở ngoài làn chờ để xác nhận đã qua vạch
STILL_PX = 15                # sau observe_seconds mà đi chưa tới 15 px = đứng yên trong giao lộ
LEAVE_CONFIRM_SEC = 0.5      # ra khỏi vùng đi thẳng liên tục 0.5 s (không vào vùng rẽ) mới chốt "đi thẳng"
# Chỉ chốt "đi thẳng" khi xe đã ra khỏi làn chờ ít nhất 1,5 THÂN XE (chiều cao khung xe, tự co giãn theo khoảng cách
# tới camera): xe đang rẽ mà bị mất dấu giữa giao lộ thường chưa đi xa tới vậy.
STRAIGHT_MIN_LENGTHS = 1.5
# Xe đã ra ngang khỏi vùng đi thẳng rồi mất dấu (VD khuất sau cột) khi cách đúng MỘT vùng rẽ <= 1 thân xe -> rẽ hướng đó.
TURN_ADJACENT_LENGTHS = 1.0
# Đầu xe = đáy khung xe dịch lên 1/4 chiều cao khung (camera nhìn từ phía sau nên đáy khung là bánh SAU). Dùng để bắt
# xe dừng ĐÈ LÊN vạch: bánh sau chưa qua vạch nhưng thân xe đã lố qua.
FRONT_LENGTH_FRAC = 0.25
LOST_SEC = 1.0               # không thấy xe 1 s -> mất dấu
FORGET_SEC = 10.0            # không thấy xe 10 s (đã kết luận / mất dấu từ lâu) -> bỏ khỏi bộ nhớ

# Vùng ra: khoá trong cấu hình địa điểm -> hướng đi. "bottom" là làn chờ, không phải vùng ra.
ZONE_DIRECTIONS = {"left": "LEFT", "straight": "STRAIGHT", "right": "RIGHT"}
ZONE_LABELS = {"bottom": "Làn chờ", "left": "Rẽ trái", "straight": "Đi thẳng", "right": "Rẽ phải"}
# BGR, cùng màu với trang vẽ vùng (frontend zone-editor): xanh ngọc / lam / lục / hổ phách
ZONE_COLORS = {"bottom": (238, 211, 34), "left": (250, 165, 96), "straight": (128, 222, 74), "right": (36, 191, 251)}


class VehicleStatus:
    APPROACHING = "APPROACHING"
    OBSERVING = "OBSERVING"
    VIOLATION = "VIOLATION"
    LEGITIMATE = "LEGITIMATE"
    LEGAL_PASS = "LEGAL_PASS"
    IGNORED = "IGNORED"


# ───────────────────────────── Đèn tín hiệu và luật ─────────────────────────────
# Màu đèn theo HƯỚNG ĐI: {'LEFT' | 'STRAIGHT' | 'RIGHT': 'red' | 'yellow' | 'green' | None (chưa thấy đèn sáng)}.
# Mỗi hướng lấy màu từ các ROI đèn gán cho vùng ra đó: MŨI TÊN đang sáng thì theo mũi tên, không thì theo ĐÈN TRÒN.
LIGHT_COLORS = ("red", "yellow", "green")
LIGHT_KINDS = ("arrow", "round")       # thứ tự ưu tiên khi nhiều loại đèn cùng điều khiển 1 vùng ra


def combine_colors(colors) -> str | None:
    """Nhiều đèn cùng loại điều khiển 1 hướng (VD 2 cột mũi tên trái): có đèn đỏ -> đỏ, rồi xanh, rồi vàng."""
    return next((c for c in ("red", "green", "yellow") if c in colors), None)


def direction_allowed(states, direction) -> bool:
    """Hướng bị cấm khi đèn của hướng đó đang ĐỎ. Vàng không phạt (hệ thống không đo được quãng phanh, không phân
    biệt được vàng nhấp nháy); chưa thấy đèn nào của hướng đó sáng (None) cũng không phạt."""
    return states.get(direction) != "red"


def stop_forbidden(states) -> bool:
    """Điều kiện lỗi dừng sai vạch (qua vạch rồi đứng yên trong giao lộ): đèn hướng đi thẳng đỏ; địa điểm không có
    vùng đi thẳng thì khi đèn mọi hướng đều đỏ."""
    if "STRAIGHT" in states:
        return states["STRAIGHT"] == "red"
    return bool(states) and all(s == "red" for s in states.values())


# ───────────────────────────── Đọc màu đèn từ điểm ảnh ─────────────────────────────
# Đếm điểm ảnh SÁNG + ĐẬM MÀU trong từng ROI đèn theo dải sắc độ đỏ / vàng / xanh, trên khung GỐC (đèn ở xa chỉ vài
# chục điểm ảnh trên khung 720p). Kết quả từng khung được làm mượt ở TrafficViolationTracker._update_lights.
def classify_light(crop: np.ndarray, mask: np.ndarray) -> str | None:
    """Ảnh BGR quanh 1 ROI + mặt nạ (True = trong ROI) -> 'red' | 'yellow' | 'green' | None (tắt / không rõ)."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h = hsv[..., 0]
    lit = mask & (hsv[..., 2] >= LIGHT_MIN_V) & (hsv[..., 1] >= LIGHT_MIN_S)
    counts = {color: int(sum(np.count_nonzero(lit & (h >= lo) & (h <= hi)) for lo, hi in bands))
              for color, bands in LIGHT_HUE_BANDS.items()}
    color = max(counts, key=counts.__getitem__)
    return color if counts[color] >= LIGHT_MIN_AREA * max(1, int(np.count_nonzero(mask))) else None


class LightReader:
    """Đọc màu các ROI đèn trên mỗi khung. polygons: [[[x, y], ...], ...] tọa độ tỉ lệ 0..1 của khung hình.
    Mặt nạ từng ROI tính sẵn theo cỡ khung (khung gốc mọi khung cùng cỡ) -> mỗi khung chỉ cắt vài vùng nhỏ."""

    def __init__(self, polygons):
        self._polys = [np.asarray(p, dtype=np.float32) for p in polygons]
        self._size = None
        self._regions = []

    def _prepare(self, width: int, height: int) -> None:
        self._regions = []
        for poly in self._polys:
            pts = np.round(poly * [width, height]).astype(np.int32)
            x0, y0 = np.maximum(pts.min(axis=0), 0)
            x1, y1 = np.minimum(pts.max(axis=0) + 1, [width, height])
            mask = np.zeros((max(1, y1 - y0), max(1, x1 - x0)), np.uint8)
            cv2.fillPoly(mask, [(pts - [x0, y0]).astype(np.int32)], 255)
            self._regions.append((int(x0), int(y0), int(x1), int(y1), mask > 0))
        self._size = (width, height)

    def read(self, frame: np.ndarray) -> list[str | None]:
        """Màu đang sáng của từng ROI (cùng thứ tự polygons) trên khung `frame` (BGR, nên là khung gốc)."""
        h, w = frame.shape[:2]
        if self._size != (w, h):
            self._prepare(w, h)
        return [classify_light(frame[y0:y1, x0:x1], mask) if x1 > x0 and y1 > y0 else None
                for x0, y0, x1, y1, mask in self._regions]


def inside(polygon, point) -> bool:
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


def stop_line_of(polygon) -> tuple[tuple[float, float], tuple[float, float]]:
    """Vạch dừng = cạnh TRÊN CÙNG của làn chờ trong các cạnh nằm ngang nhiều hơn nằm dọc (|dx| > |dy|).
    Không tính các cạnh bên (lề đường, dải phân cách) dù chúng xiên."""
    pts = [(float(x), float(y)) for x, y in polygon]
    edges = [(pts[i], pts[(i + 1) % len(pts)]) for i in range(len(pts))]
    flat = [e for e in edges if abs(e[1][0] - e[0][0]) > abs(e[1][1] - e[0][1])] or edges
    return min(flat, key=lambda e: e[0][1] + e[1][1])


def zones_to_pixels(zones, width, height) -> dict:
    """{'left': [[x, y], ...] (tỉ lệ 0..1)} -> {'left': mảng đa giác pixel}. Bỏ vùng rỗng / ít hơn 3 điểm."""
    out = {}
    for name, points in (zones or {}).items():
        if name in ZONE_LABELS and points and len(points) >= 3:
            out[name] = np.array([[x * width, y * height] for x, y in points], dtype=np.float32)
    return out


# ───────────────────────────── Theo dõi xe ─────────────────────────────
class TrafficViolationTracker:
    def __init__(self, fps, zones, frame_size=(1280, 720), observe_seconds=5.0):
        """zones: các vùng của địa điểm, tọa độ tỉ lệ 0..1 —
        {'bottom': [[x, y], ...], 'left': ..., 'straight': ..., 'right': ...,
         'lights': [{'points': [[x, y], ...], 'kind': 'round' | 'arrow', 'controls': ['left', 'straight', ...]}, ...]}.
        Mỗi vùng ra phải có ít nhất 1 ROI đèn điều khiển."""
        self.fps = max(float(fps), 1.0)
        self.zones = zones_to_pixels(zones, *frame_size)                # để vẽ
        bottom = self.zones.get("bottom")
        self.exits = {k: p for k, p in self.zones.items() if k in ZONE_DIRECTIONS}
        if bottom is None or not self.exits:
            raise ValueError("Địa điểm chưa vẽ đủ vùng: cần làn chờ và ít nhất một vùng ra")
        self.bottom: np.ndarray = bottom                                # đa giác làn chờ (pixel), luôn có
        # Vạch dừng (cạnh trên của làn chờ) + phía "đã vượt qua vạch" = phía không chứa tâm làn chờ
        self.stop_line = stop_line_of(bottom)
        self._beyond = -1.0 if sum(self._side_of_stop_line(p) for p in bottom) > 0 else 1.0

        # ROI đèn: đa giác pixel (để vẽ), loại, các vùng ra điều khiển. Màu do LightReader đọc.
        lights = (zones or {}).get("lights") or []
        w, h = frame_size
        self.light_polys = [np.array([[x * w, y * h] for x, y in lt["points"]], dtype=np.int32) for lt in lights]
        self.light_kinds = [lt.get("kind", "round") for lt in lights]
        self.light_controls = [[n for n in lt.get("controls", []) if n in self.exits] for lt in lights]
        uncontrolled = [ZONE_LABELS[n] for n in self.exits if not any(n in ctl for ctl in self.light_controls)]
        if uncontrolled:
            raise ValueError(f"Chưa vẽ / gán đèn tín hiệu cho vùng: {', '.join(uncontrolled)} "
                             "(trang Phân tích video -> Vẽ vùng)")
        self.observe_seconds = float(observe_seconds)
        self.max_observe_frames = max(int(self.fps * self.observe_seconds), 20)
        self.lost_frames = max(int(self.fps * LOST_SEC), 10)
        self.leave_frames = max(int(self.fps * LEAVE_CONFIRM_SEC), 3)
        self.forget_frames = int(self.fps * FORGET_SEC)
        self.light_hold_frames = int(self.fps * LIGHT_HOLD_SEC)
        self.light_confirm_window = max(int(self.fps * LIGHT_CONFIRM_SEC), 3)

        self.vehicles = {}        # track_id -> thông tin xe (xem _new_vehicle)
        # màu ổn định của từng ROI đèn (viền ROI trên video) / theo hướng đi (luật + tô vùng ra); None = chưa thấy sáng
        self.light_states: list[str | None] = [None] * len(lights)
        self.states: dict[str, str | None] = {ZONE_DIRECTIONS[n]: None for n in self.exits}
        self._light_hits: list[dict[str, deque]] = [{c: deque() for c in LIGHT_COLORS} for _ in lights]  # khung đọc ra màu
        self._light_seen: list[dict[str, int]] = [{} for _ in lights]   # màu -> khung cuối cùng thấy màu đó ỔN ĐỊNH

        self.violation_count = 0          # mọi loại vi phạm (vượt đèn đỏ + không dừng đúng vạch)
        self.legitimate_right_count = 0
        self.legitimate_left_count = 0

    @property
    def legitimate_turn_count(self) -> int:
        return self.legitimate_right_count + self.legitimate_left_count

    def plate_candidates(self, vehicle_boxes):
        """Khung các xe có thể cần biển số cho hồ sơ vi phạm:
        - đang ở làn chờ (APPROACHING): gần camera nhất nên biển rõ nhất; xe có thể vượt đèn khi qua vạch;
        - đã qua vạch khi đèn lúc qua vạch cấm ít nhất một hướng, chưa kết luận (OBSERVING);
        - đã kết luận vi phạm, còn thấy trên khung.
        Xe qua vạch khi mọi hướng đều được đi và xe đã kết luận hợp lệ không bao giờ vi phạm -> không đọc.
        Đọc ngay từ làn chờ vì đợi xe qua vạch thì xe đã xa camera, biển nhỏ dễ đọc sai."""
        out = []
        for box in vehicle_boxes if vehicle_boxes is not None else []:
            v = self.vehicles.get(int(box.id[0])) if box.id is not None else None
            if v is None:
                continue
            st = v["status"]
            if st in (VehicleStatus.APPROACHING, VehicleStatus.VIOLATION) or (
                    st == VehicleStatus.OBSERVING and self._may_violate(v)):
                out.append(box)
        return out

    def _may_violate(self, v) -> bool:
        """Đèn lúc qua vạch cấm một hướng có vùng ra, hoặc thoả điều kiện lỗi dừng sai vạch."""
        states = v["cross_lights"]
        return stop_forbidden(states) or not all(direction_allowed(states, ZONE_DIRECTIONS[n]) for n in self.exits)

    # ── mỗi khung hình ──
    def update(self, frame_idx, vehicle_boxes, vehicle_names, light_colors=None):
        """light_colors: màu đọc được của từng ROI đèn ở khung này (LightReader.read, cùng thứ tự
        zones['lights']); None = khung này không đọc đèn (giữ trạng thái ổn định)."""
        states = self._update_lights(light_colors, frame_idx)

        for box in vehicle_boxes if vehicle_boxes is not None else []:
            if box.id is None:
                continue
            tid = int(box.id[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            pos = ((x1 + x2) // 2, y2)                      # tâm đáy xe = điểm chạm mặt đường
            # Khoảng cách từ xe ra tới mép làn chờ (px): <= 0 = còn trong làn chờ, > 0 = đã ra ngoài bấy nhiêu px
            depth = -cv2.pointPolygonTest(self.bottom, (float(pos[0]), float(pos[1])), True)
            waiting = depth <= 0

            v = self.vehicles.get(tid)
            if v is None:
                v = self.vehicles[tid] = self._new_vehicle(waiting)
            v.update(bbox=(x1, y1, x2, y2), class_name=vehicle_names.get(int(box.cls[0]), "xe"), last_frame=frame_idx,
                     depth=depth)

            if v["status"] == VehicleStatus.IGNORED and waiting:       # xe từ ngoài đi vào làn chờ
                v.update(status=VehicleStatus.APPROACHING, reason="Tiếp cận vạch dừng")
            if v["status"] == VehicleStatus.APPROACHING:
                self._check_crossing(v, pos, depth > LINE_BAND_PX, frame_idx, states)
                if v["status"] == VehicleStatus.APPROACHING:     # bánh sau chưa qua vạch: đầu xe có đè vạch không
                    self._check_front_over(v, (x1, y1, x2, y2), frame_idx, states)
            elif v["status"] == VehicleStatus.OBSERVING:
                self._check_exit(v, pos, frame_idx)

        self._mark_lost(frame_idx)

    def forget_stale(self, frame_idx) -> list:
        """Bỏ các xe không thấy quá FORGET_SEC: video dài không phình bộ nhớ, mỗi khung không phải duyệt lại
        mọi xe từng xuất hiện. Trả về các ID đã bỏ."""
        gone = [tid for tid, v in self.vehicles.items() if frame_idx - v["last_frame"] > self.forget_frames]
        for tid in gone:
            del self.vehicles[tid]
        return gone

    @staticmethod
    def _new_vehicle(waiting):
        return {
            "status": VehicleStatus.APPROACHING if waiting else VehicleStatus.IGNORED,
            "reason": "Tiếp cận vạch dừng" if waiting else "Ngoài làn chờ (không xét)",
            "out_lane_streak": 0,
            # Lúc qua vạch (None = chưa qua): khung, vị trí, màu đèn theo hướng đi — luật so hướng đi với đèn LÚC NÀY
            "cross_frame": None,
            "cross_pos": None,
            "cross_lights": None,
            "in_straight": False,            # đã vào vùng đi thẳng (giao lộ) sau khi qua vạch
            "zone": None,                    # vùng ra xe đang đứng ở khung hiện tại (để tô màu khung xe)
            "out_streak": 0,                 # số khung liên tiếp đã ra khỏi vùng đi thẳng
            "direction": None,
            "violation_type": None,          # mã loại vi phạm khi bị kết luận vi phạm (_mark_violation)
            "lost": False,
            "front_lights": None,            # màu đèn lúc đầu xe lố qua vạch dừng (bánh sau còn trong làn chờ)
            "front_still": None,             # (khung, vị trí đầu xe) từ lúc đầu xe đứng yên quá vạch
        }

    def _check_crossing(self, v, pos, outside, frame_idx, states):
        """Ra khỏi làn chờ (qua mép trên = vạch dừng) CROSS_CONFIRM_FRAMES khung liên tiếp -> đã qua vạch."""
        if not outside:
            v.update(out_lane_streak=0, cross_frame=None, cross_pos=None, cross_lights=None)
            return
        if v["cross_frame"] is None:               # khung đầu tiên ra khỏi làn chờ = thời điểm qua vạch
            v.update(cross_frame=frame_idx, cross_pos=pos, cross_lights=dict(states))
        v["out_lane_streak"] += 1
        if v["out_lane_streak"] >= CROSS_CONFIRM_FRAMES:
            v["status"] = VehicleStatus.OBSERVING
            v["reason"] = "Đi qua vạch dừng -> chờ vào vùng ra"

    def _side_of_stop_line(self, point) -> float:
        """Khoảng cách có dấu (px) từ điểm tới đường thẳng chứa vạch dừng."""
        (ax, ay), (bx, by) = self.stop_line
        dx, dy = bx - ax, by - ay
        return (dx * (point[1] - ay) - dy * (point[0] - ax)) / max(math.hypot(dx, dy), 1e-6)

    def _past_stop_line(self, point) -> float:
        """Điểm đã vượt qua vạch dừng bao nhiêu px (âm = chưa tới vạch). Chỉ xét trong bề ngang vạch dừng: điểm ở ngoài
        hai đầu vạch (VD sát lề / dải phân cách) -> -inf."""
        (ax, ay), (bx, by) = self.stop_line
        dx, dy = bx - ax, by - ay
        t = ((point[0] - ax) * dx + (point[1] - ay) * dy) / max(dx * dx + dy * dy, 1e-6)
        return self._beyond * self._side_of_stop_line(point) if 0 <= t <= 1 else -math.inf

    def _check_front_over(self, v, bbox, frame_idx, states):
        """Xe dừng ĐÈ LÊN vạch: bánh sau còn trong làn chờ nhưng đầu xe đã lố qua vạch dừng quá LINE_BAND_PX rồi đứng
        yên quá observe_seconds, khi đèn lúc đầu xe lố vạch cấm đi thẳng (stop_forbidden) -> dừng sai vạch, như xe qua
        hẳn vạch rồi đứng yên. Xe đang chạy qua vạch thì bánh sau qua theo ngay -> chuyển OBSERVING, không xét ở đây."""
        x1, y1, x2, y2 = bbox
        front = ((x1 + x2) / 2.0, y2 - FRONT_LENGTH_FRAC * (y2 - y1))
        if self._past_stop_line(front) <= LINE_BAND_PX:
            v["front_lights"] = v["front_still"] = None
            return
        if v["front_lights"] is None:
            v["front_lights"] = dict(states)
        still = v["front_still"]
        if still is None or math.dist(front, still[1]) >= STILL_PX:    # còn nhích lên: tính đứng yên lại từ chỗ mới
            v["front_still"] = still = (frame_idx, front)
        if frame_idx - still[0] >= self.max_observe_frames and stop_forbidden(v["front_lights"]):
            self._mark_violation(v, "STOP_LINE", "Dừng đè vạch khi đèn đỏ")

    def _check_exit(self, v, pos, frame_idx):
        """Hướng đi theo vùng, vùng rẽ được ưu tiên hơn vùng đi thẳng (xem đầu file).
        Qua vạch khi đèn đỏ rồi đứng yên quá observe_seconds -> dừng sai vạch."""
        lights = v["cross_lights"]
        v["zone"] = next((n for n in ("left", "right", "straight") if n in self.exits and inside(self.exits[n], pos)), None)
        if v["zone"] in ("left", "right"):
            self._resolve(v, ZONE_DIRECTIONS[v["zone"]], lights)
            return
        if v["zone"] == "straight":
            v["in_straight"], v["out_streak"] = True, 0
        elif v["in_straight"]:
            v["out_streak"] += 1
            # Ra khỏi vùng đi thẳng (không vào vùng rẽ) khi đã đi qua vạch đủ xa -> đi thẳng.
            # Ra ngang ở cạnh bên ngay sát vạch là xe đang rẽ -> chờ tiếp tới khi vào vùng rẽ.
            if v["out_streak"] >= self.leave_frames and self._went_straight_far(v):
                self._resolve(v, "STRAIGHT", lights)
                return
        if (frame_idx - v["cross_frame"] >= self.max_observe_frames and stop_forbidden(lights)
                and math.dist(pos, v["cross_pos"]) < STILL_PX):
            self._mark_violation(v, "STOP_LINE", "Dừng quá vạch khi đèn đỏ")

    def _mark_lost(self, frame_idx):
        """
        Xe đã qua vạch rồi mất dấu trước khi có hướng rõ ràng (bị che, đi xa khỏi khung, tracker mất xe):
        - đang ở vùng đi thẳng và đã đi qua vạch >= STRAIGHT_MIN_LENGTHS thân xe -> đi thẳng. Xe chuẩn bị rẽ hay
          bị mất dấu sát vạch giữa đám đông chưa đi xa tới vậy nên không bị tính nhầm;
        - đã ra ngang khỏi vùng đi thẳng và mất dấu sát đúng một vùng rẽ -> rẽ hướng đó (_adjacent_turn);
        - còn lại: không biết hướng -> chỉ kết luận khi đèn lúc qua vạch CẤM MỌI HƯỚNG có vùng ra (VD đèn đỏ không
          có mũi tên xanh). Xe còn trong vùng đi thẳng thì không đoán theo vùng gần nhất: dễ phạt oan xe rẽ mất dấu
          gần vùng khác.
        """
        for v in self.vehicles.values():
            if v["status"] != VehicleStatus.OBSERVING or v["lost"] or frame_idx - v["last_frame"] < self.lost_frames:
                continue
            v["lost"] = True
            lights = v["cross_lights"]
            if v["in_straight"] and self._went_straight_far(v):
                self._resolve(v, "STRAIGHT", lights)
            elif (turn := self._adjacent_turn(v)) is not None:
                self._resolve(v, ZONE_DIRECTIONS[turn], lights)
            elif not any(direction_allowed(lights, ZONE_DIRECTIONS[name]) for name in self.exits):
                self._mark_violation(v, "RED_LIGHT", "Vượt đèn đỏ (mất dấu)")
            else:
                v["reason"] = "Mất dấu trước khi vào vùng ra"

    def _adjacent_turn(self, v):
        """Xe đã vào vùng đi thẳng, rồi ra NGANG khỏi đó (>= CROSS_CONFIRM_FRAMES khung liên tiếp, chưa vào vùng rẽ nào)
        và lần cuối thấy cách đúng MỘT vùng rẽ <= TURN_ADJACENT_LENGTHS thân xe -> 'left' / 'right'. None nếu không rõ
        (còn trong vùng đi thẳng, mới ra 1–2 khung do rung khung, hoặc gần cả hai vùng rẽ)."""
        if not v["in_straight"] or v["zone"] is not None or v["out_streak"] < CROSS_CONFIRM_FRAMES:
            return None
        x1, y1, x2, y2 = v["bbox"]
        pos = ((x1 + x2) / 2.0, float(y2))
        reach = TURN_ADJACENT_LENGTHS * (y2 - y1)
        near = [n for n in ("left", "right")
                if n in self.exits and -cv2.pointPolygonTest(self.exits[n], pos, True) <= reach]
        return near[0] if len(near) == 1 else None

    @staticmethod
    def _went_straight_far(v) -> bool:
        """Đã đi qua vạch >= STRAIGHT_MIN_LENGTHS thân xe (chiều cao khung xe)."""
        return v["depth"] >= STRAIGHT_MIN_LENGTHS * (v["bbox"][3] - v["bbox"][1])

    def _resolve(self, v, direction, lights):
        """So hướng đi với đèn lúc qua vạch -> VIOLATION / LEGITIMATE / LEGAL_PASS."""
        v["direction"] = direction
        if direction == "STRAIGHT":
            if direction_allowed(lights, "STRAIGHT"):
                v.update(status=VehicleStatus.LEGAL_PASS, reason="Đi thẳng hợp lệ")
            else:
                self._mark_violation(v, "RED_LIGHT", "Đi thẳng khi đèn đỏ")
            return
        side = "phải" if direction == "RIGHT" else "trái"
        if direction_allowed(lights, direction):
            v.update(status=VehicleStatus.LEGITIMATE, reason=f"Rẽ {side} hợp lệ")
            if direction == "RIGHT":
                self.legitimate_right_count += 1
            else:
                self.legitimate_left_count += 1
        else:
            self._mark_violation(v, "RED_LIGHT", f"Rẽ {side} khi đèn đỏ")

    def _mark_violation(self, v, violation_type, reason):
        """violation_type: mã trong utils/labels.VIOLATION_TYPES ('RED_LIGHT' | 'STOP_LINE');
        reason: câu mô tả ngắn hiện trên thanh bên video và lưu vào violations.ai_reason."""
        v.update(status=VehicleStatus.VIOLATION, violation_type=violation_type, reason=reason)
        self.violation_count += 1

    def _update_lights(self, raw, frame_idx) -> dict:
        """
        Màu ổn định của từng ROI đèn, rồi màu theo từng hướng đi (self.states):
        - Một màu chỉ được tính khi đọc ra >= LIGHT_CONFIRM_HITS lần trong LIGHT_CONFIRM_SEC (bỏ đọc nhầm 1–2 khung).
        - Đèn tạm tối (LED nhấp nháy theo nguồn điện, bị che) vẫn giữ màu cuối trong LIGHT_HOLD_SEC.
        - Màu thấy ổn định gần nhất thắng (đèn vừa đổi màu).
        - Mỗi hướng: mũi tên được gán đang có màu thì theo mũi tên, không thì theo đèn tròn (LIGHT_KINDS).
        """
        for i, hits in enumerate(self._light_hits):
            color = raw[i] if raw else None
            for q in hits.values():
                while q and frame_idx - q[0] >= self.light_confirm_window:
                    q.popleft()
            if color:
                hits[color].append(frame_idx)
                if len(hits[color]) >= LIGHT_CONFIRM_HITS:
                    self._light_seen[i][color] = frame_idx
            recent = {c: f for c, f in self._light_seen[i].items() if frame_idx - f <= self.light_hold_frames}
            self.light_states[i] = max(recent, key=recent.__getitem__) if recent else None

        for name in self.exits:
            colors_by_kind = (
                [s for s, k, ctl in zip(self.light_states, self.light_kinds, self.light_controls)
                 if s and k == kind and name in ctl]
                for kind in LIGHT_KINDS
            )
            self.states[ZONE_DIRECTIONS[name]] = next((combine_colors(c) for c in colors_by_kind if c), None)
        return self.states

    # ───────────────────────────── Vẽ ─────────────────────────────
    STATE_COLORS = {"green": (80, 200, 60), "yellow": (0, 200, 255), "red": (60, 60, 235), None: (150, 150, 150)}  # BGR
    ZONE_FILL_ALPHA = 0.22

    def _box_style(self, v):
        """(màu BGR, độ dày) khung xe, None = không vẽ.
        Xe vào vùng ra: xanh nếu hướng đó được phép theo đèn LÚC QUA VẠCH, đỏ nếu bị cấm (khớp kết luận vi phạm)."""
        st = v["status"]
        if st == VehicleStatus.VIOLATION:
            return self.STATE_COLORS["red"], 2
        if st in (VehicleStatus.LEGITIMATE, VehicleStatus.LEGAL_PASS):
            return self.STATE_COLORS["green"], 2
        if st == VehicleStatus.OBSERVING:
            if v["zone"] and not v["lost"]:     # đang trong vùng ra, chưa chốt (VD vùng đi thẳng, có thể còn rẽ)
                ok = direction_allowed(v["cross_lights"], ZONE_DIRECTIONS[v["zone"]])
                return self.STATE_COLORS["green" if ok else "red"], 2
            return (0, 215, 255), 1             # vàng: đã qua vạch, chưa vào vùng ra
        if st == VehicleStatus.APPROACHING:
            return (190, 190, 190), 1           # xám: đang ở làn chờ
        return None

    def draw_visuals(self, frame, frame_idx):
        """Vẽ các vùng (không ghi chữ; vùng ra tô màu theo đèn HIỆN TẠI của hướng đó), viền ROI đèn theo màu đèn đang
        sáng (xám = chưa đọc được màu), khung xe và bảng thống kê."""
        exits = {n: (p.astype(np.int32), self.states.get(ZONE_DIRECTIONS[n])) for n, p in self.exits.items()}
        overlay = frame.copy()
        for pts, state in exits.values():
            cv2.fillPoly(overlay, [pts], self.STATE_COLORS[state])
        cv2.addWeighted(overlay, self.ZONE_FILL_ALPHA, frame, 1 - self.ZONE_FILL_ALPHA, 0, dst=frame)

        cv2.polylines(frame, [self.bottom.astype(np.int32)], True, ZONE_COLORS["bottom"], 1, cv2.LINE_AA)
        for pts, state in exits.values():
            cv2.polylines(frame, [pts], True, self.STATE_COLORS[state], 2, cv2.LINE_AA)
        for poly, state in zip(self.light_polys, self.light_states):
            cv2.polylines(frame, [poly], True, self.STATE_COLORS[state], 2, cv2.LINE_AA)

        for v in self.vehicles.values():
            style = self._box_style(v) if frame_idx - v["last_frame"] <= 2 else None
            if style:
                x1, y1, x2, y2 = v["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), *style)
        self._draw_hud(frame, frame_idx)
        return frame

    def _draw_hud(self, frame, frame_idx):
        """Bảng thống kê góc trên bên phải: đang theo dõi / số vi phạm (mọi loại) / rẽ hợp lệ."""
        from utils.draw_style import C_BG, C_LINE_HUD, C_OK, C_SIGNAL, C_T1, C_T2, C_T3, dot, rounded_rect
        from utils.text_render import TextLayer

        observing = sum(1 for v in self.vehicles.values()
                        if v["status"] == VehicleStatus.OBSERVING and frame_idx - v["last_frame"] <= 5)
        rows = [
            ("Đã qua vạch, chờ vào vùng ra", str(observing), C_T3),
            ("Vi phạm", str(self.violation_count), C_SIGNAL),
            (f"Rẽ hợp lệ (phải {self.legitimate_right_count}, trái {self.legitimate_left_count})",
             str(self.legitimate_turn_count), C_OK),
        ]

        pad, row_h, head_h, panel_w = 14, 24, 36, 280
        px2, py1 = frame.shape[1] - 16, 16
        px1, py2 = px2 - panel_w, py1 + head_h + row_h * len(rows) + 8

        roi = frame[py1:py2, px1:px2]                    # nền tối bán trong suốt
        cv2.addWeighted(np.full_like(roi, C_BG), 0.86, roi, 0.14, 0, roi)
        rounded_rect(frame, (px1, py1), (px2, py2), C_LINE_HUD, r=10)

        T = TextLayer()
        T.add(px1 + pad, py1 + 23, "Giám sát vượt đèn", C_T1, 13, "sans-medium")
        T.add(px2 - pad, py1 + 23, f"ngưỡng dừng {self.observe_seconds:g} s", C_T3, 12, align="right")
        cv2.line(frame, (px1 + pad, py1 + head_h - 2), (px2 - pad, py1 + head_h - 2), C_LINE_HUD, 1)
        for i, (label, value, color) in enumerate(rows):
            base = py1 + head_h + 17 + i * row_h
            dot(frame, px1 + pad + 3, base - 4, color)
            T.add(px1 + pad + 14, base, label, C_T2, 12)
            T.add(px2 - pad, base, value, C_T1, 13, "mono", align="right")
        T.flush(frame, px1, px2 + 1)
