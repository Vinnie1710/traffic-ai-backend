# utils/traffic_violation.py
# Phát hiện xe vượt đèn đỏ bằng các VÙNG vẽ sẵn cho từng địa điểm (trang Địa điểm -> Vẽ vùng):
#   - bottom: làn chờ, MÉP TRÊN = VẠCH DỪNG — chỉ xe xuất hiện ở đây mới được theo dõi
#   - straight: phần giao lộ phía trước làn chờ mà xe đi qua
#   - left / right: lối ra rẽ trái / rẽ phải ở hai bên
# Không dùng AI phát hiện vạch dừng: "qua vạch" = RỜI KHỎI vùng làn chờ.
#
#   APPROACHING  xe trong làn chờ (vùng bottom)
#        │       ra ngoài làn chờ CROSS_CONFIRM_FRAMES khung liên tiếp -> đã qua vạch, GHI LẠI ĐÈN lúc qua vạch
#        ▼
#   OBSERVING    xác định hướng đi, VÙNG RẼ ĐƯỢC ƯU TIÊN:
#        │       - vào vùng rẽ trái / rẽ phải (kể cả sau khi đã đi qua vùng đi thẳng) -> rẽ
#        │       - đi hết qua vùng đi thẳng (ra khỏi vùng, không vào vùng rẽ) -> đi thẳng
#        │       - mất dấu trong vùng đi thẳng khi đã ra khỏi làn chờ >= 1,5 THÂN XE -> đi thẳng
#        │       - đã ra NGANG khỏi vùng đi thẳng rồi mất dấu sát đúng MỘT vùng rẽ (cột cầu che, xe rẽ khuất) -> rẽ
#        │       - mất dấu sát làn chờ (đám đông chen nhau) -> chưa biết hướng: chỉ phạt khi đèn cấm MỌI hướng
#        ▼
#   VIOLATION / LEGITIMATE (rẽ hợp lệ) / LEGAL_PASS (đi thẳng hợp lệ) — so hướng đi với đèn lúc qua vạch
#
#   IGNORED      xe chưa từng vào làn chờ (hướng khác, vỉa hè, làn ngược chiều) -> không xét
#
# Không nối lại ID khi ByteTrack đổi ID xe bị che: thử trên 1phut.mov / 30giay.mov không đổi kết luận nào mà còn
# nối nhầm sang xe khác (hồ sơ vi phạm mang biển số / ảnh của người khác). Xe mất dấu xử lý ở _mark_lost.
#
# Dùng đèn LÚC QUA VẠCH chứ không phải đèn hiện tại: xe vào giao lộ khi đèn xanh / vàng rồi đèn mới chuyển đỏ
# là hợp lệ. Xe qua vạch khi đèn đỏ rồi đứng yên trong giao lộ quá observe_seconds: vi phạm dừng sai vạch.
import math
from collections import deque

import cv2
import numpy as np

# ───────────────────────────── Tham số ─────────────────────────────
# Đèn LED lúc chuyển màu tắt ~0.4 s, mô hình hay nhận nhầm bóng tối đó thành đèn đỏ với độ tin cậy 0.25–0.37;
# đèn sáng thật luôn >= 0.6 -> ngưỡng 0.5 loại được nhận nhầm mà không mất đèn thật.
LIGHT_CONF_THRESH = 0.5
LIGHT_CONFIRM_SEC = 0.5      # 1 màu phải thấy >= LIGHT_CONFIRM_HITS lần trong 0.5 s mới tính (chống nhầm thoáng qua)
LIGHT_CONFIRM_HITS = 3
LIGHT_HOLD_SEC = 5.0         # bóng đèn tạm không thấy (LED nháy, bị che) vẫn coi là sáng thêm 5 s

LINE_BAND_PX = 6             # tâm đáy xe phải ra ngoài làn chờ quá 6 px mới tính là "đã ra khỏi" (chống rung khung)
CROSS_CONFIRM_FRAMES = 3     # số khung liên tiếp ở ngoài làn chờ để xác nhận đã qua vạch
STILL_PX = 15                # sau observe_seconds mà đi chưa tới 15 px = đứng yên trong giao lộ
LEAVE_CONFIRM_SEC = 0.5      # ra khỏi vùng đi thẳng liên tục 0.5 s (không vào vùng rẽ) mới chốt "đi thẳng"
# Chốt "đi thẳng" khi xe ra khỏi / mất dấu trong vùng đi thẳng phải cách làn chờ ít nhất 1,5 thân xe (chiều cao khung
# xe -> tự co giãn theo khoảng cách tới camera). Trên 4 video mẫu: xe đi thẳng thật mất dấu sau >= 1,63 thân xe,
# xe đang rẽ bị mất dấu giữa giao lộ chỉ 1,16–1,29 thân xe.
STRAIGHT_MIN_LENGTHS = 1.5
# Xe đã ra ngang khỏi vùng đi thẳng (>= CROSS_CONFIRM_FRAMES khung liên tiếp) rồi mất dấu khi cách đúng MỘT vùng rẽ
# <= 1 thân xe -> rẽ hướng đó. 1phut.mov: xe máy rẽ trái khi mũi tên trái đỏ, ra khỏi vùng Đi thẳng ở cuối dải phân
# cách, khuất sau cột cầu khi còn cách vùng Rẽ trái 3 px -> trước đây "mất dấu, chưa rõ hướng", không bị phạt.
TURN_ADJACENT_LENGTHS = 1.0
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
# Mỗi nhóm = một bóng đèn vật lý; trong một nhóm chỉ một màu sáng tại một thời điểm.
LIGHT_GROUPS = (
    ("red_light", "yellow_light", "green_light"),
    ("red_left_arrow", "yellow_left_arrow", "green_left_arrow"),
    ("red_right_arrow", "yellow_right_arrow", "green_right_arrow"),
)
LIGHT_LABELS = {label for group in LIGHT_GROUPS for label in group}


def parse_traffic_lights(boxes, class_names, conf_thresh=LIGHT_CONF_THRESH) -> set:
    """Các nhãn đèn đang sáng ở khung hình này, VD {'red_light', 'green_right_arrow'}."""
    if boxes is None:
        return set()
    labels = (class_names.get(int(b.cls[0]), "") for b in boxes if float(b.conf[0]) >= conf_thresh)
    return {label for label in labels if label in LIGHT_LABELS}


def straight_allowed(lights) -> bool:
    """Đi thẳng chỉ bị cấm khi đèn tròn đỏ (mũi tên đỏ chỉ cấm hướng rẽ của nó).
    Đèn vàng: không phạt — hệ thống không đo được quãng phanh và không phân biệt được vàng nhấp nháy."""
    return "red_light" not in lights


def turn_allowed(lights, direction) -> bool:
    """Rẽ trái / phải: mũi tên xanh hướng đó -> được; mũi tên đỏ hướng đó -> cấm; không có mũi tên -> theo đèn tròn."""
    side = "left" if direction == "LEFT" else "right"
    if f"green_{side}_arrow" in lights:
        return True
    if f"red_{side}_arrow" in lights:
        return False
    return "red_light" not in lights


def direction_allowed(lights, direction) -> bool:
    return straight_allowed(lights) if direction == "STRAIGHT" else turn_allowed(lights, direction)


def light_state(lights, direction):
    """Màu đèn đang áp dụng cho một hướng: 'green' | 'yellow' | 'red', None nếu chưa thấy đèn.
    Suy ra từ đúng luật direction_allowed -> màu luôn khớp với kết luận vi phạm."""
    if not lights:
        return None
    if not direction_allowed(lights, direction):
        return "red"
    if direction != "STRAIGHT":
        side = "left" if direction == "LEFT" else "right"
        if f"green_{side}_arrow" in lights:
            return "green"
        if f"yellow_{side}_arrow" in lights:
            return "yellow"
    return "yellow" if "yellow_light" in lights else "green"


def inside(polygon, point) -> bool:
    return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0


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
        {'bottom': [[x, y], ...], 'left': ..., 'straight': ..., 'right': ...}."""
        self.fps = max(float(fps), 1.0)
        self.zones = zones_to_pixels(zones, *frame_size)                # để vẽ
        bottom = self.zones.get("bottom")
        self.exits = {k: p for k, p in self.zones.items() if k in ZONE_DIRECTIONS}
        if bottom is None or not self.exits:
            raise ValueError("Địa điểm chưa vẽ đủ vùng: cần làn chờ và ít nhất một vùng ra")
        self.bottom: np.ndarray = bottom                                # đa giác làn chờ (pixel), luôn có
        self.observe_seconds = float(observe_seconds)
        self.max_observe_frames = max(int(self.fps * self.observe_seconds), 20)
        self.lost_frames = max(int(self.fps * LOST_SEC), 10)
        self.leave_frames = max(int(self.fps * LEAVE_CONFIRM_SEC), 3)
        self.forget_frames = int(self.fps * FORGET_SEC)
        self.light_hold_frames = int(self.fps * LIGHT_HOLD_SEC)
        self.light_confirm_window = max(int(self.fps * LIGHT_CONFIRM_SEC), 3)

        self.vehicles = {}        # track_id -> thông tin xe (xem _new_vehicle)
        self.lights = set()       # đèn ổn định ở khung hiện tại (tô màu vùng ra trên video)
        self._light_hits = {}     # nhãn đèn -> deque các khung mô hình thấy nhãn đó gần đây
        self._light_seen = {}     # nhãn đèn -> khung cuối cùng thấy nhãn đó ỔN ĐỊNH

        self.violation_count = 0
        self.legitimate_turn_count = 0
        self.legitimate_right_count = 0
        self.legitimate_left_count = 0

    def plate_candidates(self, vehicle_boxes):
        """Khung các xe có thể cần biển số cho hồ sơ vi phạm:
        - đang ở làn chờ (APPROACHING): gần camera nhất nên biển rõ nhất; xe có thể vượt đèn khi qua vạch;
        - đã qua vạch khi đèn lúc qua vạch cấm ít nhất một hướng, chưa kết luận (OBSERVING);
        - đã kết luận vi phạm, còn thấy trên khung.
        Xe qua vạch khi mọi hướng đều được đi và xe đã kết luận hợp lệ không bao giờ vi phạm -> không đọc.
        Chỉ đọc biển sau khi xe qua vạch thì xe đã xa camera, biển nhỏ dễ đọc sai (1phut.mov: '29V1-48985' thành
        'SC14401'); PlateReader còn thôi đọc xe đã chốt biển (PlateVoteTracker.settled)."""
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
        """Đèn lúc qua vạch cấm đi thẳng (cũng là điều kiện lỗi dừng sai vạch) hoặc cấm một hướng có vùng ra."""
        lights = v["cross"][2]
        return not straight_allowed(lights) or not all(direction_allowed(lights, ZONE_DIRECTIONS[n]) for n in self.exits)

    # ── mỗi khung hình ──
    def update(self, frame_idx, vehicle_boxes, vehicle_names, traffic_light_boxes, light_names):
        lights = self.lights = self._smooth_lights(parse_traffic_lights(traffic_light_boxes, light_names), frame_idx)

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
                self._check_crossing(v, pos, depth > LINE_BAND_PX, frame_idx, lights)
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
            "cross": None,                   # (khung, vị trí, đèn) lúc qua vạch
            "in_straight": False,            # đã vào vùng đi thẳng (giao lộ) sau khi qua vạch
            "zone": None,                    # vùng ra xe đang đứng ở khung hiện tại (để tô màu khung xe)
            "out_streak": 0,                 # số khung liên tiếp đã ra khỏi vùng đi thẳng
            "direction": None,
            "lost": False,
        }

    def _check_crossing(self, v, pos, outside, frame_idx, lights):
        """Ra khỏi làn chờ (qua mép trên = vạch dừng) CROSS_CONFIRM_FRAMES khung liên tiếp -> đã qua vạch."""
        if not outside:
            v["out_lane_streak"], v["cross"] = 0, None
            return
        if v["cross"] is None:                     # khung đầu tiên ra khỏi làn chờ = thời điểm qua vạch
            v["cross"] = (frame_idx, pos, frozenset(lights))
        v["out_lane_streak"] += 1
        if v["out_lane_streak"] >= CROSS_CONFIRM_FRAMES:
            v["status"] = VehicleStatus.OBSERVING
            v["reason"] = "Đi qua vạch dừng -> chờ vào vùng ra"

    def _check_exit(self, v, pos, frame_idx):
        """Hướng đi theo vùng, vùng rẽ được ưu tiên hơn vùng đi thẳng (xem đầu file).
        Qua vạch khi đèn đỏ rồi đứng yên quá observe_seconds -> dừng sai vạch."""
        cross_frame, cross_pos, lights = v["cross"]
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
        if (frame_idx - cross_frame >= self.max_observe_frames and not straight_allowed(lights)
                and math.dist(pos, cross_pos) < STILL_PX):
            self._mark_violation(v, f"Vi pham: Qua stopline va dung yen qua {self.observe_seconds:.1f}s khi den do")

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
            lights = v["cross"][2]
            if v["in_straight"] and self._went_straight_far(v):
                self._resolve(v, "STRAIGHT", lights)
            elif (turn := self._adjacent_turn(v)) is not None:
                self._resolve(v, ZONE_DIRECTIONS[turn], lights)
            elif not any(direction_allowed(lights, ZONE_DIRECTIONS[name]) for name in self.exits):
                self._mark_violation(v, "Vi pham: Vuot den do (mat dau truoc khi vao vung ra)")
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
        """So hướng đi với đèn lúc qua vạch -> VIOLATION / LEGITIMATE / LEGAL_PASS.
        Câu lý do giữ dạng không dấu: utils/labels.classify_reason và thanh bên dựa vào các cụm từ này."""
        v["direction"] = direction
        if direction == "STRAIGHT":
            if straight_allowed(lights):
                v.update(status=VehicleStatus.LEGAL_PASS, reason="Di thang hop le")
            else:
                self._mark_violation(v, "Vi pham: Di thang khi den do")
            return
        side = "phai" if direction == "RIGHT" else "trai"
        if direction_allowed(lights, direction):
            v.update(status=VehicleStatus.LEGITIMATE, reason=f"Re {side} hop le")
            self.legitimate_turn_count += 1
            if direction == "RIGHT":
                self.legitimate_right_count += 1
            else:
                self.legitimate_left_count += 1
        else:
            self._mark_violation(v, f"Vi pham: Re {side} khi den do")

    def _mark_violation(self, v, reason):
        v.update(status=VehicleStatus.VIOLATION, reason=reason)
        self.violation_count += 1

    def _smooth_lights(self, raw, frame_idx) -> set:
        """
        Trạng thái đèn ổn định theo từng bóng đèn (đèn tròn / mũi tên trái / mũi tên phải):
        - Một màu chỉ được tính khi thấy >= LIGHT_CONFIRM_HITS lần trong LIGHT_CONFIRM_SEC (bỏ nhận nhầm 1–2 khung).
        - Bóng đèn tạm không thấy vẫn giữ màu cuối trong LIGHT_HOLD_SEC (LED nháy, bị che).
        - Trong cùng một bóng, màu thấy ổn định gần nhất thắng (đèn vừa đổi màu).
        """
        for label in raw:
            self._light_hits.setdefault(label, deque()).append(frame_idx)
        for hits in self._light_hits.values():
            while hits and frame_idx - hits[0] >= self.light_confirm_window:
                hits.popleft()
        for label in raw:
            if len(self._light_hits[label]) >= LIGHT_CONFIRM_HITS:
                self._light_seen[label] = frame_idx

        lights = set()
        for group in LIGHT_GROUPS:
            recent = {l: self._light_seen[l] for l in group
                      if frame_idx - self._light_seen.get(l, -10**9) <= self.light_hold_frames}
            if recent:
                newest = max(recent.values())
                lights |= {l for l, f in recent.items() if f == newest}
        return lights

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
                ok = direction_allowed(v["cross"][2], ZONE_DIRECTIONS[v["zone"]])
                return self.STATE_COLORS["green" if ok else "red"], 2
            return (0, 215, 255), 1             # vàng: đã qua vạch, chưa vào vùng ra
        if st == VehicleStatus.APPROACHING:
            return (190, 190, 190), 1           # xám: đang ở làn chờ
        return None

    def draw_visuals(self, frame, frame_idx):
        """Vẽ các vùng (không ghi chữ; vùng ra tô màu theo đèn HIỆN TẠI của hướng đó), khung xe và bảng thống kê."""
        exits = {n: (p.astype(np.int32), light_state(self.lights, ZONE_DIRECTIONS[n])) for n, p in self.exits.items()}
        overlay = frame.copy()
        for pts, state in exits.values():
            cv2.fillPoly(overlay, [pts], self.STATE_COLORS[state])
        cv2.addWeighted(overlay, self.ZONE_FILL_ALPHA, frame, 1 - self.ZONE_FILL_ALPHA, 0, dst=frame)

        cv2.polylines(frame, [self.bottom.astype(np.int32)], True, ZONE_COLORS["bottom"], 1, cv2.LINE_AA)
        for pts, state in exits.values():
            cv2.polylines(frame, [pts], True, self.STATE_COLORS[state], 2, cv2.LINE_AA)

        for v in self.vehicles.values():
            style = self._box_style(v) if frame_idx - v["last_frame"] <= 2 else None
            if style:
                x1, y1, x2, y2 = v["bbox"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), *style)
        self._draw_hud(frame, frame_idx)
        return frame

    def _draw_hud(self, frame, frame_idx):
        """Bảng thống kê góc trên bên phải: đang theo dõi / vượt đèn đỏ / rẽ hợp lệ."""
        from utils.draw_style import C_BG, C_LINE_HUD, C_OK, C_SIGNAL, C_T1, C_T2, C_T3, dot, rounded_rect
        from utils.text_render import TextLayer

        observing = sum(1 for v in self.vehicles.values()
                        if v["status"] == VehicleStatus.OBSERVING and frame_idx - v["last_frame"] <= 5)
        rows = [
            ("Đã qua vạch, chờ vào vùng ra", str(observing), C_T3),
            ("Vượt đèn đỏ", str(self.violation_count), C_SIGNAL),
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
