import math

import cv2
import numpy as np
from collections import defaultdict, deque
from utils.ROI import horizontal_segment_from_bbox


def signed_distance(point, segment):
    """
    Khoảng cách có dấu (pixel) từ điểm (tâm đáy xe) tới đường thẳng đi qua đoạn vạch dừng AB.
      < 0 : phía trên vạch (hướng vào giao lộ — ROI TOP)
      > 0 : phía dưới vạch (làn tiếp cận — ROI BOTTOM)
    Tính bằng tích có hướng -> O(1), không cần kiểm tra điểm trong đa giác.
    """
    (ax, ay), (bx, by) = segment
    if bx < ax:
        ax, ay, bx, by = bx, by, ax, ay
    dx, dy = bx - ax, by - ay
    n = math.hypot(dx, dy) or 1.0
    return (dx * (point[1] - ay) - dy * (point[0] - ax)) / n


class VehicleStatus:
    APPROACHING = "APPROACHING"
    OBSERVING = "OBSERVING"
    VIOLATION = "VIOLATION"
    LEGITIMATE = "LEGITIMATE"
    LEGAL_PASS = "LEGAL_PASS"
    IGNORED = "IGNORED"


# Ngưỡng tin cậy để một màu đèn được dùng khi XÉT VI PHẠM (khung vẽ trên video vẫn dùng ngưỡng 0.25 của mô hình).
# Lúc đèn chuyển màu có ~0.4 s bóng đèn tắt hẳn; mô hình hay nhận nhầm bóng tối đó thành "red_light" với độ tin cậy
# 0.25–0.37 (1phut.mov khung 141–150: xanh tắt -> nhầm đỏ -> vàng sáng, xe 180 qua vạch đúng lúc đó bị phạt oan).
# Đèn thật sáng luôn >= 0.6 (đỏ trung vị 0.86, xanh / vàng ~0.8) -> 0.5 loại được nhận nhầm mà không mất đèn thật.
LIGHT_CONF_THRESH = 0.5


def parse_traffic_lights(traffic_light_boxes, class_names, conf_thresh=LIGHT_CONF_THRESH):
    """
    Phân tích kết quả phát hiện đèn giao thông thành trạng thái boolean có cấu trúc.

    Args:
        traffic_light_boxes: ultralytics Boxes object hoặc list các box
        class_names: dict ánh xạ class_id -> class_name
        conf_thresh: ngưỡng tin cậy tối thiểu (mặc định LIGHT_CONF_THRESH)

    Returns:
        dict: {
            'red_light': bool,
            'green_light': bool,
            'green_right_arrow': bool,
            'green_left_arrow': bool,
            'red_left_arrow': bool,
            'red_right_arrow': bool,
            'yellow_light': bool,
            'yellow_left_arrow': bool,
            'yellow_right_arrow': bool,
            'active_labels': list[str]
        }
        Khóa trùng tên lớp đèn của mô hình gộp (weights_demo/3loaivpgt.pt, models/combined.py).
    """
    state = {
        "red_light": False,
        "green_light": False,
        "green_right_arrow": False,
        "green_left_arrow": False,
        "red_left_arrow": False,
        "red_right_arrow": False,
        "yellow_light": False,
        "yellow_left_arrow": False,
        "yellow_right_arrow": False,
        "active_labels": [],
    }

    if traffic_light_boxes is None or len(traffic_light_boxes) == 0:
        return state

    for box in traffic_light_boxes:
        conf = float(box.conf[0])
        if conf < conf_thresh:
            continue
        cls_id = int(box.cls[0])
        label = class_names.get(cls_id, "")
        if label in state:
            state[label] = True
            if label not in state["active_labels"]:
                state["active_labels"].append(label)

    return state


def straight_allowed(lights):
    """
    Đi thẳng chỉ bị cấm khi đèn tròn đỏ. Mũi tên đỏ (trái / phải) chỉ cấm hướng rẽ tương ứng.
    Đèn vàng: được đi (không phạt). Luật yêu cầu dừng khi đèn vàng sáng liên tục trừ khi không dừng kịp,
    nhưng hệ thống không đo được quãng phanh và không phân biệt được vàng nhấp nháy (được đi) -> không xét.
    """
    return not lights.get("red_light", False)


def turn_allowed(lights, direction):
    """
    Rẽ trái / phải có được phép không:
    - Mũi tên xanh của hướng đó -> được phép.
    - Mũi tên đỏ của hướng đó -> cấm (kể cả khi đèn tròn xanh).
    - Không có mũi tên -> theo đèn tròn (cấm khi đỏ). Mũi tên vàng / đèn tròn vàng -> được phép.
    Không thấy đèn nào -> không có căn cứ kết luận vi phạm (giống đi thẳng).
    """
    side = "left" if direction == "LEFT" else "right"
    if lights.get(f"green_{side}_arrow", False):
        return True
    if lights.get(f"red_{side}_arrow", False):
        return False
    return not lights.get("red_light", False)


class TrafficViolationTracker:
    def __init__(
        self,
        fps=30.0,
        observe_seconds=5.0,
        deep_threshold_px=150,
        history_len=90,
        line_band_px=6,
        cross_confirm_frames=3,
        straight_depth_px=60,
        right_guard_px=20,
    ):
        """
        Khởi tạo hệ thống theo dõi vi phạm và phân tích quỹ đạo xe.

        Args:
            fps (float): Tốc độ khung hình của video.
            observe_seconds (float): Ngưỡng thời gian quan sát tối đa (mặc định 5.0s).
            deep_threshold_px (int): Độ sâu Y tiến vào tim giao lộ (pixel) để xác định xe đi thẳng vượt đèn đỏ (150px).
            history_len (int): Số frame tối đa lưu trữ lịch sử di chuyển của mỗi xe.
            line_band_px (int): Tâm đáy xe phải ở phía trên đường vạch dừng quá số pixel này mới tính là ROI TOP.
            cross_confirm_frames (int): Số frame liên tiếp ở ROI TOP để xác nhận xe đã qua vạch (chống rung bbox).
            straight_depth_px (int): Độ sâu tối thiểu (pixel) tiến vào giao lộ để kết luận ĐI THẲNG theo quỹ đạo.
                Đủ sâu để không nhầm với xe rẽ trái (xe rẽ trái cũng tiến thẳng một đoạn trước khi ngoặt).
            right_guard_px (int): Xe phải lệch sang phải so với hướng LÀN của chính nó (về điểm tụ) ít nhất
                số pixel này mới được tính là RẼ PHẢI. Chặn nhận nhầm xe làn trái đi thẳng / rẽ trái
                (trên ảnh các xe này trôi sang phải theo phối cảnh).
        """
        self.fps = max(float(fps), 1.0)
        self.observe_seconds = float(observe_seconds)
        self.max_observe_frames = max(int(self.fps * self.observe_seconds), 20)
        self.deep_threshold_px = int(deep_threshold_px)
        self.history_len = int(history_len)
        self.line_band_px = float(line_band_px)
        self.cross_confirm_frames = max(int(cross_confirm_frames), 1)
        self.straight_depth_px = float(straight_depth_px)
        self.right_guard_px = float(right_guard_px)
        self.lost_frames = max(31, int(self.fps * 0.6))
        # Xe đang theo dõi quỹ đạo bị che -> ByteTrack mất dấu rồi gán ID MỚI khi xe hiện lại. ID mới xuất hiện
        # thẳng trong ROI TOP nên trước đây bị coi là "xe từ làn khác" và bỏ qua -> sót vi phạm (1phut.mov: xe máy
        # 785 qua vạch khung 521 khi mũi tên trái đỏ, mất dấu khung 536, hiện lại khung 568 với ID 976 rồi rẽ trái).
        # ID mới hiện trong relink_frames, gần chỗ mất, cỡ khung tương đương -> nhận lại trạng thái của ID cũ.
        # Quãng cho phép tăng theo thời gian mất dấu (xe chỉ đi được chừng đó): 20 px + 1.5 px/frame, tối đa 100 px.
        # Không có 2 ràng buộc này sẽ nối nhầm: xe nhảy 60 px trong 3 frame, hay xe nhỏ hơn hẳn của đường cắt ngang.
        self.relink_frames = max(int(self.fps * 2.0), 1)
        self.relink_base_px, self.relink_px_per_frame, self.relink_max_px = 20.0, 1.5, 100.0
        self.relink_size_ratio = (0.7, 1.4)
        self._relinks = []               # [(ID cũ, ID mới)] -> pop_relinks()

        # Giữ mỗi bóng đèn 5 s sau lần cuối thấy ổn định: đèn LED có lúc nháy tắt ~1.4 s (1phut.mov, khung 1266–1299
        # mũi tên trái xanh mất đúng lúc xe 294 qua vạch). Màu mới của cùng bóng vẫn được nhận ngay (_smooth_lights).
        self.light_hold_frames = max(int(self.fps * 5.0), 1)
        self._label_seen = {}            # {nhãn đèn: frame cuối cùng thấy ỔN ĐỊNH} -> _smooth_lights
        self._label_hits = {}            # {nhãn đèn: deque các frame mô hình thấy nhãn đó gần đây}
        self.light_confirm_window = max(int(self.fps * 0.5), 3)   # cửa sổ 0.5 s
        self.light_confirm_hits = 3                               # >= 3 lần thấy trong cửa sổ mới tính

        self.approach_paths = defaultdict(lambda: deque(maxlen=150))
        self.lane_lines = deque(maxlen=60)
        self.vanishing_point = None

        self.trajectories = defaultdict(lambda: deque(maxlen=self.history_len))

        self.vehicles = {}

        self.violation_count = 0
        self.legitimate_turn_count = 0
        self.legitimate_right_count = 0
        self.legitimate_left_count = 0
        self.violation_ids = set()
        self.legitimate_ids = set()

    def is_vehicle_recognized(self, track_id):
        """
        Kiểm tra xem xe có đang được nhận diện / hiển thị hay không:
        - Các phương tiện đi từ làn khác vào thẳng ROI TOP: KHÔNG nhận diện.
        - CHỈ những xe từ ROI BOTTOM rồi đi qua vạch dừng: được nhận diện và theo dõi quỹ đạo.
        """
        if track_id not in self.vehicles:
            return False
        return bool(self.vehicles[track_id].get("is_recognized", False))

    def get_recognized_boxes(self, vehicle_boxes):
        """
        Lọc danh sách bounding boxes của xe chỉ giữ lại các xe đang được công nhận nhận diện.
        """
        if vehicle_boxes is None or len(vehicle_boxes) == 0:
            return []
        recognized = []
        for box in vehicle_boxes:
            if box.id is not None and self.is_vehicle_recognized(int(box.id[0])):
                recognized.append(box)
        return recognized

    def update(
        self,
        frame_idx,
        vehicle_boxes,
        vehicle_names,
        traffic_light_boxes,
        light_names,
        stopline_bbox,
        stopline_segment=None,
    ):
        """
        Cập nhật vị trí các xe, trạng thái đèn và phân tích quỹ đạo trong frame hiện tại.
        Quy tắc:
        1. Các phương tiện đi từ làn khác vào thẳng ROI TOP sẽ KHÔNG nhận diện phương tiện đó.
        2. CHỈ những xe ở ROI BOTTOM rồi đi qua vạch dừng thì bắt đầu theo dõi quỹ đạo xe
           trong ngưỡng thời gian observe_seconds (mặc định 5 giây).

        Vạch dừng là đoạn thẳng `stopline_segment` ((xa, ya), (xb, yb)); nếu không có thì lấy đường nằm ngang
        qua tâm `stopline_bbox`. ROI TOP / BOTTOM = hai phía của đường thẳng này (kéo dài hết khung hình).
        """
        light_state = self._smooth_lights(parse_traffic_lights(traffic_light_boxes, light_names), frame_idx)

        segment = stopline_segment
        if segment is None and stopline_bbox is not None:
            segment = horizontal_segment_from_bbox(stopline_bbox)

        current_active_ids = set()
        # Khung mọi xe ở frame này -> kiểm tra chỗ xe cũ mất dấu còn bị chiếm không (_find_lost_observer)
        frame_boxes = []
        if vehicle_boxes is not None:
            for box in vehicle_boxes:
                if box.id is not None:
                    frame_boxes.append((int(box.id[0]), tuple(map(int, box.xyxy[0].tolist()))))

        if vehicle_boxes is not None and len(vehicle_boxes) > 0:
            for box in vehicle_boxes:
                if box.id is None:
                    continue
                track_id = int(box.id[0])
                current_active_ids.add(track_id)

                cls_id = int(box.cls[0])
                vehicle_cls_name = vehicle_names.get(cls_id, "xe")
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                cx = (x1 + x2) // 2
                cy = y2

                if segment is not None:
                    in_top_roi = signed_distance((cx, cy), segment) < -self.line_band_px
                    in_bottom_roi = not in_top_roi
                else:
                    in_top_roi = in_bottom_roi = False

                if track_id not in self.vehicles and in_top_roi:
                    prev_id = self._find_lost_observer(cx, cy, y2 - y1, frame_idx,
                                                       [b for t, b in frame_boxes if t != track_id])
                    if prev_id is not None:
                        self._relink(prev_id, track_id, (x1, y1, x2, y2), vehicle_cls_name, frame_idx)

                if track_id not in self.vehicles:
                    if in_bottom_roi:
                        was_in_bottom = True
                        is_recognized = True
                        init_status = VehicleStatus.APPROACHING
                        reason = "Tiếp cận vạch dừng (ROI Bottom)"
                    elif in_top_roi:
                        was_in_bottom = False
                        is_recognized = False
                        init_status = VehicleStatus.IGNORED
                        reason = "Xe từ làn khác đi vào ROI TOP (Không nhận diện)"
                    else:
                        was_in_bottom = False
                        is_recognized = False
                        init_status = VehicleStatus.IGNORED
                        reason = "Ngoài vùng giám sát"

                    self.vehicles[track_id] = {
                        "status": init_status,
                        "class_name": vehicle_cls_name,
                        "start_frame": None,
                        "start_pos": None,
                        "lights_at_crossing": None,
                        "direction": "UNKNOWN",
                        "reason": reason,
                        "bbox": (x1, y1, x2, y2),
                        "was_in_bottom": was_in_bottom,
                        "passed_stopline": False,
                        "is_recognized": is_recognized,
                        "last_frame": frame_idx,
                        "top_streak": 0,
                        "cross_candidate": None,
                    }
                else:
                    self.vehicles[track_id]["bbox"] = (x1, y1, x2, y2)
                    self.vehicles[track_id]["class_name"] = vehicle_cls_name
                    self.vehicles[track_id]["last_frame"] = frame_idx

                v_info = self.vehicles[track_id]

                if in_bottom_roi:
                    v_info["was_in_bottom"] = True
                    if not v_info.get("passed_stopline", False):
                        self.approach_paths[track_id].append((cx, cy))
                    if not v_info.get("passed_stopline", False) and v_info.get("status") == VehicleStatus.IGNORED:
                        v_info["is_recognized"] = True
                        v_info["status"] = VehicleStatus.APPROACHING
                        v_info["reason"] = "Tiếp cận vạch dừng (ROI Bottom)"

                if v_info["was_in_bottom"] and not v_info.get("passed_stopline", False):
                    if in_top_roi:
                        if v_info.get("cross_candidate") is None:
                            v_info["cross_candidate"] = (frame_idx, (cx, cy), light_state.copy())
                        v_info["top_streak"] = v_info.get("top_streak", 0) + 1
                    else:
                        v_info["top_streak"] = 0
                        v_info["cross_candidate"] = None

                    if v_info["top_streak"] >= self.cross_confirm_frames:
                        cross_frame, cross_pos, cross_lights = v_info["cross_candidate"]
                        v_info["passed_stopline"] = True
                        v_info["status"] = VehicleStatus.OBSERVING
                        v_info["start_frame"] = cross_frame
                        v_info["start_pos"] = cross_pos
                        v_info["lights_at_crossing"] = cross_lights
                        v_info["is_recognized"] = True
                        v_info["reason"] = f"Đi qua stopline -> Bắt đầu theo dõi ({self.observe_seconds}s)"
                        self.trajectories[track_id].append((cross_pos[0], cross_pos[1], cross_frame))
                        self._add_lane_line(track_id, cross_pos[1]) 

                if in_top_roi:
                    if v_info["was_in_bottom"] and (
                        v_info.get("passed_stopline", False) or v_info.get("cross_candidate") is not None
                    ):
                        v_info["is_recognized"] = True
                        if v_info["status"] in (VehicleStatus.OBSERVING, VehicleStatus.VIOLATION, VehicleStatus.LEGITIMATE, VehicleStatus.LEGAL_PASS):
                            self.trajectories[track_id].append((cx, cy, frame_idx))
                    else:
                        v_info["is_recognized"] = False
                        v_info["status"] = VehicleStatus.IGNORED
                        v_info["reason"] = "Xe từ làn khác đi vào ROI TOP (Không nhận diện)"
                else:
                    if v_info["was_in_bottom"]:
                        v_info["is_recognized"] = True
                        if not v_info.get("passed_stopline", False):
                            v_info["status"] = VehicleStatus.APPROACHING
                    else:
                        v_info["is_recognized"] = False

                if v_info["status"] == VehicleStatus.OBSERVING and v_info.get("is_recognized", False):
                    start_x, start_y = v_info["start_pos"]
                    elapsed_frames = frame_idx - v_info["start_frame"]

                    dx = cx - start_x
                    forward_depth = start_y - cy

                    lateral_offset = dx + 0.80 * forward_depth
                    lane_offset = self._lane_offset(start_x, start_y, dx, forward_depth, v_info.get("approach_slope"))

                    is_turn_right = (
                        dx > 15 and forward_depth >= 15 and (lateral_offset >= 40 or dx >= 45)
                        and (lane_offset is None or lane_offset >= self.right_guard_px)
                    )

                    # Rẽ trái: lệch trái mạnh so với bù phối cảnh cố định, HOẶC (khi biết hướng làn của xe)
                    # lệch trái >= 50 px so với hướng làn — xe làn trong cùng rẽ trái vẫn có thể có dx > 0 trên ảnh.
                    is_turn_left = (
                        (forward_depth >= 20 and lateral_offset <= -50)
                        or (start_x <= 450 and dx <= -50 and forward_depth >= 15)
                        or (lane_offset is not None and forward_depth >= 20 and lane_offset <= -50)
                    ) and not is_turn_right

                    not_turning = not is_turn_right and not is_turn_left
                    straight_offset = lane_offset if lane_offset is not None else lateral_offset
                    is_straight_track = forward_depth >= self.straight_depth_px and abs(straight_offset) < 35
                    is_straight_deep = forward_depth >= self.deep_threshold_px and not_turning
                    is_straight_timeout = elapsed_frames >= self.max_observe_frames and forward_depth >= 25 and not_turning

                    cross_lights = v_info.get("lights_at_crossing") or light_state
                    is_red_cross = not straight_allowed(cross_lights)
                    is_still_timeout_on_red = elapsed_frames >= self.max_observe_frames and is_red_cross and not_turning

                    direction = None
                    if is_turn_right:
                        direction = "RIGHT"
                    elif is_turn_left:
                        direction = "LEFT"
                    elif is_straight_track or is_straight_deep or is_straight_timeout or is_still_timeout_on_red:
                        direction = "STRAIGHT"

                    if direction is not None:
                        stood_still = is_still_timeout_on_red and forward_depth < 25
                        self._resolve(track_id, v_info, direction, cross_lights, stood_still=stood_still)

        for track_id, v_info in self.vehicles.items():
            if (
                v_info["status"] != VehicleStatus.OBSERVING
                or v_info.get("lost")
                or track_id in current_active_ids
                or frame_idx - v_info["last_frame"] < self.lost_frames
            ):
                continue
            v_info["lost"] = True
            traj = self.trajectories.get(track_id)
            if not traj:
                continue
            start_x, start_y = v_info["start_pos"]
            last_x, last_y, _ = traj[-1]
            dx = last_x - start_x
            forward_depth = start_y - last_y
            if forward_depth < 15:
                v_info["reason"] = "Mat dau truoc khi du du lieu quy dao"
                continue
            lane_offset = self._lane_offset(start_x, start_y, dx, forward_depth, v_info.get("approach_slope"))
            if lane_offset is not None:
                is_right = dx > 15 and lane_offset >= self.right_guard_px
            else:
                is_right = dx > 15 and dx + 0.80 * forward_depth >= 40
            cross_lights = v_info["lights_at_crossing"] or light_state
            if is_right:
                self._resolve(track_id, v_info, "RIGHT", cross_lights, note=" (mat dau)")
                continue
            if straight_allowed(cross_lights) == turn_allowed(cross_lights, "LEFT"):
                self._resolve(track_id, v_info, "STRAIGHT_OR_LEFT", cross_lights, note=" (mat dau)")
            else:
                v_info["reason"] = "Mat dau: chua phan biet duoc di thang / re trai"

        return light_state

    @staticmethod
    def _spot_occupied(old_bbox, other_boxes):
        """Chỗ xe cũ đứng lần cuối có đang bị một khung cùng cỡ chiếm không -> xe cũ thực ra vẫn còn đó
        (đứng chờ, ByteTrack đổi ID) nên ID mới ở chỗ khác KHÔNG phải nó (1phut.mov: xe 457 đứng chờ ở vạch,
        xe 729 của đường cắt ngang chạy qua gần đó)."""
        ox1, oy1, ox2, oy2 = old_bbox
        ocx, ow, oh = (ox1 + ox2) / 2, ox2 - ox1, oy2 - oy1
        for bx1, by1, bx2, by2 in other_boxes:
            if (abs((bx1 + bx2) / 2 - ocx) <= max(15, 0.5 * ow) and abs(by2 - oy2) <= max(15, 0.4 * oh)
                    and 0.6 <= (by2 - by1) / max(oh, 1) <= 1.6):
                return True
        return False

    def _find_lost_observer(self, cx, cy, height, frame_idx, other_boxes=()):
        """Xe ĐANG THEO DÕI QUỸ ĐẠO (chưa kết luận) vừa mất dấu gần điểm (cx, cy), cỡ khung tương đương `height`,
        trong relink_frames, và chỗ nó mất dấu đang trống. None nếu không có."""
        best, best_d = None, None
        for tid, vi in self.vehicles.items():
            if vi["status"] != VehicleStatus.OBSERVING or not vi.get("passed_stopline"):
                continue
            gap = frame_idx - vi["last_frame"]
            if gap <= 0 or gap > self.relink_frames:
                continue
            traj = self.trajectories.get(tid)
            if traj:
                lx, ly = traj[-1][0], traj[-1][1]
            else:
                bx1, _, bx2, by2 = vi["bbox"]
                lx, ly = (bx1 + bx2) / 2, by2
            h = vi["bbox"][3] - vi["bbox"][1]
            if h <= 0 or not (self.relink_size_ratio[0] <= height / h <= self.relink_size_ratio[1]):
                continue
            d = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
            max_d = min(self.relink_base_px + self.relink_px_per_frame * gap, self.relink_max_px)
            if d <= max_d and (best_d is None or d < best_d) and not self._spot_occupied(vi["bbox"], other_boxes):
                best, best_d = tid, d
        return best

    def _relink(self, old_id, new_id, bbox, cls_name, frame_idx):
        """ID mới nhận toàn bộ trạng thái theo dõi của ID cũ (điểm qua vạch, đèn lúc qua vạch, hướng làn, quỹ đạo)."""
        old = self.vehicles[old_id]
        info = dict(old)
        info.update(bbox=bbox, class_name=cls_name, last_frame=frame_idx, lost=False, is_recognized=True,
                    relinked_from=old_id)
        self.vehicles[new_id] = info
        self.trajectories[new_id] = deque(self.trajectories.get(old_id, ()), maxlen=self.history_len)
        old.update(status=VehicleStatus.IGNORED, is_recognized=False, lost=True,
                   reason=f"Doi ID -> {new_id} (cung xe)")
        self._relinks.append((old_id, new_id))

    def pop_relinks(self):
        """Các cặp (ID cũ, ID mới) của cùng một xe đang theo dõi quỹ đạo, phát hiện từ lần gọi trước."""
        out, self._relinks = self._relinks, []
        return out

    # Mỗi nhóm = một bóng đèn vật lý; trong nhóm chỉ một màu sáng tại một thời điểm.
    LIGHT_GROUPS = (
        ("red_light", "yellow_light", "green_light"),
        ("red_left_arrow", "yellow_left_arrow", "green_left_arrow"),
        ("red_right_arrow", "yellow_right_arrow", "green_right_arrow"),
    )

    def _smooth_lights(self, raw, frame_idx):
        """
        Làm mượt trạng thái đèn theo TỪNG bóng đèn (đèn tròn / mũi tên trái / mũi tên phải).
        Mô hình hay bỏ sót 1 bóng trong vài frame (đèn LED nhấp nháy theo tần số quét, bị che, ở xa) trong khi
        vẫn thấy các bóng khác -> nếu chỉ giữ cả trạng thái khi KHÔNG thấy đèn nào thì đúng frame xe qua vạch có thể
        mất mũi tên xanh, xe rẽ hợp lệ bị tính vi phạm. Ở đây mỗi nhãn được coi là còn sáng thêm light_hold_frames
        (5 s) sau lần cuối thấy; trong cùng một bóng, nếu có màu mới thấy gần đây hơn thì lấy màu mới nhất
        (đèn vừa đổi màu, không giữ màu cũ).

        Chống nhận nhầm thoáng qua: một màu chỉ được tính (và chỉ được thay màu cũ) khi đã thấy ỔN ĐỊNH — ít nhất
        light_confirm_hits lần trong light_confirm_window frame gần nhất. VD 1phut.mov khung 1291–1292: mũi tên trái
        đang nháy tắt bị nhận nhầm thành mũi tên ĐỎ đúng 2 frame, đúng lúc xe 294 chạm vạch -> trước đây màu đỏ
        "mới nhất" thắng màu xanh, xe rẽ trái hợp lệ bị tính vi phạm. Đèn đổi màu thật sáng liên tục nhiều giây
        nên chỉ trễ ~0.1 s.
        """
        for lab in raw["active_labels"]:
            self._label_hits.setdefault(lab, deque()).append(frame_idx)
        for hits in self._label_hits.values():
            while hits and frame_idx - hits[0] >= self.light_confirm_window:
                hits.popleft()
        for lab in raw["active_labels"]:
            # Chỉ cập nhật khi frame NÀY thấy nhãn đó VÀ nó đã ổn định -> màu cũ thôi được làm mới ngay khi đèn đổi
            if len(self._label_hits[lab]) >= self.light_confirm_hits:
                self._label_seen[lab] = frame_idx      # lần cuối thấy ỔN ĐỊNH
        state: dict = {k: False for k in raw if k != "active_labels"}
        active = []
        for group in self.LIGHT_GROUPS:
            recent = [(self._label_seen[l], l) for l in group
                      if l in self._label_seen and frame_idx - self._label_seen[l] <= self.light_hold_frames]
            if not recent:
                continue
            newest = max(f for f, _ in recent)
            for f, lab in recent:
                if f == newest:          # cùng frame mới nhất (hiếm: mô hình gắn 2 màu) -> giữ cả hai như cũ
                    state[lab] = True
                    active.append(lab)
        state["active_labels"] = active
        return state

    def _add_lane_line(self, track_id, stopline_y):
        """
        Fit đường thẳng qua quỹ đạo tiếp cận của xe vừa qua vạch:
        - Lưu hướng làn RIÊNG của xe (approach_slope = số px dạt ngang trên mỗi px tiến lên) để tính độ dạt
          khi chưa có điểm tụ.
        - Nếu quỹ đạo đủ dài, thêm vào tập đường làn và cập nhật lại điểm tụ.
        """
        path = self.approach_paths.pop(track_id, None)
        if not path or len(path) < 15:
            return
        pts = np.asarray(path, dtype=np.float32)
        y_span = float(np.ptp(pts[:, 1]))
        if y_span < 30:
            return
        vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        if abs(vy) < 1e-6 or abs(vx / vy) > 1.5:
            return
        if track_id in self.vehicles:
            self.vehicles[track_id]["approach_slope"] = float(-vx / vy)
        if y_span < 60:
            return
        self.lane_lines.append((float(vx), float(vy), float(x0), float(y0)))
        self._update_vanishing_point(stopline_y)

    def _update_vanishing_point(self, stopline_y):
        """Giao điểm bình phương tối thiểu của các làn; loại làn lệch nhiều (xe chuyển làn) rồi tính lại."""
        lines = np.asarray(self.lane_lines, dtype=np.float64)
        if len(lines) < 3:
            return
        normals = np.column_stack([-lines[:, 1], lines[:, 0]])
        offsets = np.einsum("ij,ij->i", normals, lines[:, 2:4])
        keep = np.ones(len(lines), dtype=bool)
        vp = None
        for _ in range(2):
            if keep.sum() < 3:
                return
            vp = np.linalg.lstsq(normals[keep], offsets[keep], rcond=None)[0]
            residual = np.abs(normals @ vp - offsets)
            keep = residual <= max(40.0, float(np.median(residual)) * 3)
        if vp is not None and vp[1] < stopline_y - 50:
            self.vanishing_point = (float(vp[0]), float(vp[1]))

    def _lane_offset(self, start_x, start_y, dx, forward_depth, approach_slope=None):
        """
        Độ dạt ngang (pixel, dương = sang phải) so với hướng làn tiếp cận tại điểm qua vạch (start_x, start_y).
        Hướng làn lấy từ điểm tụ nếu đã ước lượng được; nếu chưa, lấy từ quỹ đạo tiếp cận của chính xe
        (approach_slope). None nếu không có cả hai.
        """
        if self.vanishing_point is not None:
            vp_x, vp_y = self.vanishing_point
            if start_y - vp_y >= 20:
                return dx - (vp_x - start_x) / (start_y - vp_y) * forward_depth
        if approach_slope is not None:
            return dx - approach_slope * forward_depth
        return None

    def _resolve(self, track_id, v_info, direction, cross_lights, stood_still=False, note=""):
        """
        Gán hướng đi đã xác định cho xe và đối chiếu với tín hiệu đèn TẠI THỜI ĐIỂM VƯỢT VẠCH (cross_lights).
        Không dùng đèn hiện tại: xe vào giao lộ khi đèn xanh / vàng rồi đèn mới chuyển đỏ là hợp lệ.
        """
        v_info["direction"] = direction

        if direction == "STRAIGHT_OR_LEFT":
            if not straight_allowed(cross_lights):
                self._mark_violation(track_id, v_info, "Vi pham: Di thang / re trai khi den do" + note)
            else:
                v_info["status"] = VehicleStatus.LEGAL_PASS
                v_info["reason"] = "Di thang / re trai hop le (den xanh)" + note
            return

        if direction == "STRAIGHT":
            if not straight_allowed(cross_lights):
                if stood_still:
                    reason = f"Vi pham: Qua stopline va dung yen qua {self.observe_seconds:.1f}s khi den do"
                else:
                    reason = "Vi pham: Di thang khi den do"
                self._mark_violation(track_id, v_info, reason + note)
            else:
                v_info["status"] = VehicleStatus.LEGAL_PASS
                v_info["reason"] = "Di thang hop le (den xanh)" + note
            return

        side = "phai" if direction == "RIGHT" else "trai"
        if turn_allowed(cross_lights, direction):
            v_info["status"] = VehicleStatus.LEGITIMATE
            v_info["reason"] = f"Re {side} hop le (co den re {side})" + note
            if track_id not in self.legitimate_ids:
                self.legitimate_ids.add(track_id)
                self.legitimate_turn_count += 1
                if direction == "RIGHT":
                    self.legitimate_right_count += 1
                else:
                    self.legitimate_left_count += 1
        else:
            self._mark_violation(track_id, v_info, f"Vi pham: Re {side} khi den do" + note)

    def _mark_violation(self, track_id, v_info, reason):
        v_info["status"] = VehicleStatus.VIOLATION
        v_info["reason"] = reason
        if track_id not in self.violation_ids:
            self.violation_ids.add(track_id)
            self.violation_count += 1

    def draw_visuals(self, frame, frame_idx, extra_lines=None):
        """
        Vẽ toàn bộ hình ảnh trực quan:
        1. Vết quỹ đạo xe (Trajectory paths)
        2. Bounding box phân màu theo trạng thái (Xanh / Vàng theo dõi / Đỏ vi phạm / Xanh ngọc hợp lệ)
        3. Dashboard HUD thống kê trên cùng góc phải

        extra_lines: các hàng thêm vào cuối bảng HUD, xem `_draw_hud`.
        """
        extra_lines = extra_lines or []
        w = frame.shape[1]

        for track_id, info in self.vehicles.items():
            # Chỉ vẽ quỹ đạo khi xe ĐANG được theo dõi sau vạch. Đã kết luận (vi phạm / hợp lệ) hoặc mất dấu
            # -> hết theo dõi -> xoá đường kẻ (khung xe vẫn giữ màu trạng thái).
            if not info.get("is_recognized", False) or info["status"] != VehicleStatus.OBSERVING or info.get("lost"):
                continue

            pts = list(self.trajectories[track_id])
            if len(pts) < 2:
                continue

            path_color = (0, 215, 255)
            thickness = 1

            for i in range(1, len(pts)):
                pt1 = (pts[i - 1][0], pts[i - 1][1])
                pt2 = (pts[i][0], pts[i][1])
                cv2.line(frame, pt1, pt2, path_color, thickness)

        for track_id, info in self.vehicles.items():
            if not info.get("is_recognized", False):
                continue

            last_f = info.get("last_frame", 0)
            if frame_idx - last_f > 2:
                continue

            bbox = info.get("bbox")
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            status = info["status"]

            # Chỉ vẽ khung màu theo trạng thái, không vẽ chữ trên khung (thông tin xe xem ở sidebar)
            if status == VehicleStatus.VIOLATION:
                box_color, thickness = (0, 0, 255), 2        # đỏ: vi phạm
            elif status == VehicleStatus.LEGITIMATE:
                box_color, thickness = (0, 255, 128), 1      # xanh ngọc: rẽ hợp lệ
            elif status == VehicleStatus.LEGAL_PASS:
                box_color, thickness = (0, 220, 100), 1      # xanh lá: đi thẳng hợp lệ
            elif status == VehicleStatus.OBSERVING:
                box_color, thickness = (0, 215, 255), 1      # vàng: đang theo dõi quỹ đạo
            else:
                box_color, thickness = (0, 255, 0), 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

        self._draw_hud(frame, frame_idx, extra_lines)
        return frame

    def _draw_hud(self, frame, frame_idx, extra_lines):
        """
        extra_lines: các hàng thêm [(nhãn, giá trị, màu chấm BGR)] — VD: ("Không đội mũ bảo hiểm", 5, màu hồng).
        Vẫn nhận kiểu cũ (chuỗi, màu): khi đó cả chuỗi là nhãn, không có giá trị.
        """
        from utils.text_render import TextLayer

        w = frame.shape[1]
        c_t1, c_t2, c_t3 = (243, 239, 237), (179, 168, 164), (143, 130, 125)
        c_line, c_signal, c_ok = (48, 44, 41), (77, 72, 229), (138, 195, 76)

        num_observing = sum(
            1 for v in self.vehicles.values()
            if v["status"] == VehicleStatus.OBSERVING and v.get("is_recognized", False)
            and frame_idx - v.get("last_frame", 0) <= 5
        )
        rows = [
            ("Đang theo dõi quỹ đạo", str(num_observing), c_t3),
            ("Vượt đèn đỏ", str(self.violation_count), c_signal),
            (f"Rẽ hợp lệ (phải {self.legitimate_right_count}, trái {self.legitimate_left_count})",
             str(self.legitimate_turn_count), c_ok),
        ]
        for extra in extra_lines:
            if len(extra) == 3:
                rows.append((extra[0], str(extra[1]), extra[2]))
            else:
                rows.append((extra[0], "", extra[1]))

        pad, row_h, head_h = 14, 24, 36
        panel_w = 280
        panel_h = head_h + row_h * len(rows) + 8
        px2, py1 = w - 16, 16
        px1, py2 = px2 - panel_w, py1 + panel_h

        roi = frame[py1:py2, px1:px2]
        dark = np.full_like(roi, (13, 9, 8))
        cv2.addWeighted(dark, 0.86, roi, 0.14, 0, roi)
        r = 10
        for (cx, cy), ang in (((px1 + r, py1 + r), 180), ((px2 - r, py1 + r), 270), ((px1 + r, py2 - r), 90), ((px2 - r, py2 - r), 0)):
            cv2.ellipse(frame, (cx, cy), (r, r), ang, 0, 90, c_line, 1, cv2.LINE_AA)
        cv2.line(frame, (px1 + r, py1), (px2 - r, py1), c_line, 1)
        cv2.line(frame, (px1 + r, py2), (px2 - r, py2), c_line, 1)
        cv2.line(frame, (px1, py1 + r), (px1, py2 - r), c_line, 1)
        cv2.line(frame, (px2, py1 + r), (px2, py2 - r), c_line, 1)

        T = TextLayer()
        T.add(px1 + pad, py1 + 23, "Phân tích quỹ đạo", c_t1, 13, "sans-medium")
        T.add(px2 - pad, py1 + 23, f"ngưỡng {self.observe_seconds:g} s", c_t3, 12, align="right")
        cv2.line(frame, (px1 + pad, py1 + head_h - 2), (px2 - pad, py1 + head_h - 2), c_line, 1)

        for i, (label, value, color) in enumerate(rows):
            base = py1 + head_h + 17 + i * row_h
            cv2.circle(frame, (px1 + pad + 3, base - 4), 3, color, -1, cv2.LINE_AA)
            T.add(px1 + pad + 14, base, label, c_t2, 12)
            T.add(px2 - pad, base, value, c_t1, 13, "mono", align="right")

        T.flush(frame, px1, px2 + 1)
