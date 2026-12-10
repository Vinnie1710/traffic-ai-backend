# utils/plate_reader.py
# Đọc biển số các xe có thể cần cho hồ sơ vi phạm (TrafficViolationTracker.plate_candidates) qua nhiều khung hình rồi
# BÌNH CHỌN ra biển đúng nhất của từng xe; xe đã chốt biển (SETTLE_VOTES) thì thôi đọc.
#   - Mỗi xe, mỗi lượt đọc: tìm biển THUỘC xe đó (lượt 1: biển mô hình dò biển thấy trên cả khung; lượt 2: dò lại
#     riêng vùng đuôi xe trên khung gốc nét hơn) -> OCR (models/ocr.py) -> 1 phiếu bầu cho chuỗi đọc được.
#   - PlateVoteTracker gộp phiếu qua nhiều khung: OCR hay đọc lệch 1–2 ký tự giữa các khung nên chọn theo nhóm chuỗi
#     gần giống nhau, không chỉ theo số lần đọc.
# Kết quả (ảnh + chữ biển số) dùng cho hồ sơ vi phạm (utils/violation_sidebar.py).
import math
from functools import lru_cache

from models.license_plate import model as lp_yolo_model
from models.ocr import read_plate_details, read_plates
from models.yolo_types import INFER_KW, as_results

# Xe có mép dưới bbox cách đáy khung hình <= số pixel này coi như đang bị cắt (biển số chưa vào khung)
BOTTOM_EDGE_PX = 3
# Mỗi xe đọc biển số tối đa 8 lần / giây: mỗi lần đọc phải chạy lại mô hình dò biển trên vùng đuôi xe (~11 ms / xe),
# trong khi các khung liền nhau gần như giống hệt nhau. Các xe được xếp lệch khung (theo ID) để tải chia đều.
# 0 = đọc mọi khung.
PLATE_READS_PER_SEC = 8
# Đọc đủ thì dừng: biển thắng phiếu đúng định dạng biển VN (có '-', >= 7 ký tự) và ĐÚNG chuỗi đó đã đọc ra >= 3 lần
# -> chốt, thôi đọc xe này. Xe đứng chờ đèn đỏ trước đây bị đọc trung bình 54 lần (tối đa 458) dù biển không đổi.
# Thử trên 109 xe của 1phut.mov (20 s đầu): 45 xe chốt sớm, 42 xe ra đúng biển như khi đọc hết; 3 xe khác thì 1 xe
# chốt được biển đúng định dạng trong khi đọc hết lại ra chuỗi rác, 2 xe lệch 1–2 ký tự (không rõ bên nào đúng).
SETTLE_VOTES = 3
# Xe đứng yên (chờ đèn đỏ) thì ảnh gần như y hệt giữa các khung -> chỉ đọc lại khi xe đã dịch chuyển ít nhất
# max(3 px, 5% chiều cao khung xe) kể từ lần đọc trước. Hàng xe nhích lên (lại gần camera) thì đọc tiếp.
STILL_READ_PX = 3
STILL_READ_FRAC = 0.05


# ─────────────────────────── Bình chọn biển số ───────────────────────────
class PlateVoteTracker:
    """
    Biểu quyết biển số của từng xe qua nhiều khung hình:
    - Lưu trữ lịch sử đọc OCR của từng xe (votes).
    - Biểu quyết chọn chuỗi ký tự xuất hiện nhiều nhất và có độ tin cậy cao nhất.
    - Lưu ảnh crop đẹp nhất (lớn, tin cậy cao) THEO TỪNG CHUỖI đọc được -> ảnh trả về luôn là ảnh
      của đúng chuỗi thắng phiếu (không ghép chữ của lần đọc này với ảnh của lần đọc khác).
    """

    def __init__(self):
        self.tracks = {}
        self._best_cache = {}   # track_id -> kết quả get_best, xoá khi xe có lượt đọc mới
        self._settled = set()   # track_id đã chốt biển (settled) -> thôi đọc

    def settled(self, track_id) -> bool:
        """Biển của xe đã chắc chắn (SETTLE_VOTES lần ra đúng 1 chuỗi biển VN đầy đủ) -> không cần đọc thêm."""
        if track_id in self._settled:
            return True
        best = self.get_best(track_id)[0]
        if best and "-" in best and len(best.replace("-", "")) >= 7 \
                and len(self.tracks[track_id]["votes"][best]) >= SETTLE_VOTES:
            self._settled.add(track_id)
            return True
        return False

    def add_reading(self, track_id, crop, conf, text):
        self._best_cache.pop(track_id, None)
        t = self.tracks.setdefault(track_id, {
            "votes": {},
            "crops": {},          # {chuỗi: (crop, conf)} ảnh đẹp nhất của từng chuỗi
            "best_crop": None,    # ảnh đẹp nhất bất kể chuỗi (chỉ dùng khi chưa có chuỗi hợp lệ)
            "best_conf": 0.0,
        })

        clean_t = text.strip().upper() if text else ""
        valid = len(clean_t.replace("-", "")) >= 2
        if valid:
            t["votes"].setdefault(clean_t, []).append(conf)

        if crop is not None and crop.size > 0:
            if self._better(crop, conf, t["best_crop"], t["best_conf"]):
                t["best_conf"] = conf
                t["best_crop"] = crop.copy()
            if valid:
                prev_crop, prev_conf = t["crops"].get(clean_t, (None, 0.0))
                if self._better(crop, conf, prev_crop, prev_conf):
                    t["crops"][clean_t] = (crop.copy(), conf)

    @staticmethod
    def _better(crop, conf, prev_crop, prev_conf):
        """Ảnh mới tốt hơn nếu lớn hơn rõ rệt, hoặc gần bằng nhưng tin cậy cao hơn."""
        if prev_crop is None:
            return True
        area = crop.shape[0] * crop.shape[1]
        prev_area = prev_crop.shape[0] * prev_crop.shape[1]
        return area > prev_area * 1.05 or (area >= prev_area * 0.85 and conf > prev_conf)

    def get_best(self, track_id):
        """(chuỗi thắng phiếu, ảnh của đúng chuỗi đó). Lưu kết quả tới khi xe có lượt đọc mới."""
        if track_id not in self._best_cache:
            self._best_cache[track_id] = self._compute_best(track_id)
        return self._best_cache[track_id]

    def _compute_best(self, track_id):
        if track_id not in self.tracks:
            return None, None
        t = self.tracks[track_id]
        votes = t["votes"]
        if not votes:
            return None, t["best_crop"]

        # Ưu tiên chuỗi đủ dài như biển số VN đầy đủ (>= 7 ký tự, VD 29D2-20743, 29A-12345): chuỗi cụt
        # (đọc được 1 phần, VD "66-905") không được thắng chỉ vì lặp lại vài lần khi đã có chuỗi đầy đủ
        candidates = []
        for min_len in (7, 4, 3):
            candidates = [k for k in votes if len(k.replace("-", "")) >= min_len]
            if candidates:
                break
        if not candidates:
            candidates = list(votes.keys())

        # Điểm mỗi chuỗi = tổng độ tin cậy × √(số ký tự). OCR hay đọc lệch 1–2 ký tự giữa các frame
        # (2826-3392 / 2896-3382 ...) làm phiếu của biển ĐÚNG bị chia nhỏ -> gộp điểm các chuỗi gần giống
        # (khoảng cách sửa ≤ 2) rồi mới so; trong nhóm thắng, chuỗi có điểm riêng cao nhất là kết quả.
        score = {k: sum(votes[k]) * (len(k.replace("-", "")) ** 0.5) for k in candidates}
        near = {k: [k2 for k2 in candidates if _edit_distance(k, k2) <= 2] for k in candidates}
        group = {k: sum(score[k2] for k2 in near[k]) for k in candidates}
        center = max(candidates, key=lambda k: (group[k], score[k]))
        best_text = max(near[center], key=lambda k: score[k])   # chuỗi được đọc nhiều / chắc nhất trong nhóm thắng
        crop = t["crops"].get(best_text, (None, 0.0))[0]
        return best_text, crop if crop is not None else t["best_crop"]

    def forget(self, track_id):
        self.tracks.pop(track_id, None)
        self._best_cache.pop(track_id, None)
        self._settled.discard(track_id)


@lru_cache(maxsize=65536)   # cùng một cặp chuỗi được so lại liên tục mỗi lần bình chọn
def _edit_distance(a, b):
    """Khoảng cách Levenshtein giữa 2 chuỗi biển số (bỏ dấu '-')."""
    a, b = a.replace("-", ""), b.replace("-", "")
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ─────────────────────────── Biển nào thuộc xe nào ───────────────────────────
def _plate_fit(vbox, pbox):
    """
    Biển số `pbox` khớp với xe `vbox` tới mức nào (càng nhỏ càng khớp), None nếu không thể là biển của xe này.
    Biển phải nằm TRONG khung xe theo chiều ngang và ở phần dưới xe (từ 30% chiều cao trở xuống);
    điểm = lệch khỏi giữa xe theo chiều ngang + lệch khỏi vị trí biển thường gặp (~80% chiều cao), chuẩn hoá theo cỡ xe.
    """
    vx1, vy1, vx2, vy2 = vbox
    w, h = max(vx2 - vx1, 1), max(vy2 - vy1, 1)
    px, py = (pbox[0] + pbox[2]) / 2.0, (pbox[1] + pbox[3]) / 2.0
    if not (vx1 <= px <= vx2 and vy1 + 0.30 * h <= py <= vy2 + 0.05 * h):
        return None
    return abs(px - (vx1 + vx2) / 2.0) / w + abs(py - (vy1 + 0.80 * h)) / h


def plate_owned_by(vbox, pbox, all_boxes, margin=0.05):
    """
    Điểm khớp nếu biển `pbox` thuộc về xe `vbox`, None nếu không.
    Xe chạy sát / chồng khung (VD xe máy ngay sau đuôi ô tô): biển của xe kia nằm lọt trong khung xe này ->
    biển chỉ được giao cho xe KHỚP NHẤT trong số mọi xe đang có trên khung hình.
    """
    mine = _plate_fit(vbox, pbox)
    if mine is None:
        return None
    for ob in all_boxes or ():
        if tuple(ob) == tuple(vbox):
            continue
        other = _plate_fit(ob, pbox)
        if other is not None and other + margin < mine:
            return None
    return mine


# ─────────────────────────── Đọc biển số qua các khung hình ───────────────────────────
class PlateReader:
    """
    Đọc biển số các xe đang xét ở mỗi khung hình và bình chọn qua nhiều khung.
    orig_frame (khung gốc, có thể 4K) dùng để cắt ảnh biển số nét; không truyền thì cắt từ khung 1280×720.
    """

    def __init__(self, fps=30.0):
        self.fps = max(float(fps), 1.0)
        self.votes = PlateVoteTracker()
        self._step = max(1, round(self.fps / PLATE_READS_PER_SEC)) if PLATE_READS_PER_SEC else 1
        self._all_boxes = []          # khung mọi xe ở khung hiện tại (để xét biển thuộc xe nào)
        self._last_read = {}          # track_id -> (tâm x, đáy y) của xe ở lần đọc gần nhất

    # ── mỗi khung hình ──
    def due(self, vehicle_boxes, frame_idx):
        """Các xe cần đọc biển ở khung này: tới phiên (PLATE_READS_PER_SEC, các xe xếp lệch khung theo ID), CHƯA chốt
        biển và đã dịch chuyển kể từ lần đọc trước. Rỗng -> khung này không cần chạy mô hình dò biển."""
        return [b for b in vehicle_boxes if b.id is not None and (frame_idx + int(b.id[0])) % self._step == 0
                and not self.votes.settled(int(b.id[0])) and self._moved(b)]

    def _moved(self, box) -> bool:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        last = self._last_read.get(int(box.id[0]))
        return last is None or math.hypot((x1 + x2) / 2 - last[0], y2 - last[1]) >= max(
            STILL_READ_PX, STILL_READ_FRAC * (y2 - y1))

    def set_vehicles(self, all_vehicle_boxes):
        """Khung MỌI xe ở khung hiện tại (kể cả xe không đọc biển), gọi ở MỌI khung: biển số chỉ giao cho xe khớp nhất
        (plate_owned_by) — dùng cả cho read_now() ở khung không có xe nào tới phiên đọc."""
        self._all_boxes = [tuple(map(int, b.xyxy[0].tolist())) for b in all_vehicle_boxes] \
            if all_vehicle_boxes is not None else []

    def update(self, vehicle_boxes, plate_boxes, frame, orig_frame=None):
        """
        Đọc biển số các xe `vehicle_boxes` (đã lọc bằng due()) rồi bình chọn. Ảnh biển của mọi xe được gom lại rồi
        OCR một lượt (read_plates). Gọi set_vehicles() trước.
        Lượt 2 (dò lại vùng đuôi xe) chạy RIÊNG từng xe, không gộp lô: gộp lô thì YOLO đệm mọi ảnh thành ô vuông 640×640
        thay vì khung vừa ảnh -> biển ở xa đọc khác hẳn (1phut.mov, 20 s đầu: 68/90 xe ra đúng biển so với 86/90) mà
        cũng không nhanh hơn (ảnh đệm lớn hơn -> mô hình tốn công hơn).
        """
        h = frame.shape[0]
        src, sx, sy = self._source(frame, orig_frame)
        jobs = []                            # (track_id, ảnh biển, độ tin cậy dò biển) cần OCR ở khung này
        for v_box in vehicle_boxes:
            vbox = tuple(map(int, v_box.xyxy[0].tolist()))
            if vbox[3] >= h - BOTTOM_EDGE_PX:
                # Xe chạm mép dưới khung hình: phần đuôi (biển số) đang bị cắt, thứ "giống biển số" còn
                # thấy được thường là gương / mũ / lưng người lái -> không đọc, chờ xe vào hẳn khung hình
                continue
            track_id = int(v_box.id[0])
            self._last_read[track_id] = ((vbox[0] + vbox[2]) / 2, vbox[3])
            # Lượt 1: biển tìm trên cả khung. Lượt 2: dò lại riêng vùng đuôi xe (ảnh gốc nét hơn). Lấy ảnh tin cậy hơn.
            crop, conf = self._plate_in_frame(vbox, plate_boxes, src, sx, sy)
            crop_rear, conf_rear = self._search_rear(src, vbox, sx, sy, top=0.30, conf=0.14)
            if crop_rear is not None and (crop is None or conf_rear > conf):
                crop, conf = crop_rear, conf_rear
            if crop is not None and crop.size > 0:
                jobs.append((track_id, crop, conf))

        for (track_id, crop, det_conf), (plate_text, ocr_conf) in zip(jobs, read_plates([j[1] for j in jobs])):
            if plate_text:
                self.votes.add_reading(track_id, crop, max(det_conf, ocr_conf), plate_text)

    def _plate_in_frame(self, vbox, plate_boxes, src, sx, sy, pad=4):
        """Lượt 1: trong các biển mô hình dò biển tìm thấy trên cả khung, lấy biển THUỘC xe `vbox` (khớp nhất trong
        mọi xe) -> (ảnh biển cắt từ `src`, độ tin cậy) hoặc (None, 0.0)."""
        if plate_boxes is None or len(plate_boxes) == 0:
            return None, 0.0
        best = None
        for p_box in plate_boxes:
            pb = tuple(map(int, p_box.xyxy[0].tolist()))
            fit = plate_owned_by(vbox, pb, self._all_boxes)
            if fit is not None and (best is None or fit < best[0]):
                best = (fit, pb, float(p_box.conf[0]))
        if best is None:
            return None, 0.0
        _, (px1, py1, px2, py2), p_conf = best
        sh, sw = src.shape[:2]
        cy1, cy2 = max(0, int((py1 - pad) * sy)), min(sh, int((py2 + pad) * sy))
        cx1, cx2 = max(0, int((px1 - pad) * sx)), min(sw, int((px2 + pad) * sx))
        if cy2 <= cy1 or cx2 <= cx1:
            return None, 0.0
        return src[cy1:cy2, cx1:cx2].copy(), p_conf

    def _search_rear(self, src, vbox, sx, sy, top=0.30, conf=0.14, pad=4):
        """
        Lượt 2: chạy lại mô hình biển số trên riêng vùng đuôi xe `vbox` (toạ độ khung 1280×720) của ảnh `src`
        (sx, sy: tỉ lệ src / khung 1280×720). Vùng cắt có thể dính biển của xe sát bên -> mỗi biển tìm được
        được đổi về toạ độ khung hình và chỉ nhận nếu THUỘC xe này (plate_owned_by); chọn biển khớp nhất.
        Trả về (ảnh biển, độ tin cậy) hoặc (None, 0.0).
        """
        vx1, vy1, vx2, vy2 = vbox
        cw, ch = vx2 - vx1, vy2 - vy1
        sh, sw = src.shape[:2]
        sub_y0 = max(0, int((vy1 + top * ch) * sy))
        sub_y1 = min(sh, int(vy2 * sy))
        pad_x = int(cw * 0.08 * sx)
        sub_x0 = max(0, int(vx1 * sx) - pad_x)
        sub_x1 = min(sw, int(vx2 * sx) + pad_x)
        sub = src[sub_y0:sub_y1, sub_x0:sub_x1]
        if sub.size == 0:
            return None, 0.0
        try:
            res = as_results(lp_yolo_model.predict(sub, conf=conf, verbose=False, **INFER_KW))
            boxes = res[0].boxes if res else None
        except Exception:
            return None, 0.0
        if boxes is None or len(boxes) == 0:
            return None, 0.0
        best = None
        for b in boxes:
            bx1, by1, bx2, by2 = b.xyxy[0].tolist()
            # toạ độ biển trên khung 1280×720 để so với khung các xe
            fb = ((bx1 + sub_x0) / sx, (by1 + sub_y0) / sy, (bx2 + sub_x0) / sx, (by2 + sub_y0) / sy)
            fit = plate_owned_by(vbox, fb, self._all_boxes)
            if fit is not None and (best is None or fit < best[0]):
                best = (fit, (bx1, by1, bx2, by2), float(b.conf[0]))
        if best is None:
            return None, 0.0
        _, (bx1, by1, bx2, by2), c = best
        bx1, by1 = max(0, int(bx1) - pad), max(0, int(by1) - pad)
        bx2, by2 = min(sub.shape[1], int(bx2) + pad), min(sub.shape[0], int(by2) + pad)
        if bx2 <= bx1 or by2 <= by1:
            return None, 0.0
        return sub[by1:by2, bx1:bx2].copy(), c

    @staticmethod
    def _source(frame, orig_frame):
        """(ảnh để cắt, tỉ lệ x, tỉ lệ y so với khung 1280×720): khung gốc nếu có, không thì chính khung đó."""
        src = frame if orig_frame is None else orig_frame
        return src, src.shape[1] / float(frame.shape[1]), src.shape[0] / float(frame.shape[0])

    # ── tra cứu ──
    def best(self, track_id):
        """(biển số thắng phiếu, ảnh của đúng biển đó) của xe, (None, None) nếu chưa đọc được."""
        return self.votes.get_best(track_id)

    def confidence_pct(self, track_id, plate_text):
        """Độ tin cậy trung bình (%) của các lượt đọc ra đúng `plate_text`, None nếu không có lượt nào."""
        votes = self.votes.tracks.get(track_id, {}).get("votes", {}).get(plate_text)
        return round(sum(votes) / len(votes) * 100, 1) if votes else None

    def read_now(self, v_bbox, frame, orig_frame):
        """Xe vi phạm chưa có biển số bình chọn: dò biển ở đuôi xe ngay lúc này (chỉ nhận biển THUỘC xe này) rồi OCR.
        Không thấy biển -> ("", None): hồ sơ tạm ghi ID-xxx; biển số còn được cập nhật tiếp khi xe đi gần camera hơn.
        Không OCR cả đuôi xe: mô hình OCR chỉ đọc ảnh cắt sát biển số, đưa cả đuôi xe vào sẽ ra chuỗi rác."""
        if v_bbox is None or v_bbox[3] >= frame.shape[0] - BOTTOM_EDGE_PX:
            return "", None                  # xe chạm mép dưới: phần đuôi (biển số) đang bị cắt
        src, sx, sy = self._source(frame, orig_frame)
        crop, _ = self._search_rear(src, tuple(map(int, v_bbox)), sx, sy, top=0.35, conf=0.10)
        if crop is None:
            return "", None
        text, _ = read_plate_details(crop)
        return text or "", crop

    def forget(self, track_ids, keep=()):
        """Xe đã rời khung hình lâu: bỏ ảnh / phiếu biển số khỏi bộ nhớ (video dài không bị phình RAM).
        `keep`: xe giữ lại (xe vi phạm: cuối video còn dùng phiếu bầu để tính độ tin cậy biển số khi lưu)."""
        for tid in track_ids:
            self._last_read.pop(tid, None)
            if tid not in keep:
                self.votes.forget(tid)
