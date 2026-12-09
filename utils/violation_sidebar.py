# utils/violation_sidebar.py
# Thanh bên của video kết quả: hồ sơ vi phạm mới nhất + nhật ký biển số.
# Thiết kế đồng bộ với giao diện web (theo skill unslop của Damir Sokolovsky, @heydamir, CC BY 4.0):
# nền tối trung tính, 3 cấp chữ, 1 màu đỏ tín hiệu cho vi phạm, chữ tiếng Việt có dấu (IBM Plex, vẽ bằng Pillow).
from functools import lru_cache

import cv2
import numpy as np
from models.ocr import read_plate_details, read_plates
from models.license_plate import model as lp_yolo_model
from models.vehicle import model as vehicle_yolo_model
from models.yolo_types import INFER_KW, as_results
from utils.labels import vehicle_label
from utils.text_render import TextLayer

# Xe có mép dưới bbox cách đáy khung hình <= số pixel này coi như đang bị cắt (biển số chưa vào khung)
BOTTOM_EDGE_PX = 3
# Mỗi xe đọc biển số tối đa 8 lần / giây: mỗi lần đọc phải chạy lại mô hình dò biển trên vùng đuôi xe (~11 ms / xe),
# trong khi các khung liền nhau gần như giống hệt nhau. Các xe được xếp lệch khung (theo ID) để tải chia đều.
# 0 = đọc mọi khung.
PLATE_READS_PER_SEC = 8

# ─────────────────────────── BẢNG MÀU (BGR) ───────────────────────────
# Cùng token với web: --bg-deep, --card, --raised, --line, --t1/--t2/--t3, --signal, --positive
C_BG     = (13, 9, 8)          # #08090d nền thanh bên
C_CARD   = (25, 20, 18)        # #121419 thẻ
C_RAISED = (36, 29, 26)        # #1a1d24 ô ảnh trống
C_LINE   = (34, 31, 29)        # đường kẻ mảnh
C_T1     = (243, 239, 237)     # #edeff3 chữ chính
C_T2     = (179, 168, 164)     # #a4a8b3 chữ phụ
C_T3     = (143, 130, 125)     # #7d828f chữ mờ, meta
C_SIGNAL = (77, 72, 229)       # #e5484d vi phạm
C_OK     = (138, 195, 76)      # #4cc38a nhận diện hợp lệ

# ─────────────────────────── NỘI DUNG HIỂN THỊ ───────────────────────────
_REASON_VI = [
    ("Di thang khi den do", "Đi thẳng khi đèn đỏ"),
    ("Re trai khi den do", "Rẽ trái khi đèn đỏ"),
    ("Re phai khi den do", "Rẽ phải khi đèn đỏ"),
    ("Qua stopline va dung", "Qua vạch dừng khi đèn đỏ"),
    ("Vuot den do", "Vượt đèn đỏ"),
]


def _reason_vi(reason):
    """Lý do vi phạm (chuỗi không dấu từ thuật toán) -> câu tiếng Việt có dấu để hiển thị."""
    r = (reason or "").strip()
    for key, vi in _REASON_VI:
        if key.lower() in r.lower():
            return vi
    return r.replace("Vi pham: ", "") or "Vi phạm"


def _vehicle_vi(cls_name):
    """Tên loại xe trên thanh bên — cùng bảng nhãn với database / báo cáo (utils/labels.py)."""
    return vehicle_label(cls_name) or "Xe"


# ─────────────────────────── HÀM VẼ ẢNH / KHUNG ───────────────────────────

def _paste_cover(canvas, img, x, y, w, h, anchor_y=0.3):
    """
    Dán ảnh LẤP ĐẦY ô (x, y, w, h), giữ tỷ lệ: phóng cho phủ kín rồi cắt phần thừa.
    anchor_y: vị trí giữ lại theo chiều dọc khi phải cắt (0 = giữ mép trên, 0.5 = giữa) —
    VD ảnh cận cảnh xe vi phạm giữ phần giữa xe (anchor_y=0.45).
    """
    ih, iw = img.shape[:2]
    if ih == 0 or iw == 0 or w <= 0 or h <= 0:
        return
    s = max(w / float(iw), h / float(ih))
    nw, nh = max(w, int(round(iw * s))), max(h, int(round(ih * s)))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    ox = (nw - w) // 2
    oy = int((nh - h) * anchor_y)
    canvas[y:y + h, x:x + w] = resized[oy:oy + h, ox:ox + w]


def _draw_rounded_rect(img, pt1, pt2, color, thickness=1, r=6, fill=None):
    """Vẽ hình chữ nhật với góc bo tròn."""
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


def _dot(canvas, x, y, color, r=3):
    cv2.circle(canvas, (x, y), r, color, -1, cv2.LINE_AA)


def make_vehicle_crop(frame, bbox, orig_frame=None, pad=0.12, min_height=240):
    """
    Ảnh cận cảnh xe + người lái (bằng chứng vượt đèn đỏ): cắt quanh khung xe, nới thêm `pad` mỗi bên,
    lấy từ khung gốc độ phân giải cao nếu có, phóng to tới chiều cao tối thiểu `min_height`.
    Trả về ảnh BGR hoặc None.
    """
    if bbox is None or frame is None:
        return None
    src = orig_frame if orig_frame is not None else frame
    h, w = frame.shape[:2]
    sh, sw = src.shape[:2]
    sx, sy = sw / float(w), sh / float(h)
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx1, cx2 = max(0, int(x1 - pad * bw)), min(w, int(x2 + pad * bw))
    cy1, cy2 = max(0, int(y1 - pad * bh)), min(h, int(y2 + pad * bh))
    if cx2 - cx1 < 4 or cy2 - cy1 < 4:
        return None
    crop = src[int(cy1 * sy):int(cy2 * sy), int(cx1 * sx):int(cx2 * sx)]
    if crop.size == 0:
        return None
    scale = max(1.0, min_height / float(crop.shape[0]))
    if scale > 1.0:
        return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return crop.copy()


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

    def add_reading(self, track_id, cls_name, crop, conf, text, frame_idx=0):
        self._best_cache.pop(track_id, None)
        if track_id not in self.tracks:
            self.tracks[track_id] = {
                "votes": {},
                "crops": {},          # {chuỗi: (crop, conf)} ảnh đẹp nhất của từng chuỗi
                "best_crop": None,    # ảnh đẹp nhất bất kể chuỗi (chỉ dùng khi chưa có chuỗi hợp lệ)
                "best_conf": 0.0,
                "cls_name": cls_name,
                "last_seen": frame_idx,
            }
        t = self.tracks[track_id]
        t["cls_name"] = cls_name
        t["last_seen"] = frame_idx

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
            candidates = [k for k in votes.keys() if len(k.replace("-", "")) >= min_len]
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


class ViolationSidebar:
    """
    Thanh bên video kết quả:
    - Đầu: tên sản phẩm + số xe đã đọc được biển / số vi phạm
    - 2 thẻ vi phạm mới nhất + 2 ô "nhận diện biển số liên tục"
    - Nhật ký: mọi biển số vi phạm, tự cuộn khi dài
    orig_frame (khung gốc, có thể 4K) dùng để cắt ảnh biển số nét; không truyền thì cắt từ khung 1280×720.
    """

    def __init__(self, sidebar_width=416, height=720, fps=30.0):
        self.sidebar_width = int(sidebar_width)
        self.height = int(height)
        self.fps = max(float(fps), 1.0)

        self.vote_tracker = PlateVoteTracker()
        self.plates_read = set()              # {track_id} đã đọc được biển số (số "xe đã quét" trên thanh bên)
        self.live_recognized_plates = []
        self.violations_history = []
        self.recorded_violation_ids = set()   # {track_id} đã ghi vi phạm
        self._all_boxes = []                  # khung mọi xe ở frame hiện tại (để xét biển thuộc xe nào)

    # ─────────────────────── CẬP NHẬT BIỂN SỐ ───────────────────────

    def update_plates(self, vehicle_boxes, plate_boxes, frame, frame_idx=0, orig_frame=None, all_vehicle_boxes=None):
        """
        Đọc biển số các xe đang xét (2 lượt: biển tìm trên cả khung + dò lại vùng đuôi xe) rồi bình chọn qua nhiều khung.
        Ảnh biển của mọi xe trong khung hình được gom lại rồi OCR một lượt (read_plates).
        all_vehicle_boxes: MỌI xe trên khung hình (kể cả xe không xét) -> biển chỉ giao cho xe khớp nhất (plate_owned_by).
        """
        if all_vehicle_boxes is not None and len(all_vehicle_boxes) > 0:
            self._all_boxes = [tuple(map(int, b.xyxy[0].tolist())) for b in all_vehicle_boxes]
        else:
            self._all_boxes = []
        if vehicle_boxes is None or len(vehicle_boxes) == 0:
            return

        h = frame.shape[0]
        src, sx_, sy_ = self._source(frame, orig_frame)
        sh_, sw_ = src.shape[:2]

        step = max(1, round(self.fps / PLATE_READS_PER_SEC)) if PLATE_READS_PER_SEC else 1
        jobs = []                            # (track_id, loại xe, ảnh biển, độ tin cậy dò biển) cần OCR ở khung này
        for v_box in vehicle_boxes:
            if v_box.id is None:
                continue
            track_id = int(v_box.id[0])
            if (frame_idx + track_id) % step:
                continue                     # lượt này chưa tới phiên xe này đọc biển (xem PLATE_READS_PER_SEC)
            vx1, vy1, vx2, vy2 = map(int, v_box.xyxy[0].tolist())
            if vy2 >= h - BOTTOM_EDGE_PX:
                # Xe chạm mép dưới khung hình: phần đuôi (biển số) đang bị cắt, thứ "giống biển số" còn
                # thấy được thường là gương / mũ / lưng người lái -> không đọc, chờ xe vào hẳn khung hình
                continue

            cls_name = vehicle_yolo_model.names.get(int(v_box.cls[0]), "xe") if v_box.cls is not None else "xe"
            vbox = (vx1, vy1, vx2, vy2)
            found_crop, found_conf = None, 0.0

            # --- LƯỢT 1: biển số tìm trên toàn frame -> chỉ nhận biển THUỘC xe này (khớp nhất trong mọi xe) ---
            if plate_boxes is not None and len(plate_boxes) > 0:
                best = None
                for p_box in plate_boxes:
                    pb = tuple(map(int, p_box.xyxy[0].tolist()))
                    fit = plate_owned_by(vbox, pb, self._all_boxes)
                    if fit is not None and (best is None or fit < best[0]):
                        best = (fit, pb, float(p_box.conf[0]))
                if best is not None:
                    _, (px1, py1, px2, py2), p_conf = best
                    pad = 4
                    cpy1, cpy2 = max(0, int((py1 - pad) * sy_)), min(sh_, int((py2 + pad) * sy_))
                    cpx1, cpx2 = max(0, int((px1 - pad) * sx_)), min(sw_, int((px2 + pad) * sx_))
                    if cpy2 > cpy1 and cpx2 > cpx1:
                        found_crop = src[cpy1:cpy2, cpx1:cpx2].copy()
                        found_conf = p_conf

            # --- LƯỢT 2: quét lại riêng vùng đuôi xe (ảnh gốc nét hơn) -> cũng chỉ nhận biển thuộc xe này ---
            crop_sub, conf_sub = self._search_rear(src, vbox, sx_, sy_, top=0.30, conf=0.14)
            if crop_sub is not None and (found_crop is None or conf_sub > found_conf):
                found_crop, found_conf = crop_sub, conf_sub

            if found_crop is not None and found_crop.size > 0:
                jobs.append((track_id, cls_name, found_crop, found_conf))

        for (track_id, cls_name, crop, det_conf), (plate_text, ocr_conf) in zip(
                jobs, read_plates([j[2] for j in jobs])):
            if plate_text:
                self.vote_tracker.add_reading(track_id=track_id, cls_name=cls_name, crop=crop,
                                              conf=max(det_conf, ocr_conf), text=plate_text, frame_idx=frame_idx)
            best_text, best_crop = self.vote_tracker.get_best(track_id)
            if best_text and best_crop is not None:
                self.plates_read.add(track_id)
                self._update_live_recognized(track_id, cls_name, best_crop, best_text, frame_idx)

    @staticmethod
    def _source(frame, orig_frame):
        """(ảnh để cắt, tỉ lệ x, tỉ lệ y so với khung 1280×720): khung gốc nếu có, không thì chính khung đó."""
        src = frame if orig_frame is None else orig_frame
        return src, src.shape[1] / float(frame.shape[1]), src.shape[0] / float(frame.shape[0])

    def forget(self, track_ids):
        """Xe đã rời khung hình lâu: bỏ ảnh / phiếu biển số khỏi bộ nhớ (video dài không bị phình RAM).
        Giữ xe vi phạm: cuối video còn dùng phiếu bầu để tính độ tin cậy biển số khi lưu."""
        for tid in track_ids:
            if tid not in self.recorded_violation_ids:
                self.vote_tracker.forget(tid)

    def _search_rear(self, src, vbox, sx, sy, top=0.30, conf=0.14, pad=4):
        """
        Chạy lại mô hình biển số trên riêng vùng đuôi xe `vbox` (toạ độ khung 1280×720) của ảnh `src`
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

    def _read_plate_now(self, v_bbox, frame, orig_frame):
        """Xe vi phạm chưa có biển số bình chọn: dò biển ở đuôi xe ngay lúc này (chỉ nhận biển THUỘC xe này) rồi OCR.
        Không thấy biển -> ("", None): hồ sơ tạm ghi ID-xxx; biển số còn được cập nhật tiếp
        (refresh_violation_plates) khi xe đi gần camera hơn. Không OCR cả đuôi xe: mô hình OCR chỉ đọc ảnh cắt sát
        biển số, đưa cả đuôi xe vào sẽ ra chuỗi rác."""
        if v_bbox is None or v_bbox[3] >= frame.shape[0] - BOTTOM_EDGE_PX:
            return "", None                  # xe chạm mép dưới: phần đuôi (biển số) đang bị cắt
        src, sx, sy = self._source(frame, orig_frame)
        crop, _ = self._search_rear(src, tuple(map(int, v_bbox)), sx, sy, top=0.35, conf=0.10)
        if crop is None:
            return "", None
        text, _ = read_plate_details(crop)
        return text or "", crop

    def refresh_violation_plates(self):
        """
        Vi phạm được ghi ngay khi kết luận — lúc đó xe có thể còn ở xa / chưa thấy rõ biển số. Mỗi frame, thay biển số của các vi phạm đã ghi bằng kết quả
        bình chọn mới nhất của xe đó (chữ + ảnh của đúng chuỗi thắng phiếu).
        Đánh dấu item["plate_updated"] = True để nơi lưu DB cập nhật lại.
        """
        for item in self.violations_history:
            best_text, best_crop = self.vote_tracker.get_best(item["track_id"])
            if not best_text or best_crop is None or len(best_text.replace("-", "")) < 2:
                continue
            if best_text != item["plate_text"] or best_crop is not item["plate_crop"]:
                item["plate_text"] = best_text
                item["plate_crop"] = best_crop
                item["plate_updated"] = True

    def _update_live_recognized(self, track_id, cls_name, crop, text, frame_idx):
        existing = next((item for item in self.live_recognized_plates if item["track_id"] == track_id), None)
        if existing:
            existing["plate_crop"] = crop
            existing["plate_text"] = text
            existing["frame_idx"] = frame_idx
            self.live_recognized_plates.remove(existing)
            self.live_recognized_plates.insert(0, existing)
        else:
            self.live_recognized_plates.insert(0, {
                "track_id": track_id,
                "cls_name": cls_name,
                "plate_crop": crop,
                "plate_text": text,
                "frame_idx": frame_idx,
            })
        if len(self.live_recognized_plates) > 20:
            self.live_recognized_plates.pop()

    def check_violations(self, violation_tracker, frame, frame_idx, orig_frame=None):
        """Ghi các xe vượt đèn đỏ mà tracker (utils/traffic_violation.py) vừa kết luận.
        Ngoài ảnh biển số, chụp thêm ảnh cận cảnh xe + người lái ngay lúc kết luận (subject_crop)."""
        for track_id, v_info in violation_tracker.vehicles.items():
            if v_info.get("status") == "VIOLATION" and track_id not in self.recorded_violation_ids:
                self.record_violation(
                    track_id, v_info.get("class_name", "xe"), v_info.get("reason", "Vuot den do"),
                    v_info.get("bbox"), frame, frame_idx, orig_frame=orig_frame,
                    subject_crop=make_vehicle_crop(frame, v_info.get("bbox"), orig_frame=orig_frame),
                )

    def record_violation(self, track_id, cls_name, reason, v_bbox, frame, frame_idx, orig_frame=None,
                         subject_crop=None):
        """
        Ghi 1 vi phạm (lấy biển số tốt nhất đã bình chọn, nếu chưa có thì dò lại trên xe) vào sidebar.
        Chống trùng theo track_id: mỗi xe chỉ ghi 1 vi phạm.
        subject_crop: ảnh cận cảnh xe + người lái -> hiện trên thẻ sidebar + lưu làm bằng chứng.
        Trả về True nếu là vi phạm mới.
        """
        if track_id in self.recorded_violation_ids:
            return False
        self.recorded_violation_ids.add(track_id)

        plate_text, plate_crop = self.vote_tracker.get_best(track_id)
        if not plate_text or plate_crop is None:
            plate_text, plate_crop = self._read_plate_now(v_bbox, frame, orig_frame)

        if not plate_text or len(plate_text.strip().replace("-", "")) < 2:
            clean_text = f"ID-{track_id:03d}"
        else:
            clean_text = plate_text.strip().upper()

        time_sec = frame_idx / self.fps
        minutes = int(time_sec // 60)
        seconds = time_sec % 60
        time_str = f"{minutes:02d}:{seconds:04.1f}s"

        self.violations_history.insert(0, {
            "track_id": track_id,
            "cls_name": cls_name,
            "plate_crop": plate_crop,
            "plate_text": clean_text,
            "time_str": time_str,
            "frame_idx": frame_idx,
            "reason": reason,
            "highlight_bbox": v_bbox,
            "subject_crop": subject_crop,
        })
        return True

    # ─────────────────────────── RENDER ───────────────────────────────

    def render(self, frame, frame_idx):
        h, w = frame.shape[:2]
        sb_w = self.sidebar_width
        total_w = w + sb_w

        canvas = np.zeros((h, total_w, 3), dtype=np.uint8)
        canvas[:, :w] = frame

        sx = w          # X bắt đầu thanh bên
        ex = total_w    # X kết thúc thanh bên

        # Nền phẳng + 1 đường kẻ mảnh ngăn cách với video
        canvas[:, sx:ex] = C_BG
        cv2.line(canvas, (sx, 0), (sx, h), C_LINE, 1)

        self._text = TextLayer()
        num_violations = len(self.violations_history)
        num_scanned = len(self.plates_read)

        self._render_header(canvas, sx, ex, num_violations, num_scanned)
        cards_bottom_y = self._render_cards(canvas, sx, ex, num_violations, h, frame_idx)
        self._render_log_panel(canvas, sx, ex, num_violations, cards_bottom_y, h, frame_idx)

        self._text.flush(canvas, sx, ex)
        return canvas

    # ─────────────────── ĐẦU THANH BÊN ───────────────────

    def _render_header(self, canvas, sx, ex, num_vio, num_scan):
        T = self._text
        hdr_h = 56

        # Biểu tượng đèn tín hiệu phẳng (giống logo web) + tên sản phẩm
        mx, my = sx + 16, 19
        _draw_rounded_rect(canvas, (mx, my), (mx + 12, my + 18), C_T1, thickness=1, r=3)
        _dot(canvas, mx + 6, my + 5, C_T1, r=2)
        _dot(canvas, mx + 6, my + 9, C_T3, r=2)
        _dot(canvas, mx + 6, my + 13, C_T3, r=2)
        T.add(sx + 38, 33, "Traffic AI", C_T1, 15, "sans-medium")

        # Số liệu bên phải: con số (mono) + nhãn mờ
        x = ex - 16
        for num, label in ((num_scan, "xe đã quét"), (num_vio, "vi phạm")):
            T.add(x, 33, label, C_T3, 12, "sans", align="right")
            x -= T.width(label, 12) + 5
            T.add(x, 33, str(num), C_T1, 13, "mono-medium", align="right")
            x -= T.width(str(num), 13, "mono-medium") + 16

        cv2.line(canvas, (sx, hdr_h), (ex, hdr_h), C_LINE, 1)

    # ─────────────────── THẺ HỒ SƠ ───────────────────

    CARD_SLOTS = 2   # số ô vi phạm cố định trên thanh bên
    LIVE_SLOTS = 2   # số ô "nhận diện biển số liên tục" cố định
    LIVE_CARD_H = 58

    def _render_cards(self, canvas, sx, ex, num_violations, h, frame_idx):
        """
        Khu vực thẻ, chiều cao cố định -> nhật ký bên dưới không xê dịch:
        1. Vi phạm: luôn đúng CARD_SLOTS (2) ô, chỉ xe VI PHẠM (ảnh biển số crop + ảnh cận cảnh + lỗi),
           mới nhất ở trên; có vi phạm mới thì thẻ cũ nhất bị đẩy ra (vẫn còn trong nhật ký); ô trống -> thẻ chờ.
           Biển số / ảnh biển tự cập nhật theo kết quả bình chọn mới nhất (refresh_violation_plates).
        2. Nhận diện biển số liên tục: LIVE_SLOTS (2) ô, 2 xe vừa đọc được biển gần nhất (mọi xe trong làn giám sát),
           cập nhật mỗi khung hình.
        Trả về y cuối cùng của khu vực thẻ.
        """
        card_y_start = 68
        margin = 12
        card_gap = 8
        log_min_h = 170
        slots = self.CARD_SLOTS
        live_block = 26 + self.LIVE_SLOTS * (self.LIVE_CARD_H + card_gap)
        available_h = h - card_y_start - log_min_h - live_block - 12
        card_h = max(84, min(100, (available_h - (slots - 1) * card_gap - 20) // slots))

        curr_y = card_y_start
        for i in range(slots):
            if i < num_violations:                         # violations_history: mới nhất ở đầu
                self._render_one_card(canvas, sx, ex, self.violations_history[i], curr_y, card_h, margin)
            else:
                self._render_standby(canvas, sx, ex, curr_y, card_h,
                                     sub="Chưa có xe vi phạm" if i == 0 else "Chờ vi phạm tiếp theo")
            curr_y += card_h + card_gap

        hidden = num_violations - slots
        if hidden > 0:
            self._text.add(sx + margin + 4, curr_y + 12, f"+{hidden} vi phạm khác trong nhật ký", C_T3, 12)
        curr_y += 20   # luôn chừa dòng này -> nhật ký không nhảy khi vi phạm thứ 3 xuất hiện

        return self._render_live_plates(canvas, sx, ex, curr_y, margin, card_gap)

    def _render_live_plates(self, canvas, sx, ex, y, margin, gap):
        """Vùng 'Nhận diện biển số': LIVE_SLOTS ô, xe vừa đọc được biển gần nhất ở trên, cập nhật liên tục."""
        T = self._text
        cv2.line(canvas, (sx, y), (ex, y), C_LINE, 1)
        _dot(canvas, sx + margin + 7, y + 15, C_OK)
        T.add(sx + margin + 16, y + 20, "Nhận diện biển số", C_T1, 13, "sans-medium")
        T.add(ex - margin - 4, y + 20, "liên tục", C_T3, 12, align="right")
        y += 30
        items = self.live_recognized_plates[:self.LIVE_SLOTS]
        for i in range(self.LIVE_SLOTS):
            x1, x2, y1, y2 = sx + margin, ex - margin, y, y + self.LIVE_CARD_H
            _draw_rounded_rect(canvas, (x1, y1), (x2, y2), C_LINE, r=8, fill=C_CARD)
            if i < len(items):
                it = items[i]
                pad = 9
                area_w, area_h = 84, self.LIVE_CARD_H - 2 * pad
                px, py = x1 + pad, y1 + pad
                crop = it.get("plate_crop")
                if crop is not None and crop.size > 0:
                    ph, pw = crop.shape[:2]
                    s = min(area_w / float(pw), area_h / float(ph))
                    iw, ih = max(1, int(round(pw * s))), max(1, int(round(ph * s)))
                    oy = py + (area_h - ih) // 2
                    try:
                        interp = cv2.INTER_AREA if iw < pw else cv2.INTER_LANCZOS4
                        canvas[oy:oy + ih, px:px + iw] = cv2.resize(crop, (iw, ih), interpolation=interp)
                    except Exception:
                        cv2.rectangle(canvas, (px, oy), (px + iw, oy + ih), C_RAISED, -1)
                    cv2.rectangle(canvas, (px, oy), (px + iw, oy + ih), C_LINE, 1)
                col_x = px + area_w + 14
                col_r = x2 - pad
                T.add(col_x, y1 + 26, T.fit(it.get("plate_text") or "—", col_r - col_x, 17, "mono-medium"),
                      C_T1, 17, "mono-medium")
                t = it.get("frame_idx", 0) / self.fps
                time_txt = f"{int(t // 60):02d}:{t % 60:04.1f}"
                meta = f"{_vehicle_vi(it.get('cls_name'))} · ID {it.get('track_id', 0)}"
                T.add(col_r, y1 + 46, time_txt, C_T3, 12, "mono", align="right")
                T.add(col_x, y1 + 46, T.fit(meta, col_r - col_x - T.width(time_txt, 12, "mono") - 10, 12), C_T3, 12)
            else:
                msg = "Đang chờ biển số"
                T.add((x1 + x2) // 2 + T.width(msg, 12) // 2, y1 + self.LIVE_CARD_H // 2 + 4, msg, C_T3, 12,
                      align="right")
            y += self.LIVE_CARD_H + gap
        return y

    def _render_standby(self, canvas, sx, ex, y_start, card_h, sub="Chưa có xe vi phạm"):
        """Thẻ chờ cho ô chưa có vi phạm."""
        x1, x2 = sx + 12, ex - 12
        _draw_rounded_rect(canvas, (x1, y_start), (x2, y_start + card_h), C_LINE, r=10, fill=C_CARD)
        cx = (x1 + x2) // 2
        mid = y_start + card_h // 2
        self._text.add(cx + self._text.width("Đang quan sát", 13, "sans-medium") // 2, mid - 2,
                       "Đang quan sát", C_T2, 13, "sans-medium", align="right")
        self._text.add(cx + self._text.width(sub, 12) // 2, mid + 18, sub, C_T3, 12, align="right")

    def _render_one_card(self, canvas, sx, ex, item, cy1, card_h, margin):
        """Một thẻ vi phạm: ảnh cận cảnh xe + ảnh biển số + lỗi, biển số, loại xe, thời điểm."""
        T = self._text
        cx1, cx2 = sx + margin, ex - margin
        cy2 = cy1 + card_h
        pad = 12
        top = cy1 + pad
        content_h = card_h - 2 * pad

        _draw_rounded_rect(canvas, (cx1, cy1), (cx2, cy2), C_LINE, r=10, fill=C_CARD)

        x = cx1 + pad

        # Ảnh cận cảnh: xe + người lái vượt đèn đỏ (giữ giữa xe)
        subject = item.get("subject_crop")
        has_subject = subject is not None and subject.size > 0
        if has_subject:
            sub_w = 64
            _paste_cover(canvas, subject, x, top, sub_w, content_h, anchor_y=0.45)
            cv2.rectangle(canvas, (x, top), (x + sub_w, top + content_h), C_LINE, 1)
            x += sub_w + 8

        # Ảnh biển số: giữ đúng tỷ lệ, khung ôm sát ảnh
        area_w, area_h = (76 if has_subject else 88), min(52, content_h)
        plate_crop = item.get("plate_crop")
        if plate_crop is not None and plate_crop.size > 0:
            ph, pw = plate_crop.shape[:2]
            s = min(area_w / float(pw), area_h / float(ph))
            iw, ih = max(1, int(round(pw * s))), max(1, int(round(ph * s)))
            try:
                interp = cv2.INTER_AREA if iw < pw else cv2.INTER_LANCZOS4
                canvas[top:top + ih, x:x + iw] = cv2.resize(plate_crop, (iw, ih), interpolation=interp)
            except Exception:
                cv2.rectangle(canvas, (x, top), (x + iw, top + ih), C_RAISED, -1)
            cv2.rectangle(canvas, (x, top), (x + iw, top + ih), C_LINE, 1)
        else:
            cv2.rectangle(canvas, (x, top), (x + area_w, top + area_h), C_RAISED, -1)
            T.add(x + 10, top + area_h // 2 + 4, "Chưa có ảnh", C_T3, 11)

        # Cột chữ (vị trí cố định để các thẻ thẳng hàng)
        col_x = x + area_w + 16
        col_r = cx2 - pad
        col_w = col_r - col_x

        # Dòng 1: chấm đỏ + lỗi vi phạm (cả chiều rộng cột)
        time_txt = (item.get("time_str") or "").rstrip("s")
        _dot(canvas, col_x + 3, top + 8, C_SIGNAL)
        T.add(col_x + 12, top + 12, T.fit(_reason_vi(item.get("reason")), col_w - 12, 13, "sans-medium"),
              C_T1, 13, "sans-medium")

        # Dòng 2: biển số
        plate_txt = item.get("plate_text") or "—"
        T.add(col_x, top + 38, T.fit(plate_txt, col_w, 20, "mono-medium"), C_T1, 20, "mono-medium")

        # Dòng 3: loại xe · mã theo dõi, thời điểm bên phải
        meta = f"{_vehicle_vi(item.get('cls_name'))} · ID {item.get('track_id', 0)}"
        time_w = T.width(time_txt, 12, "mono")
        T.add(col_r, top + 58, time_txt, C_T3, 12, "mono", align="right")
        T.add(col_x, top + 58, T.fit(meta, col_w - time_w - 12, 12), C_T3, 12)

    # ─────────────────── NHẬT KÝ VI PHẠM ───────────────────

    def _render_log_panel(self, canvas, sx, ex, num_vio, top_y, h, frame_idx):
        """
        Bảng tất cả biển số vi phạm, mới nhất ở trên.
        Số hàng tự tính theo chỗ còn lại; danh sách dài hơn thì tự cuộn chậm theo thời gian.
        """
        T = self._text
        x1, x2 = sx + 16, ex - 16
        y1 = top_y + 12
        y2 = h - 12
        if y2 - y1 < 72:
            return

        cv2.line(canvas, (sx, y1 - 4), (ex, y1 - 4), C_LINE, 1)

        # Tiêu đề
        T.add(x1, y1 + 18, "Nhật ký vi phạm", C_T1, 13, "sans-medium")

        # Cột
        col_y = y1 + 44
        cols = (x1, x1 + 30, x1 + 172)
        T.add(cols[0], col_y, "#", C_T3, 12)
        T.add(cols[1], col_y, "Biển số", C_T3, 12)
        T.add(cols[2], col_y, "Loại xe", C_T3, 12)
        T.add(x2, col_y, "Thời điểm", C_T3, 12, align="right")
        cv2.line(canvas, (x1, col_y + 8), (x2, col_y + 8), C_LINE, 1)

        total = len(self.violations_history)
        if not total:
            T.add(x2, y1 + 18, "0 hồ sơ", C_T3, 12, align="right")
            T.add(x1, col_y + 34, "Chưa có vi phạm nào", C_T3, 12)
            return

        row_h = 24
        first_base = col_y + 8 + 17
        max_rows = max(1, (y2 - (col_y + 8)) // row_h)

        # Tự cuộn 1 hàng mỗi 90 khung hình khi danh sách dài hơn số hàng hiển thị
        if total > max_rows:
            offset = min((frame_idx // 90) % total, total - max_rows)
            T.add(x2, y1 + 18, f"{offset + 1}–{min(offset + max_rows, total)} / {total}", C_T3, 12, "mono", align="right")
        else:
            offset = 0
            T.add(x2, y1 + 18, f"{total} hồ sơ", C_T3, 12, align="right")

        for i, item in enumerate(self.violations_history[offset: offset + max_rows]):
            stt = total - (offset + i)          # mới nhất = số lớn nhất
            base = first_base + i * row_h
            newest = stt == total
            T.add(cols[0], base, f"{stt:02d}", C_T3, 12, "mono")
            if newest:
                _dot(canvas, cols[1] - 9, base - 4, C_SIGNAL)
            T.add(cols[1], base, T.fit(item.get("plate_text") or "—", cols[2] - cols[1] - 8, 13, "mono-medium"),
                  C_T1, 13, "mono-medium")
            T.add(cols[2], base, _vehicle_vi(item.get("cls_name")), C_T2, 12)
            T.add(x2, base, (item.get("time_str") or "").rstrip("s"), C_T2, 12, "mono", align="right")
            if i < max_rows - 1:
                cv2.line(canvas, (x1, base + 7), (x2, base + 7), C_LINE, 1)

        # Thanh cuộn mảnh khi danh sách bị cắt
        if total > max_rows:
            sb_x = ex - 6
            sb_y1, sb_y2 = col_y + 12, y2
            thumb_h = max(12, int((sb_y2 - sb_y1) * max_rows / total))
            thumb_top = sb_y1 + int((sb_y2 - sb_y1) * offset / total)
            cv2.line(canvas, (sb_x, thumb_top), (sb_x, min(thumb_top + thumb_h, sb_y2)), C_T3, 2)
