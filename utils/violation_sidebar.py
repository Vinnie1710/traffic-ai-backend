# utils/violation_sidebar.py
# Thanh bên của video kết quả: hồ sơ vi phạm mới nhất + nhật ký biển số.
# Thiết kế đồng bộ với giao diện web (theo skill unslop của Damir Sokolovsky, @heydamir, CC BY 4.0):
# nền tối trung tính, 3 cấp chữ, 1 màu đỏ tín hiệu cho vi phạm, chữ tiếng Việt có dấu (IBM Plex, vẽ bằng Pillow).
import cv2
import numpy as np
from models.ocr import read_plate_details
from models.license_plate import model as lp_yolo_model
from models.vehicle import model as vehicle_yolo_model
from models.yolo_types import INFER_KW, as_results
from utils.labels import vehicle_label
from utils.text_render import TextLayer

# Xe có mép dưới bbox cách đáy khung hình <= số pixel này coi như đang bị cắt (biển số chưa vào khung)
BOTTOM_EDGE_PX = 3

# ─────────────────────────── BẢNG MÀU (BGR) ───────────────────────────
# Cùng token với web: --bg-deep, --card, --raised, --line, --t1/--t2/--t3, --signal, --positive
C_BG     = (13, 9, 8)          # #08090d nền thanh bên
C_CARD   = (25, 20, 18)        # #121419 thẻ
C_RAISED = (36, 29, 26)        # #1a1d24 ô ảnh trống
C_LINE   = (34, 31, 29)        # đường kẻ mảnh
C_T1     = (243, 239, 237)     # #edeff3 chữ chính
C_T2     = (179, 168, 164)     # #a4a8b3 chữ phụ
C_T3     = (143, 130, 125)     # #7d828f chữ mờ, meta
C_SIGNAL = (77, 72, 229)       # #e5484d vi phạm / vạch dừng
C_OK     = (138, 195, 76)      # #4cc38a nhận diện hợp lệ

# ─────────────────────────── NỘI DUNG HIỂN THỊ ───────────────────────────
_REASON_VI = [
    ("Khong doi mu bao hiem", "Không đội mũ bảo hiểm"),
    ("Di thang / re trai khi den do", "Đi thẳng hoặc rẽ trái khi đèn đỏ"),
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

def _paste_fit(canvas, img, x, y, w, h, bg=C_RAISED):
    """Dán ảnh vào ô (x, y, w, h) giữ nguyên tỷ lệ, phần thừa tô màu nền (không méo hình)."""
    cv2.rectangle(canvas, (x, y), (x + w, y + h), bg, -1)
    ih, iw = img.shape[:2]
    if ih == 0 or iw == 0:
        return
    s = min(w / float(iw), h / float(ih))
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    ox, oy = x + (w - nw) // 2, y + (h - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = resized


def _paste_cover(canvas, img, x, y, w, h, anchor_y=0.3):
    """
    Dán ảnh LẤP ĐẦY ô (x, y, w, h), giữ tỷ lệ: phóng cho phủ kín rồi cắt phần thừa.
    anchor_y: vị trí giữ lại theo chiều dọc khi phải cắt (0 = giữ mép trên, 0.5 = giữa) —
    ảnh cận cảnh người vi phạm có phần đầu ở phía trên nên giữ lệch lên trên.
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
    Theo dõi và biểu quyết biển số xe qua nhiều frame theo thuật toán từ nd_bien.py:
    - Lưu trữ lịch sử đọc OCR của từng xe (votes).
    - Biểu quyết chọn chuỗi ký tự xuất hiện nhiều nhất và có độ tin cậy cao nhất.
    - Lưu ảnh crop đẹp nhất (lớn, tin cậy cao) THEO TỪNG CHUỖI đọc được -> ảnh trả về luôn là ảnh
      của đúng chuỗi thắng phiếu (không ghép chữ của lần đọc này với ảnh của lần đọc khác).
    """

    def __init__(self):
        self.tracks = {}

    def add_reading(self, track_id, cls_name, crop, conf, text, frame_idx=0):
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

    def transfer(self, old_id, new_id):
        """Cùng một xe đổi ID: gộp phiếu + ảnh biển của ID cũ vào ID mới."""
        old = self.tracks.pop(old_id, None)
        if old is None:
            return
        new = self.tracks.get(new_id)
        if new is None:
            self.tracks[new_id] = old
            return
        for text, confs in old["votes"].items():
            new["votes"].setdefault(text, []).extend(confs)
        for text, (crop, conf) in old["crops"].items():
            prev_crop, prev_conf = new["crops"].get(text, (None, 0.0))
            if self._better(crop, conf, prev_crop, prev_conf):
                new["crops"][text] = (crop, conf)
        if old["best_crop"] is not None and self._better(old["best_crop"], old["best_conf"], new["best_crop"], new["best_conf"]):
            new["best_crop"], new["best_conf"] = old["best_crop"], old["best_conf"]

    @staticmethod
    def _better(crop, conf, prev_crop, prev_conf):
        """Ảnh mới tốt hơn nếu lớn hơn rõ rệt, hoặc gần bằng nhưng tin cậy cao hơn."""
        if prev_crop is None:
            return True
        area = crop.shape[0] * crop.shape[1]
        prev_area = prev_crop.shape[0] * prev_crop.shape[1]
        return area > prev_area * 1.05 or (area >= prev_area * 0.85 and conf > prev_conf)

    def get_best(self, track_id):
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
    Thanh giám sát Traffic AI Command Center:
    - Header: logo + chỉ số thống kê realtime
    - Card khu vực trên: xe vi phạm (đỏ neon) + xe đang nhận diện (xanh)
    - Log panel dưới: danh sách đầy đủ biển số vi phạm
    - Footer: timestamp + chế độ hệ thống
    """

    def __init__(self, sidebar_width=416, height=720, fps=30.0, max_cards=4):
        self.sidebar_width = int(sidebar_width)
        self.height = int(height)
        self.fps = max(float(fps), 1.0)
        self.max_cards = int(max_cards)

        self.vote_tracker = PlateVoteTracker()
        self.vehicle_plates = {}
        self.live_recognized_plates = []
        self.violations_history = []
        self.recorded_violation_ids = set()   # {(track_id, kind)}
        self._all_boxes = []                  # khung mọi xe ở frame hiện tại (để xét biển thuộc xe nào)

    # ─────────────────────── CẬP NHẬT BIỂN SỐ ───────────────────────

    def update_plates(self, vehicle_boxes, plate_boxes, frame, frame_idx=0, orig_frame=None, all_vehicle_boxes=None):
        """
        Nhận diện biển số 2 lượt kết hợp phóng to và biểu quyết theo nd_bien.py.
        Hỗ trợ trích xuất crop trực tiếp từ orig_frame (4K) để đạt độ nét tối đa.
        all_vehicle_boxes: MỌI xe trên khung hình (kể cả xe không xét) -> biển chỉ giao cho xe khớp nhất (plate_owned_by).
        """
        if all_vehicle_boxes is not None and len(all_vehicle_boxes) > 0:
            self._all_boxes = [tuple(map(int, b.xyxy[0].tolist())) for b in all_vehicle_boxes]
        else:
            self._all_boxes = []
        if vehicle_boxes is None or len(vehicle_boxes) == 0:
            return

        h, w = frame.shape[:2]
        h_orig, w_orig = (orig_frame.shape[:2]) if orig_frame is not None else (h, w)
        scale_x = w_orig / float(w)
        scale_y = h_orig / float(h)

        for v_box in vehicle_boxes:
            if v_box.id is None:
                continue
            track_id = int(v_box.id[0])
            vx1, vy1, vx2, vy2 = map(int, v_box.xyxy[0].tolist())
            if vy2 >= h - BOTTOM_EDGE_PX:
                # Xe chạm mép dưới khung hình: phần đuôi (biển số) đang bị cắt, thứ "giống biển số" còn
                # thấy được thường là gương / mũ / lưng người lái -> không đọc, chờ xe vào hẳn khung hình
                continue
            car_w = vx2 - vx1
            car_h = vy2 - vy1

            cls_name = "xe"
            if v_box.cls is not None:
                cls_id = int(v_box.cls[0])
                cls_name = vehicle_yolo_model.names.get(cls_id, "xe")

            found_crop = None
            found_conf = 0.0

            vbox = (vx1, vy1, vx2, vy2)
            src = orig_frame if orig_frame is not None else frame
            sx_, sy_ = (scale_x, scale_y) if orig_frame is not None else (1.0, 1.0)
            sh_, sw_ = src.shape[:2]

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
            crop_sub, conf_sub = self._search_rear(src, vbox, sx_, sy_, top=0.30, conf=0.14,
                                                   upscale=1.0 if orig_frame is not None else 2.5)
            if crop_sub is not None and (found_crop is None or conf_sub > found_conf):
                found_crop, found_conf = crop_sub, conf_sub

            if found_crop is not None and found_crop.size > 0:
                plate_text, ocr_conf, _ = read_plate_details(found_crop, conf_thresh=0.10)
                if plate_text:
                    self.vote_tracker.add_reading(
                        track_id=track_id,
                        cls_name=cls_name,
                        crop=found_crop,
                        conf=max(found_conf, ocr_conf),
                        text=plate_text,
                        frame_idx=frame_idx,
                    )

                best_text, best_crop = self.vote_tracker.get_best(track_id)
                if best_text and best_crop is not None:
                    p_area = best_crop.shape[0] * best_crop.shape[1]
                    self.vehicle_plates[track_id] = (
                        best_crop,
                        found_conf,
                        (vx1, vy1, vx2, vy2),
                        p_area,
                        best_text,
                    )
                    self._update_live_recognized(track_id, cls_name, best_crop, best_text, frame_idx)

    def _search_rear(self, src, vbox, sx, sy, top=0.30, conf=0.14, upscale=1.0, pad=4):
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
            inp = sub if upscale == 1.0 else cv2.resize(sub, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_LINEAR)
            res = as_results(lp_yolo_model.predict(inp, conf=conf, verbose=False, **INFER_KW))
            boxes = res[0].boxes if res else None
        except Exception:
            return None, 0.0
        if boxes is None or len(boxes) == 0:
            return None, 0.0
        best = None
        for b in boxes:
            bx1, by1, bx2, by2 = (float(v) / upscale for v in b.xyxy[0].tolist())
            # toạ độ biển trên khung 1280×720 để so với khung các xe
            fb = ((bx1 + sub_x0) / sx, (by1 + sub_y0) / sy, (bx2 + sub_x0) / sx, (by2 + sub_y0) / sy)
            fit = plate_owned_by(vbox, fb, self._all_boxes)
            if fit is not None and (best is None or fit < best[0]):
                best = (fit, (bx1, by1, bx2, by2), float(b.conf[0]))
        if best is None:
            return None, 0.0
        _, (bx1, by1, bx2, by2), c = best
        p = pad if upscale == 1.0 else max(1, pad // 2)
        bx1, by1 = max(0, int(bx1) - p), max(0, int(by1) - p)
        bx2, by2 = min(sub.shape[1], int(bx2) + p), min(sub.shape[0], int(by2) + p)
        if bx2 <= bx1 or by2 <= by1:
            return None, 0.0
        return sub[by1:by2, bx1:bx2].copy(), c

    def relink_plates(self, old_tid, new_tid):
        """Xe đang theo dõi quỹ đạo đổi ID (bị che rồi hiện lại): chuyển phiếu biển số sang ID mới."""
        self.vote_tracker.transfer(old_tid, new_tid)
        if old_tid in self.vehicle_plates and new_tid not in self.vehicle_plates:
            self.vehicle_plates[new_tid] = self.vehicle_plates.pop(old_tid)

    def relink_violation(self, old_tid, new_tid, kind):
        """
        Cùng một xe bị đổi mã ID (ByteTrack mất dấu rồi gán ID mới): chuyển vi phạm đã ghi của ID cũ sang ID mới
        -> biển số / ảnh biển tiếp tục cập nhật theo bình chọn của ID mới, và không ghi trùng vi phạm.
        """
        self.recorded_violation_ids.add((new_tid, kind))
        for item in self.violations_history:
            if item["track_id"] == old_tid and item.get("kind") == kind:
                item["track_id"] = new_tid
                item["plate_updated"] = True

    def refresh_violation_plates(self):
        """
        Vi phạm được ghi ngay khi kết luận — lúc đó xe có thể còn ở xa / chưa thấy biển số (hay gặp với lỗi
        không đội mũ: thấy đầu trước khi thấy biển). Mỗi frame, thay biển số của các vi phạm đã ghi bằng kết quả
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
        """Ghi các xe vượt đèn đỏ mà thuật toán quỹ đạo vừa kết luận.
        Ngoài ảnh biển số, chụp thêm ảnh cận cảnh xe + người lái ngay lúc kết luận (subject_crop)."""
        for track_id, v_info in violation_tracker.vehicles.items():
            if v_info.get("status") == "VIOLATION" and (track_id, "RED_LIGHT") not in self.recorded_violation_ids:
                self.record_violation(
                    track_id, v_info.get("class_name", "xe"), v_info.get("reason", "Vuot den do"),
                    v_info.get("bbox"), frame, frame_idx, orig_frame=orig_frame, kind="RED_LIGHT",
                    subject_crop=make_vehicle_crop(frame, v_info.get("bbox"), orig_frame=orig_frame),
                )

    def record_violation(self, track_id, cls_name, reason, v_bbox, frame, frame_idx, orig_frame=None, kind="RED_LIGHT",
                         subject_crop=None):
        """
        Ghi 1 vi phạm (lấy biển số tốt nhất đã bình chọn, nếu chưa có thì dò lại trên xe) vào sidebar.
        Chống trùng theo (track_id, kind): một xe có thể vừa vượt đèn đỏ vừa không đội mũ bảo hiểm.
        subject_crop: ảnh cận cảnh người vi phạm (lỗi mũ) -> hiện trên thẻ sidebar + lưu làm bằng chứng.
        Trả về True nếu là vi phạm mới.
        """
        key = (track_id, kind)
        if key in self.recorded_violation_ids:
            return False
        self.recorded_violation_ids.add(key)

        h, w = frame.shape[:2]
        h_orig, w_orig = (orig_frame.shape[:2]) if orig_frame is not None else (h, w)
        scale_x = w_orig / float(w)
        scale_y = h_orig / float(h)

        plate_crop = None
        plate_text = ""

        best_text, best_crop = self.vote_tracker.get_best(track_id)
        if best_text and best_crop is not None:
            plate_text = best_text
            plate_crop = best_crop
        elif track_id in self.vehicle_plates:
            plate_crop = self.vehicle_plates[track_id][0]
            plate_text = self.vehicle_plates[track_id][4]

        if plate_crop is None and v_bbox is not None and v_bbox[3] < h - BOTTOM_EDGE_PX:
            bx1, by1, bx2, by2 = v_bbox
            if orig_frame is not None:
                sub_y1 = max(0, int((by1 + 0.35 * (by2 - by1)) * scale_y))
                sub_y2 = min(h_orig, int(by2 * scale_y))
                sub_x1 = max(0, int(bx1 * scale_x))
                sub_x2 = min(w_orig, int(bx2 * scale_x))
                source_img = orig_frame
            else:
                sub_y1 = max(0, int(by1 + 0.35 * (by2 - by1)))
                sub_y2 = min(h, by2)
                sub_x1 = max(0, bx1)
                sub_x2 = min(w, bx2)
                source_img = frame

            if sub_y2 > sub_y1 and sub_x2 > sub_x1:
                sub_car = source_img[sub_y1:sub_y2, sub_x1:sub_x2]
                # Chỉ nhận biển THUỘC xe này (vùng đuôi xe có thể dính biển của xe sát bên)
                sx_, sy_ = (scale_x, scale_y) if orig_frame is not None else (1.0, 1.0)
                plate_crop, _ = self._search_rear(source_img, tuple(map(int, v_bbox)), sx_, sy_, top=0.35, conf=0.10)
                if plate_crop is None:
                    plate_crop = sub_car.copy()

            if plate_crop is not None and plate_crop.size > 0:
                ptxt, _, _ = read_plate_details(plate_crop, conf_thresh=0.10)
                plate_text = ptxt or ""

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
            "is_violation": True,
            "kind": kind,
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
        num_scanned = len(self.vehicle_plates)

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
            if i < num_violations:
                item = self.violations_history[i].copy()   # violations_history: mới nhất ở đầu
                item["is_violation"] = True
                self._render_one_card(canvas, sx, ex, item, curr_y, card_h, margin, frame_idx)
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

    def _render_one_card(self, canvas, sx, ex, item, cy1, card_h, margin, frame_idx):
        """Một thẻ: ảnh người vi phạm (lỗi mũ) + ảnh biển số + lỗi, biển số, loại xe, thời điểm."""
        T = self._text
        is_vio = item.get("is_violation", False)
        cx1, cx2 = sx + margin, ex - margin
        cy2 = cy1 + card_h
        pad = 12
        top = cy1 + pad
        content_h = card_h - 2 * pad

        _draw_rounded_rect(canvas, (cx1, cy1), (cx2, cy2), C_LINE, r=10, fill=C_CARD)

        x = cx1 + pad

        # Ảnh cận cảnh: người không đội mũ (giữ phần đầu) hoặc xe + người lái vượt đèn đỏ (giữ giữa xe)
        subject = item.get("subject_crop")
        has_subject = is_vio and subject is not None and subject.size > 0
        if has_subject:
            sub_w = 64
            anchor = 0.25 if item.get("kind") == "NO_HELMET" else 0.45
            _paste_cover(canvas, subject, x, top, sub_w, content_h, anchor_y=anchor)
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

        # Dòng 1: chấm trạng thái + lỗi vi phạm (cả chiều rộng cột)
        if is_vio:
            status_col, status_txt = C_SIGNAL, _reason_vi(item.get("reason"))
            time_txt = (item.get("time_str") or "").rstrip("s")
        else:
            status_col, status_txt = C_OK, "Đã nhận diện"
            t = item.get("frame_idx", 0) / self.fps
            time_txt = f"{int(t // 60):02d}:{t % 60:04.1f}"
        _dot(canvas, col_x + 3, top + 8, status_col)
        T.add(col_x + 12, top + 12, T.fit(status_txt, col_w - 12, 13, "sans-medium"),
              C_T1 if is_vio else C_T2, 13, "sans-medium")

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
            T.add(x1, y1 + 18, "", C_T3)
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
