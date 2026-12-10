# utils/violation_sidebar.py
# Thanh bên của video kết quả + danh sách hồ sơ vi phạm của lần phân tích:
#   - check_violations: ghi xe mà tracker (utils/traffic_violation.py) vừa kết luận vi phạm, kèm biển số đã bình chọn
#     (utils/plate_reader.py) và ảnh cận cảnh xe
#   - render: vẽ thanh bên (thẻ vi phạm mới nhất, biển số vừa đọc, nhật ký vi phạm)
# Thiết kế đồng bộ với giao diện web (theo skill unslop của Damir Sokolovsky, @heydamir, CC BY 4.0):
# nền tối trung tính, 3 cấp chữ, 1 màu đỏ tín hiệu cho vi phạm, chữ tiếng Việt có dấu (IBM Plex, vẽ bằng Pillow).
import cv2
import numpy as np

from utils.draw_style import C_BG, C_CARD, C_LINE, C_OK, C_RAISED, C_SIGNAL, C_T1, C_T2, C_T3, dot, rounded_rect
from utils.labels import vehicle_label
from utils.text_render import TextLayer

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


class ViolationSidebar:
    """
    Thanh bên video kết quả:
    - Đầu: tên sản phẩm + số xe đã đọc được biển / số vi phạm
    - 2 thẻ vi phạm mới nhất + 2 ô "nhận diện biển số liên tục"
    - Nhật ký: mọi biển số vi phạm, tự cuộn khi dài
    plates: PlateReader (utils/plate_reader.py) — biển số đã bình chọn của từng xe.
    """

    def __init__(self, plates, sidebar_width=416, height=720, fps=30.0):
        self.plates = plates
        self.sidebar_width = int(sidebar_width)
        self.height = int(height)
        self.fps = max(float(fps), 1.0)
        self.violations_history = []          # hồ sơ vi phạm, mới nhất ở đầu
        self.recorded_violation_ids = set()   # {track_id} đã ghi vi phạm
        # Xe đã qua vạch, chưa kết luận: (khung, ảnh 720p sạch) lần CUỐI còn thấy xe. Các xe thấy ở cùng khung dùng
        # chung 1 ảnh; bỏ khi xe đã kết luận / mất dấu hẳn -> chỉ giữ vài ảnh.
        self._last_view = {}

    # ─────────────────────── HỒ SƠ VI PHẠM ───────────────────────

    def refresh_violation_plates(self):
        """
        Vi phạm được ghi ngay khi kết luận — lúc đó xe có thể còn ở xa / chưa thấy rõ biển số. Mỗi frame, thay biển số của các vi phạm đã ghi bằng kết quả
        bình chọn mới nhất của xe đó (chữ + ảnh của đúng chuỗi thắng phiếu).
        Đánh dấu item["plate_updated"] = True để nơi lưu DB cập nhật lại.
        """
        for item in self.violations_history:
            best_text, best_crop = self.plates.best(item["track_id"])
            if not best_text or best_crop is None or len(best_text.replace("-", "")) < 2:
                continue
            if best_text != item["plate_text"] or best_crop is not item["plate_crop"]:
                item["plate_text"] = best_text
                item["plate_crop"] = best_crop
                item["plate_updated"] = True

    def check_violations(self, violation_tracker, frame, frame_idx, orig_frame=None):
        """Ghi các xe vượt đèn đỏ mà tracker (utils/traffic_violation.py) vừa kết luận.
        Ngoài ảnh biển số, chụp thêm ảnh cận cảnh xe + người lái ngay lúc kết luận (subject_crop).
        Vi phạm kết luận SAU khi xe đã khuất (mất dấu sát vùng rẽ, xem TrafficViolationTracker._mark_lost): khung hiện
        tại không còn xe -> ảnh bằng chứng, cận cảnh và mốc thời gian lấy từ khung cuối còn thấy xe (_last_view).
        `frame` phải là khung SẠCH (chưa vẽ vùng / khung xe)."""
        snapshot = None
        vehicles = violation_tracker.vehicles
        for track_id, v_info in vehicles.items():
            status, seen_now = v_info.get("status"), v_info.get("last_frame") == frame_idx
            if status == "OBSERVING" and seen_now:
                if snapshot is None:
                    snapshot = (frame_idx, frame.copy())       # sau bước này khung còn bị vẽ đè vùng / HUD
                self._last_view[track_id] = snapshot
            elif status == "VIOLATION" and track_id not in self.recorded_violation_ids:
                cls_name, reason, bbox = v_info.get("class_name", "xe"), v_info.get("reason", "Vuot den do"), v_info.get("bbox")
                view = None if seen_now else self._last_view.get(track_id)
                if view is None:
                    self.record_violation(track_id, cls_name, reason, bbox, frame, frame_idx, orig_frame=orig_frame,
                                          subject_crop=make_vehicle_crop(frame, bbox, orig_frame=orig_frame))
                else:
                    seen_idx, seen_frame = view
                    self.record_violation(track_id, cls_name, reason, bbox, seen_frame, seen_idx,
                                          subject_crop=make_vehicle_crop(seen_frame, bbox), evidence_frame=seen_frame)
        for track_id in [t for t, _ in self._last_view.items()
                         if (v := vehicles.get(t)) is None or v.get("status") != "OBSERVING" or v.get("lost")]:
            del self._last_view[track_id]

    def record_violation(self, track_id, cls_name, reason, v_bbox, frame, frame_idx, orig_frame=None,
                         subject_crop=None, evidence_frame=None):
        """
        Ghi 1 vi phạm (lấy biển số tốt nhất đã bình chọn, nếu chưa có thì dò lại trên xe) vào sidebar.
        Chống trùng theo track_id: mỗi xe chỉ ghi 1 vi phạm.
        subject_crop: ảnh cận cảnh xe + người lái -> hiện trên thẻ sidebar + lưu làm bằng chứng.
        evidence_frame: ảnh bằng chứng riêng của vi phạm này (khung cuối còn thấy xe), None = dùng khung hiện tại.
        Trả về True nếu là vi phạm mới.
        """
        if track_id in self.recorded_violation_ids:
            return False
        self.recorded_violation_ids.add(track_id)

        plate_text, plate_crop = self.plates.best(track_id)
        if not plate_text or plate_crop is None:
            plate_text, plate_crop = self.plates.read_now(v_bbox, frame, orig_frame)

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
            "evidence_frame": evidence_frame,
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
        num_scanned = len(self.plates.plates_read)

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
        rounded_rect(canvas, (mx, my), (mx + 12, my + 18), C_T1, thickness=1, r=3)
        dot(canvas, mx + 6, my + 5, C_T1, r=2)
        dot(canvas, mx + 6, my + 9, C_T3, r=2)
        dot(canvas, mx + 6, my + 13, C_T3, r=2)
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
        dot(canvas, sx + margin + 7, y + 15, C_OK)
        T.add(sx + margin + 16, y + 20, "Nhận diện biển số", C_T1, 13, "sans-medium")
        T.add(ex - margin - 4, y + 20, "liên tục", C_T3, 12, align="right")
        y += 30
        items = self.plates.recent[:self.LIVE_SLOTS]
        for i in range(self.LIVE_SLOTS):
            x1, x2, y1, y2 = sx + margin, ex - margin, y, y + self.LIVE_CARD_H
            rounded_rect(canvas, (x1, y1), (x2, y2), C_LINE, r=8, fill=C_CARD)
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
        rounded_rect(canvas, (x1, y_start), (x2, y_start + card_h), C_LINE, r=10, fill=C_CARD)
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

        rounded_rect(canvas, (cx1, cy1), (cx2, cy2), C_LINE, r=10, fill=C_CARD)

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
        dot(canvas, col_x + 3, top + 8, C_SIGNAL)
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
                dot(canvas, cols[1] - 9, base - 4, C_SIGNAL)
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
