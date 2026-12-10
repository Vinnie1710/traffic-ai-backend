# utils/pipeline.py
# Pipeline phân tích 1 khung hình — DÙNG CHUNG cho:
#   - main.py           (chạy dòng lệnh, ghi output.mp4 + in bảng tổng kết)
#   - api/analyze.py    (phân tích từ giao diện web, lưu vi phạm vào database)
# => Thêm / sửa tính năng nhận diện chỉ cần sửa 1 chỗ, hai luồng luôn cho kết quả giống nhau.
#
# Mỗi khung hình: chuẩn hoá 1280x720 + tăng nét -> 3 mô hình YOLO (phương tiện, biển số, đèn giao thông)
# -> xe rời làn chờ (= qua vạch) vào vùng ra nào (vượt đèn đỏ) -> biển số -> vẽ khung + HUD -> ghép sidebar.
# Giải mã + chuẩn hoá khung chạy ở luồng nền (FramePrefetcher), song song với mô hình AI ở luồng chính.
# Các vùng (làn chờ, rẽ trái / đi thẳng / rẽ phải) vẽ cho từng video ở trang Phân tích video.
import queue
import threading
from dataclasses import dataclass, field

import cv2

from models.weights import (
    LICENSE_PLATE_WEIGHTS, OCR_WEIGHTS, TRAFFIC_LIGHT_WEIGHTS, VEHICLE_WEIGHTS,
)
from utils.draw_detections import draw_detections
from utils.frame_enhance import enhance_frame
from utils.traffic_violation import parse_traffic_lights

# Mô hình phát hiện chạy trên mỗi khung hình: key -> (tên hiển thị, đường dẫn file weights, module)
# Đường dẫn lấy từ models/weights.py — đúng file mà các module models/*.py thực sự nạp.
MODEL_INFO = {
    "Vehicle": ("Vehicle Detector + ByteTrack", VEHICLE_WEIGHTS, "models.vehicle"),
    "Traffic Light": ("Traffic Light Detector", TRAFFIC_LIGHT_WEIGHTS, "models.traffic_light"),
    "License Plate": ("License Plate Detector", LICENSE_PLATE_WEIGHTS, "models.license_plate"),
}
# OCR biển số (fast-plate-ocr): chạy trên ảnh cắt biển số (không có thống kê theo khung hình)
OCR_INFO = ("Plate OCR (fast-plate-ocr)", OCR_WEIGHTS, "models.ocr")

PROCESS_SIZE = (1280, 720)     # xử lý ở 1280x720: nhanh hơn ~5 lần so với 4K, ngưỡng thuật toán ổn định
# Giải mã video bằng 2 luồng. Mặc định FFmpeg dùng số luồng = số nhân CPU, mỗi luồng giữ bộ đệm khung riêng:
# video 4K H.265 (HEVC) tốn ~700 MB; máy thiếu bộ nhớ thì OpenCV trả "hết video" ngay khung đầu mà KHÔNG báo lỗi.
# 2 luồng: ~170 MB, vẫn đủ nhanh vì mô hình AI mới là phần chậm nhất.
VIDEO_DECODE_THREADS = 2
SIDEBAR_WIDTH = 416            # 1280 + 416 = 1696 chia hết cho 16 -> nén video không lỗi macroblock
# Video nhiều khung/giây (VD 50 / 60 fps) chỉ xử lý 1 trong mỗi `stride` khung -> còn ~25 khung/giây như camera giao
# thông thường. Các ngưỡng của luật vượt đèn tính theo GIÂY nên không đổi; video kết quả cũng ~25 khung/giây.
TARGET_PROCESS_FPS = 25
# Mô hình đèn giao thông được BỎ QUA ở khung kế tiếp khi kết quả vừa chạy trùng khớp trạng thái đèn ổn định (không
# có dấu hiệu đổi màu): khung bỏ qua dùng trạng thái ổn định gần nhất, video vẽ khung đèn của lần chạy trước. Đang đổi
# màu / đèn tắt / bị che -> chạy mọi khung. Không bỏ cố định 1 trong 2 khung: lúc đổi màu mũi tên đỏ có khi chỉ hiện
# mờ 3 khung liền rồi tắt (1phut.mov 8,5 s) -> lấy mẫu cách khung chỉ thấy 1 lần, xác nhận đỏ chậm 0,9 s. Phát lại
# 1phut.mov / 30giay.mov: chạy ~2/3 số khung, mốc đổi đèn lệch tối đa 1 khung, kết luận vi phạm không đổi.
# Số khung giải mã sẵn chờ luồng chính (mỗi khung ~28 MB với video 4K: khung gốc + khung 720p) -> giữ ít cho đỡ RAM.
PREFETCH_DEPTH = 3


@dataclass
class FrameResult:
    canvas: "cv2.typing.MatLike"                 # khung hình đã vẽ + sidebar (ghi vào video kết quả)
    new_violations: list = field(default_factory=list)   # vi phạm MỚI ghi nhận ở khung hình này
    evidence_frame: "cv2.typing.MatLike | None" = None   # khung hình 720p (chưa vẽ HUD) để lưu ảnh bằng chứng


def open_video(path: str) -> cv2.VideoCapture:
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, VIDEO_DECODE_THREADS])


def read_fps(cap: cv2.VideoCapture) -> float:
    """Số khung/giây khai báo trong file video; giá trị hỏng (0, NaN, > 120) -> 30."""
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if 0 < fps <= 120 else 30.0


def frame_stride(fps: float) -> int:
    """Xử lý 1 trong mỗi bao nhiêu khung: 50 fps -> 2, 60 fps -> 2, 30 fps -> 1 (mọi khung)."""
    return max(1, round(fps / TARGET_PROCESS_FPS))


class VideoFrames:
    """Duyệt video, chỉ lấy 1 trong mỗi `stride` khung. Khung bỏ qua chỉ grab() (vẫn phải giải mã vì khung sau
    tham chiếu khung trước, nhưng không chuyển sang ảnh BGR). `read`: số khung đã đọc của video (kể cả khung bỏ qua)."""

    def __init__(self, cap: cv2.VideoCapture, stride: int):
        self.cap, self.stride, self.read = cap, stride, 0

    def __iter__(self):
        """(số thứ tự khung trong video, bắt đầu từ 1; ảnh khung) của các khung được xử lý."""
        while self.cap.grab():
            self.read += 1
            if (self.read - 1) % self.stride:
                continue
            ok, raw = self.cap.retrieve()
            if not ok:
                return
            yield self.read, raw


class FramePrefetcher:
    """
    Đọc + giải mã + chuẩn bị khung hình (TrafficPipeline.prepare: thu nhỏ 720p + tăng nét) ở LUỒNG NỀN, trong lúc luồng
    chính chạy mô hình AI: hai việc này (~45 ms/khung với video 4K HEVC) không còn làm luồng chính phải chờ.
    OpenCV nhả GIL khi giải mã / xử lý ảnh nên hai luồng chạy song song thật.
    Duyệt: (số thứ tự khung trong video, khung gốc, khung đã chuẩn bị). Dùng xong (kể cả khi lỗi / huỷ) phải close().
    `read`: số khung đã đọc của video (như VideoFrames.read).
    """
    _END = object()

    def __init__(self, frames: VideoFrames, prepare, depth: int = PREFETCH_DEPTH):
        self._frames, self._prepare = frames, prepare
        self._queue: queue.Queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._work, name="frame-prefetch", daemon=True)
        self._thread.start()

    @property
    def read(self) -> int:
        return self._frames.read

    def _put(self, item) -> bool:
        """Đưa vào hàng đợi (chờ khi đầy); False nếu đã close() — luồng chính không đọc nữa."""
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def _work(self):
        try:
            for video_frame, raw in self._frames:
                if not self._put((video_frame, raw, self._prepare(raw))):
                    return
        except Exception as exc:             # lỗi giải mã / chuẩn bị khung: báo lại ở luồng chính
            self._error = exc
        finally:
            self._put(self._END)

    def __iter__(self):
        while (item := self._queue.get()) is not self._END:
            yield item
        if self._error is not None:
            raise self._error

    def close(self):
        """Dừng luồng đọc (gọi trước khi release VideoCapture)."""
        self._stop.set()
        self._thread.join()


def check_frames_read(read: int, total: int) -> None:
    """Đọc hết video mà thiếu khung -> báo lỗi thay vì coi là hoàn thành (kết quả sẽ thiếu vi phạm).
    Cho phép lệch ~2%: số khung khai báo trong file .mov thường lớn hơn số đọc được một chút."""
    if read == 0:
        raise RuntimeError("Không đọc được khung hình nào của video: máy thiếu bộ nhớ hoặc định dạng video không được hỗ trợ")
    if total > 0 and read < total * 0.98 - 2:
        raise RuntimeError(f"Video dừng đọc ở khung {read}/{total} (máy thiếu bộ nhớ hoặc file video bị lỗi), "
                           "kết quả không đầy đủ. Hãy đóng bớt ứng dụng rồi phân tích lại")


def reset_vehicle_tracker():
    """Xoá trạng thái ByteTrack còn sót từ video trước (model.track dùng persist=True)."""
    from models.vehicle import model as vehicle_model
    predictor = getattr(vehicle_model, "predictor", None)
    for tracker in getattr(predictor, "trackers", None) or []:
        tracker.reset()


class TrafficPipeline:
    def __init__(self, video_fps: float, zones: dict):
        """
        video_fps: số khung/giây của video. Pipeline xử lý 1 trong mỗi `stride` khung (frame_stride) nên chạy ở
        self.fps = video_fps / stride; process() nhận số thứ tự khung ĐÃ XỬ LÝ (1, 2, 3...), video_frame() đổi ngược
        về số thứ tự khung trong video.
        zones: các vùng của địa điểm, tọa độ tỉ lệ 0..1 — {'bottom': [[x, y], ...], 'left': ..., 'straight': ..., 'right': ...}.
        """
        # Nạp mô hình khi tạo pipeline (không làm chậm lúc khởi động server)
        from models.traffic_light import detect_traffic_light
        from models.license_plate import detect_license_plate
        from models.vehicle import track_vehicles
        from utils.plate_reader import PlateReader
        from utils.traffic_violation import TrafficViolationTracker
        from utils.violation_sidebar import ViolationSidebar

        self._detect = {
            "Traffic Light": detect_traffic_light,
            "License Plate": detect_license_plate,
            "Vehicle": track_vehicles,
        }
        self.stride = frame_stride(video_fps)
        self.fps = fps = video_fps / self.stride
        self.width, self.height = PROCESS_SIZE
        self.plates = PlateReader(fps)                           # biển số bình chọn của từng xe
        self.sidebar = ViolationSidebar(self.plates, sidebar_width=SIDEBAR_WIDTH, height=self.height, fps=fps)
        # Vượt đèn đỏ: hướng đi = vùng ra xe đi vào; qua vạch khi đỏ rồi đứng yên 5 s = dừng sai vạch
        self.tracker = TrafficViolationTracker(fps=fps, zones=zones, frame_size=PROCESS_SIZE, observe_seconds=5.0)
        self.stats = {k: {"detections": 0, "conf_sum": 0.0} for k in MODEL_INFO}
        self.seen_track_ids: set[int] = set()                    # mọi ID xe ByteTrack đã gán -> "phương tiện đã quét"
        self._forget_every = max(1, int(round(fps)))             # mỗi giây dọn xe đã rời khung hình lâu
        self._light = None                                       # kết quả mô hình đèn lần chạy gần nhất (để vẽ)
        self._light_steady = False                               # True -> khung kế tiếp bỏ qua mô hình đèn
        reset_vehicle_tracker()

    @property
    def output_size(self) -> tuple[int, int]:
        return self.width + self.sidebar.sidebar_width, self.height

    def video_frame(self, frame_idx: int) -> int:
        """Số thứ tự khung đã xử lý -> số thứ tự khung trong video (cùng bắt đầu từ 1)."""
        return (frame_idx - 1) * self.stride + 1

    # ───────────────────────────── 1 khung hình ─────────────────────────────
    def prepare(self, raw_frame):
        """Khung gốc -> 1280x720 + tăng nét. Không đụng trạng thái pipeline nên chạy được ở luồng nền (FramePrefetcher)."""
        frame = raw_frame
        if (raw_frame.shape[1], raw_frame.shape[0]) != PROCESS_SIZE:
            frame = cv2.resize(raw_frame, PROCESS_SIZE, interpolation=cv2.INTER_AREA)
        return enhance_frame(frame, sharpen_amount=0.30, contrast_clip=1.4)

    def process(self, raw_frame, frame_idx: int, frame=None) -> FrameResult:
        """raw_frame: khung gốc (có thể 4K) -> cắt biển số cho nét. frame: khung đã prepare() (FramePrefetcher chuẩn bị
        sẵn ở luồng nền); None -> chuẩn bị tại đây."""
        orig_frame = raw_frame
        if frame is None:
            frame = self.prepare(raw_frame)

        # Phương tiện (+ theo dõi ID) mọi khung; đèn giao thông trừ khung được bỏ qua (xem _light_steady) -> luật vượt đèn
        vehicle = self._run("Vehicle", frame)
        if self._light is None or not self._light_steady:
            light = self._light = self._run("Traffic Light", frame)
            light_boxes = light.boxes
        else:
            light, light_boxes = self._light, None               # None: khung này không chạy mô hình đèn
        if vehicle.boxes is not None and vehicle.boxes.id is not None:
            self.seen_track_ids.update(int(i) for i in vehicle.boxes.id.tolist())
        self.tracker.update(
            frame_idx=frame_idx, vehicle_boxes=vehicle.boxes, vehicle_names=vehicle.names,
            traffic_light_boxes=light_boxes, light_names=light.names,
        )
        # Kết quả vừa chạy trùng khớp trạng thái đèn ổn định -> bỏ qua mô hình đèn ở khung sau (tối đa 1 khung liền)
        self._light_steady = light_boxes is not None and \
            parse_traffic_lights(light_boxes, light.names) == self.tracker.lights

        # Biển số: xe ở làn chờ / có thể / đã vi phạm, CHƯA chốt biển, tới phiên đọc ở khung này.
        # Không có xe nào -> bỏ qua cả mô hình dò biển trên khung.
        self.plates.set_vehicles(vehicle.boxes)
        to_read = self.plates.due(self.tracker.plate_candidates(vehicle.boxes), frame_idx)
        if to_read:
            plate = self._run("License Plate", frame)
            self.plates.update(to_read, plate.boxes, frame, orig_frame=orig_frame)
        self.sidebar.refresh_violation_plates()   # vi phạm đã ghi: thay bằng biển số bình chọn mới nhất
        prev_count = len(self.sidebar.violations_history)
        self.sidebar.check_violations(self.tracker, frame, frame_idx, orig_frame=orig_frame)

        new_items = self.sidebar.violations_history[: len(self.sidebar.violations_history) - prev_count]
        if frame_idx % self._forget_every == 0:
            self.plates.forget(self.tracker.forget_stale(frame_idx), keep=self.sidebar.recorded_violation_ids)
        evidence_frame = frame.copy() if new_items else None     # ảnh bằng chứng: trước khi vẽ HUD / khung

        # Vẽ: các vùng (màu theo đèn), khung xe + HUD -> khung đèn giao thông
        frame = self.tracker.draw_visuals(frame, frame_idx)
        frame = draw_detections(frame, light)
        canvas = self.sidebar.render(frame, frame_idx, scanned=len(self.seen_track_ids))
        return FrameResult(canvas=canvas, new_violations=new_items, evidence_frame=evidence_frame)

    def _run(self, key: str, frame):
        """Chạy 1 mô hình trên khung hình + cộng dồn thống kê (số phát hiện, độ tin cậy) -> Results."""
        r = self._detect[key](frame)[0]
        if r.boxes is not None and len(r.boxes) > 0:
            self.stats[key]["detections"] += len(r.boxes)
            self.stats[key]["conf_sum"] += float(r.boxes.conf.sum())
        return r

    # ───────────────────────────── thống kê ─────────────────────────────
    def avg_conf_pct(self, key: str) -> float | None:
        s = self.stats[key]
        return round(s["conf_sum"] / s["detections"] * 100, 1) if s["detections"] else None

    def model_stats(self) -> dict:
        """{key: {weight, detections, avg_confidence (0..1) | None}}"""
        from models.weights import weight_label
        return {
            key: {
                "weight": weight_label(MODEL_INFO[key][1]),
                "detections": s["detections"],
                "avg_confidence": round(s["conf_sum"] / s["detections"], 4) if s["detections"] else None,
            }
            for key, s in self.stats.items()
        }
