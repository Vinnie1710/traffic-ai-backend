# utils/pipeline.py
# Pipeline phân tích 1 khung hình — DÙNG CHUNG cho:
#   - main.py           (chạy dòng lệnh, ghi output.mp4 + in bảng tổng kết)
#   - api/analyze.py    (phân tích từ giao diện web, lưu vi phạm vào database)
# => Thêm / sửa tính năng nhận diện chỉ cần sửa 1 chỗ, hai luồng luôn cho kết quả giống nhau.
#
# Mỗi khung hình: chuẩn hoá 1280x720 + tăng nét -> mô hình phương tiện (+ ByteTrack) và màu đèn đọc trong các ROI
# đèn (utils/traffic_violation.py, LightReader) -> xe rời làn chờ (= qua vạch) vào vùng ra nào (vượt đèn đỏ) -> biển số (mô hình biển
# số + OCR) -> vẽ vùng, viền ROI đèn, khung xe + HUD -> ghép sidebar.
# Giải mã + chuẩn hoá khung chạy ở luồng nền (FramePrefetcher), song song với mô hình AI ở luồng chính.
# Các vùng (làn chờ, rẽ trái / đi thẳng / rẽ phải, ROI đèn) vẽ cho từng địa điểm ở trang Phân tích video.
import queue
import threading
from dataclasses import dataclass, field
from typing import NamedTuple

import cv2

from models.weights import LICENSE_PLATE_WEIGHTS, OCR_WEIGHTS, VEHICLE_WEIGHTS
from utils.frame_enhance import enhance_frame

class ModelInfo(NamedTuple):
    name: str          # tên hiển thị
    weights: str       # đường dẫn file trọng số (models/weights.py: đúng file các module models/*.py nạp)
    module: str        # module nạp mô hình


# Mô hình phát hiện có thống kê theo lần phân tích (bảng task_model_stats)
MODEL_INFO = {
    "Vehicle": ModelInfo("Vehicle Detector + ByteTrack", VEHICLE_WEIGHTS, "models.vehicle"),
    "License Plate": ModelInfo("License Plate Detector", LICENSE_PLATE_WEIGHTS, "models.license_plate"),
}
# OCR biển số (fast-plate-ocr): chạy trên ảnh cắt biển số (không có thống kê theo khung hình)
OCR_INFO = ModelInfo("Plate OCR (fast-plate-ocr)", OCR_WEIGHTS, "models.ocr")

PROCESS_SIZE = (1280, 720)     # xử lý ở 1280x720 thay vì độ phân giải gốc: nhanh hơn nhiều, ngưỡng thuật toán ổn định
# Giải mã video bằng 2 luồng thay vì mặc định (= số nhân CPU, mỗi luồng giữ bộ đệm riêng): video 4K tốn nhiều RAM,
# máy thiếu bộ nhớ thì OpenCV báo "hết video" ngay khung đầu mà KHÔNG báo lỗi. 2 luồng vẫn đủ nhanh.
VIDEO_DECODE_THREADS = 2
SIDEBAR_WIDTH = 416            # 1280 + 416 = 1696 chia hết cho 16 -> nén video không lỗi macroblock
# Video 50 / 60 fps chỉ xử lý 1 trong mỗi `stride` khung -> còn ~25 khung/giây. Ngưỡng của luật vượt đèn tính theo
# GIÂY nên không bị ảnh hưởng.
TARGET_PROCESS_FPS = 25
# Số khung giải mã sẵn chờ luồng chính (khung 4K rất nặng) -> giữ ít cho đỡ RAM.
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
    chính chạy mô hình AI -> luồng chính không phải chờ giải mã.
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


class FrameWriter:
    """
    Ghi khung kết quả vào video ở LUỒNG NỀN, đúng thứ tự: luồng chính (mô hình AI) không phải chờ nén video và việc
    thêm on_frame(canvas) cho mỗi khung (VD mã hoá ảnh xem trực tiếp). OpenCV nhả GIL khi
    nén / mã hoá nên hai luồng chạy song song thật. Dùng xong (kể cả khi lỗi / huỷ) phải close() rồi mới release()
    VideoWriter; lỗi ở luồng nền (VD hết chỗ ghi đĩa) được báo lại ở write() kế tiếp hoặc qua `error` sau close().
    """
    _END = object()

    def __init__(self, writer: cv2.VideoWriter, on_frame=None, depth: int = 4):
        self._writer, self._on_frame = writer, on_frame
        self._queue: queue.Queue = queue.Queue(maxsize=depth)   # mỗi khung ~3,7 MB (1696x720)
        self.error: Exception | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._work, name="frame-writer", daemon=True)
        self._thread.start()

    def _work(self):
        while (canvas := self._queue.get()) is not self._END:
            if self.error is not None:
                continue                         # đã lỗi: bỏ các khung còn lại, chờ close()
            try:
                self._writer.write(canvas)
                if self._on_frame is not None:
                    self._on_frame(canvas)
            except Exception as exc:
                self.error = exc

    def write(self, canvas) -> None:
        if self.error is not None:
            raise self.error
        self._queue.put(canvas)

    def close(self) -> None:
        """Ghi nốt các khung còn trong hàng đợi rồi dừng luồng nền. Gọi nhiều lần không sao."""
        if not self._closed:
            self._closed = True
            self._queue.put(self._END)
            self._thread.join()


def check_frames_read(read: int, total: int) -> None:
    """Đọc hết video mà thiếu khung -> báo lỗi thay vì coi là hoàn thành (kết quả sẽ thiếu vi phạm).
    Cho phép lệch ~2%: số khung khai báo trong file .mov thường lớn hơn số đọc được một chút."""
    if read == 0:
        raise RuntimeError("Không đọc được khung hình nào của video: máy thiếu bộ nhớ hoặc định dạng video không được hỗ trợ")
    if total > 0 and read < total * 0.98 - 2:
        raise RuntimeError(f"Video dừng đọc ở khung {read}/{total} (máy thiếu bộ nhớ hoặc file video bị lỗi), "
                           "kết quả không đầy đủ. Hãy đóng bớt ứng dụng rồi phân tích lại")


def warm_up() -> None:
    """Nạp mô hình AI + chạy thử trên ảnh trống: khởi động GPU, dựng bộ dự đoán của Ultralytics, ghi CUDA graph
    (models/runtime.py) -> lần phân tích đầu tiên sau khi bật server khỏi phải chờ ~10 s.
    server.py gọi ở luồng nền lúc khởi động, giữ khoá phân tích."""
    import numpy as np

    from models.license_plate import detect_plates
    from models.ocr import read_plates
    from models.vehicle import track_vehicles

    frame = np.zeros((PROCESS_SIZE[1], PROCESS_SIZE[0], 3), np.uint8)
    for _ in range(2):                                 # lần 1 dựng bộ dự đoán, lần 2 ghi CUDA graph
        track_vehicles(frame)
    reset_vehicle_tracker()
    rear = np.zeros((260, 330, 3), np.uint8)           # cỡ vùng đuôi xe máy gần camera trên khung 4K
    for _ in range(2):
        detect_plates(rear, 0.14)
    read_plates([np.zeros((40, 120, 3), np.uint8)])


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
        zones: các vùng của địa điểm, tọa độ tỉ lệ 0..1 — {'bottom': [[x, y], ...], 'left': ..., 'straight': ...,
        'right': ..., 'lights': [{'points': [[x, y], ...], 'kind': 'round' | 'arrow', 'controls': ['left', ...]}]}.
        """
        # Nạp mô hình khi tạo pipeline (không làm chậm lúc khởi động server)
        from models.vehicle import track_vehicles
        from utils.plate_reader import PlateReader
        from utils.traffic_violation import LightReader, TrafficViolationTracker
        from utils.violation_sidebar import ViolationSidebar

        self._track_vehicles = track_vehicles
        self.stride = frame_stride(video_fps)
        self.fps = fps = video_fps / self.stride
        self.width, self.height = PROCESS_SIZE
        self.plates = PlateReader(fps)                           # biển số bình chọn của từng xe
        self.sidebar = ViolationSidebar(self.plates, sidebar_width=SIDEBAR_WIDTH, height=self.height, fps=fps)
        # Vượt đèn đỏ: hướng đi = vùng ra xe đi vào; qua vạch khi đỏ rồi đứng yên 5 s = dừng sai vạch.
        # Báo lỗi ngay nếu thiếu vùng / vùng ra chưa được gán đèn.
        self.tracker = TrafficViolationTracker(fps=fps, zones=zones, frame_size=PROCESS_SIZE, observe_seconds=5.0)
        # Màu đèn: đọc điểm ảnh trong các ROI đèn (cùng thứ tự zones['lights'] mà tracker dùng)
        self.light_reader = LightReader([lt["points"] for lt in zones.get("lights") or []])
        self.stats = {k: {"detections": 0, "conf_sum": 0.0} for k in MODEL_INFO}
        self.stats["License Plate"] = self.plates.stats          # mô hình dò biển chạy trong PlateReader (đuôi xe)
        self.seen_track_ids: set[int] = set()                    # mọi ID xe ByteTrack đã gán -> "phương tiện đã quét"
        self._forget_every = max(1, int(round(fps)))             # mỗi giây dọn xe đã rời khung hình lâu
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
        """raw_frame: khung gốc (có thể 4K) -> đọc màu đèn, cắt biển số cho nét. frame: khung đã prepare()
        (FramePrefetcher chuẩn bị sẵn ở luồng nền); None -> chuẩn bị tại đây."""
        orig_frame = raw_frame
        if frame is None:
            frame = self.prepare(raw_frame)

        # Phương tiện (+ theo dõi ID) và màu đèn trong các ROI đèn (trên khung gốc: đèn ở xa chỉ vài điểm ảnh
        # trên khung 720p, và chưa qua tăng nét / tăng tương phản) -> luật vượt đèn
        vehicle = self._run_vehicle(frame)
        # Khung xe chép về CPU 1 LẦN: các bước sau đọc từng xe, đọc thẳng tensor GPU thì MỖI lần đọc là 1 lần chép chậm.
        boxes = vehicle.boxes.cpu() if vehicle.boxes is not None else None
        if boxes is not None and boxes.id is not None:
            self.seen_track_ids.update(int(i) for i in boxes.id.tolist())
        self.tracker.update(
            frame_idx=frame_idx, vehicle_boxes=boxes, vehicle_names=vehicle.names,
            light_colors=self.light_reader.read(orig_frame),
        )

        # Biển số: xe ở làn chờ / có thể / đã vi phạm, CHƯA chốt biển, tới phiên đọc ở khung này -> dò biển ở đuôi
        # từng xe trên khung gốc + OCR (utils/plate_reader.py)
        self.plates.set_vehicles(boxes)
        to_read = self.plates.due(self.tracker.plate_candidates(boxes), frame_idx)
        if to_read:
            self.plates.update(to_read, frame, orig_frame=orig_frame)
        self.sidebar.refresh_violation_plates()   # vi phạm đã ghi: thay bằng biển số bình chọn mới nhất
        prev_count = len(self.sidebar.violations_history)
        self.sidebar.check_violations(self.tracker, frame, frame_idx, orig_frame=orig_frame)

        new_items = self.sidebar.violations_history[: len(self.sidebar.violations_history) - prev_count]
        if frame_idx % self._forget_every == 0:
            self.plates.forget(self.tracker.forget_stale(frame_idx), keep=self.sidebar.recorded_violation_ids)
        evidence_frame = frame.copy() if new_items else None     # ảnh bằng chứng: trước khi vẽ HUD / khung

        # Vẽ: các vùng (màu theo đèn), viền ROI đèn (màu đèn đang sáng), khung xe + HUD
        frame = self.tracker.draw_visuals(frame, frame_idx)
        canvas = self.sidebar.render(frame, frame_idx, scanned=len(self.seen_track_ids))
        return FrameResult(canvas=canvas, new_violations=new_items, evidence_frame=evidence_frame)

    def _run_vehicle(self, frame):
        """Mô hình phương tiện (+ ByteTrack) trên khung hình + cộng dồn thống kê (số phát hiện, độ tin cậy) -> Results."""
        r = self._track_vehicles(frame)[0]
        if r.boxes is not None and len(r.boxes) > 0:
            self.stats["Vehicle"]["detections"] += len(r.boxes)
            self.stats["Vehicle"]["conf_sum"] += float(r.boxes.conf.sum())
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
                "weight": weight_label(MODEL_INFO[key].weights),
                "detections": s["detections"],
                "avg_confidence": round(s["conf_sum"] / s["detections"], 4) if s["detections"] else None,
            }
            for key, s in self.stats.items()
        }
