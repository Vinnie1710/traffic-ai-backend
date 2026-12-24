# api/analysis_runner.py
# Chạy 1 lần phân tích video ở nền (gọi từ POST /api/v1/analyze/start): đọc video -> pipeline dùng chung
# (utils/pipeline.py) -> ghi video kết quả, lưu vi phạm + ảnh bằng chứng vào DB. Trạng thái lưu ở bảng analysis_tasks.
import datetime
import json
import os
import threading
import time

import cv2
from sqlalchemy.orm import Session

from api.cleanup import delete_task_results
from database.connection import SessionLocal
from database.lookups import get_violation_type, next_violation_code
from database.models import STATUS_PENDING, AnalysisTask, TaskModelStat, Video, Violation
from utils.labels import vehicle_label

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "static", "outputs")
EVIDENCE_DIR = os.path.join(BASE_DIR, "static", "evidence")
for _d in (OUTPUT_DIR, EVIDENCE_DIR):
    os.makedirs(_d, exist_ok=True)

# Các model YOLO dùng chung (biến global) nên chỉ cho phép 1 video được phân tích tại một thời điểm.
# Video upload sau sẽ ở trạng thái "pending" cho tới khi video trước xử lý xong.
PIPELINE_LOCK = threading.Lock()
# Yêu cầu huỷ các task đang chạy: vòng lặp phân tích kiểm tra mỗi khung hình (rẻ, chỉ tra set trong RAM)
CANCEL_REQUESTS: set[str] = set()

# Xem trực tiếp trên trang Phân tích video: khung hình vừa xử lý (đã vẽ vùng, viền đèn, khung xe, thanh vi phạm).
PREVIEW_EVERY_SEC = 0.4       # mã hoá tối đa ~2,5 khung/giây: gần như không làm chậm phân tích
PREVIEW_IDLE_SEC = 10.0       # trang thôi hỏi quá 10 s (đóng tab, chuyển trang, ẩn xem trực tiếp) -> thôi mã hoá
PREVIEW_WIDTH = 1280          # khung + thanh bên 1696x720 -> thu nhỏ còn rộng 1280 cho nhẹ đường truyền
PREVIEW_JPEG_QUALITY = 75
# Ghi tiến độ vào CSDL mỗi giây (mỗi lần là 1 commit SQL Server); trang web hỏi tiến độ mỗi 2 s
PROGRESS_EVERY_SEC = 1.0


class TaskCancelled(Exception):
    """Người dùng huỷ phân tích giữa chừng."""


class LivePreview:
    """
    Khung hình mới nhất (JPEG) của lần phân tích đang chạy, cho giao diện xem trực tiếp.
    Vòng phân tích CHỈ mã hoá khung khi có người đang xem (giao diện hỏi trong PREVIEW_IDLE_SEC giây gần đây) và tối
    đa mỗi PREVIEW_EVERY_SEC giây: không ai xem thì không tốn gì. Dùng chung giữa luồng phân tích và các request -> khoá.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._frames: dict[str, tuple[bytes, float]] = {}    # task -> (JPEG, lúc mã hoá)
        self._watched: dict[str, float] = {}                 # task -> lần cuối giao diện hỏi

    def request(self, task_id: str) -> bytes | None:
        """Giao diện hỏi khung mới nhất; đồng thời đánh dấu đang có người xem."""
        with self._lock:
            self._watched[task_id] = time.monotonic()
            item = self._frames.get(task_id)
        return item[0] if item else None

    def wanted(self, task_id: str) -> bool:
        """Vòng phân tích có nên mã hoá khung hiện tại không."""
        now = time.monotonic()
        with self._lock:
            watched = self._watched.get(task_id)
            item = self._frames.get(task_id)
        return (watched is not None and now - watched <= PREVIEW_IDLE_SEC
                and (item is None or now - item[1] >= PREVIEW_EVERY_SEC))

    def publish(self, task_id: str, canvas) -> None:
        h, w = canvas.shape[:2]
        if w > PREVIEW_WIDTH:
            canvas = cv2.resize(canvas, (PREVIEW_WIDTH, round(h * PREVIEW_WIDTH / w)), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_JPEG_QUALITY])
        if ok:
            with self._lock:
                self._frames[task_id] = (jpg.tobytes(), time.monotonic())

    def clear(self, task_id: str) -> None:
        with self._lock:
            self._frames.pop(task_id, None)
            self._watched.pop(task_id, None)


LIVE_PREVIEW = LivePreview()


def process_video_task(task_id: str):
    with PIPELINE_LOCK:
        _run_pipeline(task_id)


def _run_pipeline(task_id: str):
    db = SessionLocal()
    try:
        task = db.get(AnalysisTask, task_id)
        if task is None or task.status != "pending":
            return   # đã bị huỷ khi còn trong hàng đợi
        video = task.video
        task.status = "processing"
        task.started_at = datetime.datetime.now()
        db.commit()
        _execute(db, task, video)
    except TaskCancelled:
        db.rollback()
        task = db.get(AnalysisTask, task_id)
        if task:
            delete_task_results(db, task)          # kết quả dở dang không đầy đủ -> bỏ
            task.status = "cancelled"
            task.error_message = "Đã huỷ bởi người dùng"
            task.finished_at = datetime.datetime.now()
            db.commit()
    except Exception as e:
        db.rollback()
        task = db.get(AnalysisTask, task_id)
        if task:
            # Giống khi huỷ: vi phạm / ảnh / video của lần chạy dở dang không đầy đủ (biển số chưa được cập nhật
            # lần cuối) -> bỏ, người dùng phân tích lại
            delete_task_results(db, task)
            task.status = "failed"
            task.error_message = str(e)[:1000]
            task.finished_at = datetime.datetime.now()
            db.commit()
    finally:
        CANCEL_REQUESTS.discard(task_id)
        LIVE_PREVIEW.clear(task_id)
        db.close()


def _execute(db: Session, task: AnalysisTask, video: Video):
    """Chạy pipeline dùng chung (utils/pipeline.py) trên video; lưu vi phạm + ảnh bằng chứng vào DB."""
    from utils.pipeline import (
        FramePrefetcher, FrameWriter, TrafficPipeline, VideoFrames, check_frames_read, open_video, read_fps,
    )

    location = video.location
    if location is None or not location.zones:
        raise RuntimeError("Địa điểm của video chưa vẽ vùng (trang Phân tích video -> Vẽ vùng)")

    start_time = time.time()
    task_id = task.id          # đọc 1 lần: sau mỗi commit SQLAlchemy làm hết hạn thuộc tính, đọc lại = 1 truy vấn
    output_filename = f"analyzed_{task_id}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    base_time = video.recorded_at or video.uploaded_at
    frames = None
    writer = None
    new_count = 0
    saved = []   # [(item sidebar, dòng Violation)] để cập nhật biển số khi xử lý xong
    cap = open_video(video.stored_path)
    out = None
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở file video {video.original_name}")
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = read_fps(cap)
        task.total_frames = total_frames
        task.fps = round(fps, 2)
        db.commit()

        pipeline = TrafficPipeline(fps, json.loads(location.zones))     # video 50 / 60 fps: xử lý ~25 khung/giây
        out = _open_writer(output_path, pipeline.fps, pipeline.output_size)

        # Giải mã + chuẩn hoá khung ở luồng nền, song song với mô hình AI ở luồng này; ghi video kết quả + ảnh xem
        # trực tiếp (khi có người xem trên trang Phân tích video) ở một luồng nền khác
        def publish_preview(canvas):
            if LIVE_PREVIEW.wanted(task_id):
                LIVE_PREVIEW.publish(task_id, canvas)

        writer = FrameWriter(out, on_frame=publish_preview)
        frames = FramePrefetcher(VideoFrames(cap, pipeline.stride), pipeline.prepare)
        last_progress = 0.0
        for frame_idx, (video_frame, raw, frame) in enumerate(frames, 1):
            result = pipeline.process(raw, frame_idx, frame)

            # Mỗi vi phạm mới -> lưu ảnh bằng chứng + 1 dòng violations
            for item in result.new_violations:
                new_count += 1
                saved.append((item, _save_violation(db, task, pipeline, item, result.evidence_frame, base_time)))
                task.violations_detected = new_count
                db.commit()

            writer.write(result.canvas)

            if task_id in CANCEL_REQUESTS:
                raise TaskCancelled()
            # Cập nhật tiến độ mỗi giây để giao diện không trông như bị treo (tiến độ tính theo khung video)
            now = time.monotonic()
            if now - last_progress >= PROGRESS_EVERY_SEC:
                last_progress = now
                task.current_frame = video_frame
                task.progress = round(video_frame / total_frames * 100, 1) if total_frames > 0 else 0.0
                db.commit()
        frames_read = frames.read            # số khung đã đọc của video (kể cả khung bỏ qua)
        writer.close()                       # ghi nốt các khung còn trong hàng đợi
        if writer.error is not None:
            raise writer.error
    finally:
        if frames is not None:
            frames.close()                   # dừng luồng đọc trước khi giải phóng VideoCapture
        cap.release()
        if writer is not None:
            writer.close()                   # dừng luồng ghi trước khi giải phóng VideoWriter
        if out is not None:
            out.release()
    check_frames_read(frames_read, total_frames)
    _refresh_saved_plates(pipeline, saved)
    _mark_completed(db, task, pipeline, frames_read, new_count, f"/static/outputs/{output_filename}",
                    time.time() - start_time)


def _open_writer(path: str, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """Mở file ghi video kết quả: ưu tiên H.264 (avc1) để trình duyệt phát được, OpenCV không hỗ trợ thì dùng mp4v."""
    for codec in ("avc1", "mp4v"):
        out = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*codec), fps, size)
        if out.isOpened():
            return out
    raise RuntimeError("Không thể khởi tạo VideoWriter để ghi video kết quả")


def _mark_completed(db: Session, task: AnalysisTask, pipeline, frames_read: int, violations: int,
                    output_url: str, elapsed_sec: float) -> None:
    """Phân tích xong: lưu thống kê từng mô hình AI + kết quả tổng của lần phân tích, đánh dấu hoàn tất."""
    for key, st in pipeline.model_stats().items():
        db.add(TaskModelStat(task_id=task.id, model_name=key, weight_file=st["weight"],
                             detections=st["detections"], avg_confidence=st["avg_confidence"]))
    task.status = "completed"
    task.progress = 100.0
    task.current_frame = frames_read
    task.total_frames = frames_read
    task.violations_detected = violations
    task.vehicles_scanned = len(pipeline.seen_track_ids)
    task.legitimate_turns = pipeline.tracker.legitimate_turn_count
    task.output_video_path = output_url
    task.processing_time_sec = round(elapsed_sec, 2)
    task.finished_at = datetime.datetime.now()
    db.commit()


def _save_violation(db: Session, task: AnalysisTask, pipeline, item: dict, evidence_frame,
                    base_time: datetime.datetime) -> Violation:
    """Ghi ảnh bằng chứng / biển số / cận cảnh và thêm 1 dòng violations (chưa commit)."""
    tid = item["track_id"]
    evidence_fname = f"evid_{task.id}_{tid}.jpg"
    own_frame = item.pop("evidence_frame", None)    # vi phạm kết luận sau khi xe đã khuất: khung cuối còn thấy xe
    if own_frame is not None:                       # (pop: lưu xong thì không giữ ảnh trong bộ nhớ tới hết video)
        evidence_frame = own_frame
    evidence = evidence_frame
    if item.get("highlight_bbox") is not None and evidence_frame is not None:
        # Khoanh đỏ xe vi phạm trên ảnh bằng chứng
        evidence = evidence_frame.copy()
        hx1, hy1, hx2, hy2 = item["highlight_bbox"]
        cv2.rectangle(evidence, (hx1 - 4, hy1 - 4), (hx2 + 4, hy2 + 4), (0, 0, 255), 3)
    if evidence is not None:
        cv2.imwrite(os.path.join(EVIDENCE_DIR, evidence_fname), evidence)
    plate_fname = None
    if item.get("plate_crop") is not None and item["plate_crop"].size > 0:
        plate_fname = f"plate_{task.id}_{tid}.jpg"
        cv2.imwrite(os.path.join(EVIDENCE_DIR, plate_fname), item["plate_crop"])
    subject_fname = None
    if item.get("subject_crop") is not None and item["subject_crop"].size > 0:
        subject_fname = f"subject_{task.id}_{tid}.jpg"
        cv2.imwrite(os.path.join(EVIDENCE_DIR, subject_fname), item["subject_crop"])

    vsec = round((item["frame_idx"] - 1) / pipeline.fps, 2)     # khung xử lý thứ 1 = giây 0
    conf_vehicle = pipeline.avg_conf_pct("Vehicle")
    conf_plate = pipeline.plates.confidence_pct(tid, item["plate_text"])
    available = [c for c in (conf_vehicle, conf_plate) if c is not None]

    violation = Violation(
        violation_code=next_violation_code(db),
        task_id=task.id,
        violation_type_id=get_violation_type(db, item["violation_type"]).id,
        track_id=tid,
        license_plate=item["plate_text"],
        vehicle_type=vehicle_label(item.get("cls_name")),
        ai_reason=item.get("reason"),
        frame_index=pipeline.video_frame(item["frame_idx"]),
        video_time_sec=vsec,
        occurred_at=base_time + datetime.timedelta(seconds=vsec),
        confidence_overall=round(sum(available) / len(available), 1) if available else None,
        confidence_vehicle=conf_vehicle,
        confidence_plate=conf_plate,
        status=STATUS_PENDING,
        evidence_image=f"/static/evidence/{evidence_fname}",
        plate_crop_image=f"/static/evidence/{plate_fname}" if plate_fname else None,
        subject_crop_image=f"/static/evidence/{subject_fname}" if subject_fname else None,
    )
    db.add(violation)
    item["plate_updated"] = False   # đã lưu đúng biển số hiện tại
    return violation


def _refresh_saved_plates(pipeline, saved) -> None:
    """
    Vi phạm được lưu ngay lúc kết luận, khi xe có thể chưa lộ biển số (VD kết luận lúc xe còn
    ở mép khung hình). Sidebar tiếp tục bình chọn biển số -> xử lý xong video thì ghi lại ảnh + chữ biển số mới
    cho các vi phạm có thay đổi (chưa commit).
    """
    for item, violation in saved:
        if not item.get("plate_updated"):
            continue
        crop = item.get("plate_crop")
        if crop is not None and crop.size > 0:
            plate_fname = f"plate_{violation.task_id}_{item['track_id']}.jpg"
            cv2.imwrite(os.path.join(EVIDENCE_DIR, plate_fname), crop)
            violation.plate_crop_image = f"/static/evidence/{plate_fname}"
        violation.license_plate = item["plate_text"]
        violation.confidence_plate = pipeline.plates.confidence_pct(item["track_id"], item["plate_text"])
        parts = [c for c in (violation.confidence_vehicle, violation.confidence_plate) if c is not None]
        violation.confidence_overall = round(sum(parts) / len(parts), 1) if parts else None
        item["plate_updated"] = False
