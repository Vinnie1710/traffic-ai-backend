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
from utils.labels import classify_reason, vehicle_label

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


class TaskCancelled(Exception):
    """Người dùng huỷ phân tích giữa chừng."""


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
        db.close()


def _execute(db: Session, task: AnalysisTask, video: Video):
    """Chạy pipeline dùng chung (utils/pipeline.py) trên video; lưu vi phạm + ảnh bằng chứng vào DB."""
    from utils.pipeline import (
        FramePrefetcher, TrafficPipeline, VideoFrames, check_frames_read, open_video, read_fps,
    )

    location = video.location
    if location is None or not location.zones:
        raise RuntimeError("Địa điểm của video chưa vẽ vùng (trang Phân tích video -> Vẽ vùng)")

    start_time = time.time()
    output_filename = f"analyzed_{task.id}.mp4"
    output_path = os.path.join(OUTPUT_DIR, output_filename)
    base_time = video.recorded_at or video.uploaded_at
    frames = None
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
        # Ưu tiên H.264 (avc1) để trình duyệt phát được; fallback mp4v nếu OpenCV không hỗ trợ
        out = cv2.VideoWriter(output_path, cv2.VideoWriter.fourcc(*"avc1"), pipeline.fps, pipeline.output_size)
        if not out.isOpened():
            out = cv2.VideoWriter(output_path, cv2.VideoWriter.fourcc(*"mp4v"), pipeline.fps, pipeline.output_size)
        if not out.isOpened():
            raise RuntimeError("Không thể khởi tạo VideoWriter để ghi video kết quả")

        # Giải mã + chuẩn hoá khung ở luồng nền, song song với mô hình AI ở luồng này
        frames = FramePrefetcher(VideoFrames(cap, pipeline.stride), pipeline.prepare)
        for frame_idx, (video_frame, raw, frame) in enumerate(frames, 1):
            result = pipeline.process(raw, frame_idx, frame)

            # Mỗi vi phạm mới -> lưu ảnh bằng chứng + 1 dòng violations
            for item in result.new_violations:
                new_count += 1
                saved.append((item, _save_violation(db, task, pipeline, item, result.evidence_frame, base_time)))
                task.violations_detected = new_count
                db.commit()

            out.write(result.canvas)

            if task.id in CANCEL_REQUESTS:
                raise TaskCancelled()
            # Cập nhật tiến độ mỗi 5 khung xử lý để giao diện không trông như bị treo (tiến độ tính theo khung video)
            if frame_idx % 5 == 0:
                task.current_frame = video_frame
                task.progress = round(video_frame / total_frames * 100, 1) if total_frames > 0 else 0.0
                db.commit()
    finally:
        if frames is not None:
            frames.close()                   # dừng luồng đọc trước khi giải phóng VideoCapture
        cap.release()
        if out is not None:
            out.release()
    check_frames_read(frames.read, total_frames)

    _refresh_saved_plates(pipeline, saved)

    for key, st in pipeline.model_stats().items():
        db.add(TaskModelStat(task_id=task.id, model_name=key, weight_file=st["weight"],
                             detections=st["detections"], avg_confidence=st["avg_confidence"]))

    task.status = "completed"
    task.progress = 100.0
    task.current_frame = frames.read
    task.total_frames = frames.read
    task.violations_detected = new_count
    task.vehicles_scanned = len(pipeline.seen_track_ids)
    task.legitimate_turns = pipeline.tracker.legitimate_turn_count
    task.output_video_path = f"/static/outputs/{output_filename}"
    task.processing_time_sec = round(time.time() - start_time, 2)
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

    vsec = round(item["frame_idx"] / pipeline.fps, 2)
    conf_vehicle = pipeline.avg_conf_pct("Vehicle")
    conf_light = pipeline.avg_conf_pct("Traffic Light")
    conf_plate = pipeline.plates.confidence_pct(tid, item["plate_text"])
    available = [c for c in (conf_vehicle, conf_light, conf_plate) if c is not None]

    violation = Violation(
        violation_code=next_violation_code(db),
        task_id=task.id,
        violation_type_id=get_violation_type(db, classify_reason(item.get("reason"))).id,
        track_id=tid,
        license_plate=item["plate_text"],
        vehicle_type=vehicle_label(item.get("cls_name")),
        ai_reason=item.get("reason"),
        frame_index=pipeline.video_frame(item["frame_idx"]),
        video_time_sec=vsec,
        occurred_at=base_time + datetime.timedelta(seconds=vsec),
        confidence_overall=round(sum(available) / len(available), 1) if available else None,
        confidence_vehicle=conf_vehicle,
        confidence_light=conf_light,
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
        parts = [c for c in (violation.confidence_vehicle, violation.confidence_light, violation.confidence_plate)
                 if c is not None]
        violation.confidence_overall = round(sum(parts) / len(parts), 1) if parts else None
        item["plate_updated"] = False
