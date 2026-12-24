# api/analyze.py
# API phân tích video: upload / video mẫu -> tạo task chạy nền (api/analysis_runner.py), xem tiến độ, huỷ, xoá,
# xem kết quả. Mọi trạng thái task được lưu DB (bảng analysis_tasks).
import datetime
import os
import sys
import tempfile
import uuid
from typing import Optional

import cv2
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import ValidationError
from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from database.connection import get_db
from database.lookups import violation_counts, violation_query
from database.models import AnalysisTask, Location, User, Video, Violation, ViolationType
from api.analysis_runner import CANCEL_REQUESTS, LIVE_PREVIEW, process_video_task
from api.deps import get_current_user, require_admin
from api.cleanup import delete_task_results, delete_video_if_orphan
from api.locations import video_frame_jpeg
from schemas.location import LocationZonesInput
from schemas.violation import violation_to_response
from utils.pipeline import MODEL_INFO, read_fps

router = APIRouter(prefix="/api/v1/analyze", tags=["Analyze Video AI"])

# Bắt buộc đăng nhập qua header Bearer (gắn vào từng endpoint).
# Riêng /video/output do middleware protect_media trong server.py kiểm tra bằng cookie (thẻ <video> không gửi header).
_AUTH = [Depends(get_current_user)]

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UPLOAD_DIR = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
# Video mẫu (không bắt buộc, không có trong Git vì dung lượng lớn): SAMPLE_VIDEO trong .env, hoặc một trong các
# file dưới đây đặt ở thư mục backend. Không có -> giao diện ẩn lựa chọn "Video mẫu".
DEFAULT_VIDEO_CANDIDATES = ["sample.mp4", "21s_vidnew.mov", "video 18s.mp4"]


def _find_sample_video() -> Optional[str]:
    env = os.getenv("SAMPLE_VIDEO", "").strip()
    candidates = [env] if env else DEFAULT_VIDEO_CANDIDATES
    for name in candidates:
        path = name if os.path.isabs(name) else os.path.join(BASE_DIR, name)
        if os.path.isfile(path):
            return path
    return None


def _model_classes(module_name: str) -> list:
    """Tên class của mô hình nếu đã được nạp (không ép nạp model chỉ để đọc tên)."""
    mod = sys.modules.get(module_name)
    names = getattr(getattr(mod, "model", None), "names", None) or {}
    return list(names.values()) if isinstance(names, dict) else list(names)


def _video_meta(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    try:
        if not cap.isOpened():
            return {}
        fps = read_fps(cap)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        return {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or None,
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or None,
            "fps": round(fps, 2),
            "total_frames": frames,
            "duration_sec": round(frames / fps, 2) if frames > 0 else 0.0,
        }
    finally:
        cap.release()


# ─────────────────────────────────────────────────────────────────────────────
# API
# ─────────────────────────────────────────────────────────────────────────────
def _get_or_create_sample_video(db: Session, location: Location) -> Video:
    """Video mẫu có sẵn trên server; dùng lại bản ghi nếu đã có cùng file + cùng địa điểm."""
    path = _find_sample_video()
    if path is None:
        raise HTTPException(status_code=400, detail="Máy chủ không có video mẫu, vui lòng tải video lên")
    video = db.query(Video).filter(Video.stored_path == path, Video.location_id == location.id).first()
    if video:
        return video
    video = Video(
        original_name=os.path.basename(path), stored_path=path,
        file_size_mb=round(os.path.getsize(path) / (1024 * 1024), 2),
        location_id=location.id,
        **_video_meta(path),
    )
    db.add(video)
    db.flush()
    return video


@router.get("/sample", dependencies=_AUTH)
def get_sample_video():
    """Thông tin video mẫu trên server (available=False nếu không có) để giao diện hiện / ẩn lựa chọn này."""
    path = _find_sample_video()
    if path is None:
        return {"available": False}
    meta = _video_meta(path)
    return {
        "available": True,
        "name": os.path.basename(path),
        "file_size_mb": round(os.path.getsize(path) / (1024 * 1024), 2),
        "width": meta.get("width"),
        "height": meta.get("height"),
        "duration_sec": meta.get("duration_sec"),
    }


FRAME_HEAD_MAX = 48 * 1024 * 1024
FRAME_TAIL_MAX = 16 * 1024 * 1024


def _make_sparse(f) -> None:
    """Windows (NTFS) ghi số 0 thật vào phần giữa khi ghi quá cuối file: video 2 GB -> ghi 2 GB ra đĩa (~5 s).
    Đánh dấu file thưa (sparse) thì phần giữa không chiếm đĩa. Linux / macOS tự để trống, không cần làm gì."""
    if os.name != "nt":
        return
    import ctypes
    import msvcrt
    from ctypes import wintypes
    fsctl_set_sparse = 0x000900C4
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD,
                                         wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                                         wintypes.LPVOID]
    returned = wintypes.DWORD()
    kernel32.DeviceIoControl(msvcrt.get_osfhandle(f.fileno()), fsctl_set_sparse, None, 0, None, 0,
                             ctypes.byref(returned), None)


@router.post("/frame", dependencies=_AUTH, responses={200: {"content": {"image/jpeg": {}}}})
async def frame_from_upload(
    size: int = Form(..., ge=1, le=8 * 1024 ** 3, description="Kích thước đầy đủ của file video (byte)"),
    name: str = Form("video.mp4", max_length=255),
    head: UploadFile = File(..., description="Phần đầu file (tối đa 48 MB)"),
    tail: Optional[UploadFile] = File(None, description="Phần cuối file (tối đa 16 MB)"),
):
    """
    Khung hình của video người dùng VỪA CHỌN (chưa tải lên) khi trình duyệt không tự đọc được
    (VD H.265 10-bit / HDR của iPhone, .avi, .mkv). Chỉ cần phần đầu + phần cuối file, không phải cả file:
    ghép vào một file tạm đúng kích thước (phần giữa để trống) — khung đầu video nằm ở phần đầu, còn mục lục khung
    (moov của MP4 / MOV) thường nằm ở phần cuối.
    """
    head_bytes = await head.read(FRAME_HEAD_MAX + 1)
    tail_bytes = await tail.read(FRAME_TAIL_MAX + 1) if tail else b""
    if len(head_bytes) > FRAME_HEAD_MAX or len(tail_bytes) > FRAME_TAIL_MAX or len(head_bytes) + len(tail_bytes) > size:
        raise HTTPException(status_code=400, detail="Phần đầu / cuối file không hợp lệ")
    ext = os.path.splitext(os.path.basename(name.replace("\\", "/")))[1].lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        ext = ".mp4"
    fd, path = tempfile.mkstemp(suffix=ext, prefix="frame_")
    try:
        with os.fdopen(fd, "wb") as f:
            _make_sparse(f)
            f.write(head_bytes)
            if tail_bytes:
                f.seek(size - len(tail_bytes))
                f.write(tail_bytes)
            f.truncate(size)
        jpg = video_frame_jpeg(path)
    finally:
        os.remove(path)
    if jpg is None:
        raise HTTPException(status_code=422, detail="Không đọc được khung hình nào từ video này")
    return Response(content=jpg, media_type="image/jpeg")


@router.get("/sample/frame", dependencies=_AUTH, responses={200: {"content": {"image/jpeg": {}}}})
def get_sample_frame():
    """1 khung hình của video mẫu -> làm nền vẽ vùng giám sát khi người dùng chọn "Dùng video mẫu"."""
    jpg = video_frame_jpeg(_find_sample_video())
    if jpg is None:
        raise HTTPException(status_code=404, detail="Không có video mẫu trên máy chủ")
    return Response(content=jpg, media_type="image/jpeg")


def _location_with_zones(db: Session, location_id: Optional[int]) -> Location:
    """Địa điểm quay video (bắt buộc), phải đã vẽ vùng giám sát. Kiểm tra TRƯỚC khi ghi file video lên đĩa."""
    if location_id is None:
        raise HTTPException(status_code=400, detail="Vui lòng chọn địa điểm quay video (location_id)")
    location = db.get(Location, location_id)
    if location is None:
        raise HTTPException(status_code=400, detail=f"Địa điểm id={location_id} không tồn tại")
    if not location.zones:
        raise HTTPException(
            status_code=400,
            detail=f"Địa điểm '{location.name}' chưa vẽ vùng giám sát (làn chờ, rẽ trái / đi thẳng / rẽ phải, "
                   "ROI đèn tín hiệu). Bấm 'Vẽ vùng' ở trang Phân tích video rồi phân tích lại.",
        )
    try:            # vùng vẽ trước khi có ROI đèn / chưa gán đèn cho vùng ra -> chưa phân tích được
        LocationZonesInput.model_validate_json(location.zones)
    except ValidationError as exc:
        reason = "; ".join(str(e["msg"]).removeprefix("Value error, ") for e in exc.errors())
        raise HTTPException(
            status_code=400,
            detail=f"Vùng giám sát của địa điểm '{location.name}' chưa đủ: {reason}. "
                   "Bấm 'Vẽ vùng' ở trang Phân tích video, vẽ ROI đèn và gán đèn cho từng vùng ra rồi phân tích lại.",
        ) from None
    return location


async def _save_upload(db: Session, file: UploadFile, task_id: str, location: Location, user: User) -> Video:
    """Ghi video tải lên vào static/uploads (theo khối 1 MB, không giữ cả video trong RAM) + thêm 1 dòng videos."""
    # Chỉ lấy tên file (chặn path traversal) và kiểm tra định dạng
    input_name = os.path.basename((file.filename or "").replace("\\", "/"))
    ext = os.path.splitext(input_name)[1].lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Định dạng '{ext or 'không xác định'}' không được hỗ trợ. Chỉ chấp nhận: {', '.join(sorted(ALLOWED_VIDEO_EXTS))}",
        )
    input_path = os.path.join(UPLOAD_DIR, f"input_{task_id}_{input_name.replace(' ', '_')}")
    with open(input_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    await file.close()

    meta = _video_meta(input_path)
    if not meta or meta["total_frames"] <= 0:
        os.remove(input_path)
        raise HTTPException(status_code=400, detail="File tải lên không phải video hợp lệ hoặc bị hỏng")
    video = Video(
        original_name=input_name,
        stored_path=input_path,
        file_size_mb=round(os.path.getsize(input_path) / (1024 * 1024), 2),
        location_id=location.id,
        uploaded_by=user.id,
        **meta,
    )
    db.add(video)
    db.flush()
    return video


@router.post("/start")
async def start_analysis(
    background_tasks: BackgroundTasks,
    file: Optional[UploadFile] = File(None),
    location_id: Optional[int] = Form(None, description="ID địa điểm quay video (bắt buộc)"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Upload video và đưa vào hàng đợi phân tích.
    - BẮT BUỘC location_id (chọn từ /api/v1/locations) cho cả video upload lẫn video mẫu.
    - Không gửi file: dùng video mẫu có sẵn trên server.
    """
    task_id = str(uuid.uuid4())[:8]
    location = _location_with_zones(db, location_id)
    if file and file.filename:
        video = await _save_upload(db, file, task_id, location, user)
    else:
        video = _get_or_create_sample_video(db, location)
        if video.uploaded_by is None:
            video.uploaded_by = user.id

    db.add(AnalysisTask(id=task_id, video_id=video.id, status="pending", total_frames=video.total_frames or 0, fps=video.fps))
    db.commit()
    background_tasks.add_task(process_video_task, task_id)

    return {
        "status": "success",
        "message": f"Đã khởi chạy phân tích video AI cho file '{video.original_name}'",
        "task_id": task_id,
        "video_id": video.id,
        "location": video.location.name if video.location else None,
    }


def _task_summary(t: AnalysisTask) -> dict:
    return {
        "task_id": t.id,
        "video_id": t.video_id,
        "video_name": t.video.original_name if t.video else None,
        "location": t.video.location.name if t.video and t.video.location else None,
        "status": t.status,
        "progress": t.progress,
        "current_frame": t.current_frame,
        "total_frames": t.total_frames,
        "violations_detected": t.violations_detected,
        "vehicles_scanned": t.vehicles_scanned,
        "processing_time_seconds": t.processing_time_sec,
        "output_video_url": t.output_video_path,
        "created_at": t.created_at,
        "started_at": t.started_at,
        "finished_at": t.finished_at,
        "error": t.error_message,
    }


@router.get("/tasks", dependencies=_AUTH)
def list_tasks(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    status_filter: Optional[str] = Query(None, alias="status"),
    db: Session = Depends(get_db),
):
    """Lịch sử / hàng đợi các lần phân tích (mới nhất trước), có phân trang: {total, items}."""
    q = db.query(AnalysisTask)
    if status_filter:
        q = q.filter(AnalysisTask.status == status_filter)
    total = q.count()
    tasks = (
        q.options(joinedload(AnalysisTask.video).joinedload(Video.location))
        .order_by(AnalysisTask.created_at.desc()).offset(offset).limit(limit).all()
    )
    return {"total": total, "items": [_task_summary(t) for t in tasks]}


@router.post("/tasks/{task_id}/cancel", dependencies=_AUTH)
def cancel_task(task_id: str, db: Session = Depends(get_db)):
    """Huỷ lần phân tích đang chờ / đang chạy. Kết quả dở dang (vi phạm, ảnh, video) bị loại bỏ."""
    task = db.get(AnalysisTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy lần phân tích")
    if task.status == "pending":
        task.status = "cancelled"
        task.error_message = "Đã huỷ bởi người dùng"
        task.finished_at = datetime.datetime.now()
        db.commit()
        return {"status": "cancelled"}
    if task.status == "processing":
        CANCEL_REQUESTS.add(task_id)                 # vòng lặp dừng ở khung hình kế tiếp
        return {"status": "cancelling"}
    raise HTTPException(status_code=409, detail="Lần phân tích này đã kết thúc, không thể huỷ")


@router.get("/tasks/{task_id}/preview", dependencies=_AUTH,
            responses={200: {"content": {"image/jpeg": {}}}, 204: {"description": "Chưa có khung hình để xem"}})
def get_task_preview(task_id: str, db: Session = Depends(get_db)):
    """
    Xem trực tiếp: khung hình AI vừa xử lý của lần phân tích đang chạy (JPEG, đã vẽ vùng, viền đèn, khung xe, thanh
    vi phạm). 204 = chưa có khung (đang chờ / khởi động mô hình, hoặc vừa bắt đầu xem) hoặc lần phân tích đã kết thúc.
    Mỗi lần hỏi đánh dấu "đang có người xem": vòng phân tích chỉ mã hoá khung khi có người xem.
    """
    task = db.get(AnalysisTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy lần phân tích")
    jpeg = LIVE_PREVIEW.request(task_id) if task.status in ("pending", "processing") else None
    if jpeg is None:
        return Response(status_code=204)
    return Response(content=jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@router.delete("/tasks/{task_id}", status_code=204)
def delete_task(task_id: str, db: Session = Depends(get_db), _admin: User = Depends(require_admin)):
    """Xoá 1 lần phân tích cùng toàn bộ kết quả (vi phạm, ảnh bằng chứng, video kết quả).
    Video gốc bị xoá nếu không còn lần phân tích nào dùng (video mẫu hệ thống không bị xoá). Chỉ quản trị viên."""
    task = db.get(AnalysisTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy lần phân tích")
    if task.status in ("pending", "processing"):
        raise HTTPException(status_code=409, detail="Lần phân tích đang chạy — hãy huỷ trước khi xoá")
    video = task.video
    delete_task_results(db, task)
    db.delete(task)
    db.flush()
    delete_video_if_orphan(db, video)
    db.commit()


@router.get("/status/{task_id}", dependencies=_AUTH)
def get_task_status(task_id: str, db: Session = Depends(get_db)):
    """Tiến độ và kết quả chi tiết của một lần phân tích."""
    task = db.query(AnalysisTask).options(joinedload(AnalysisTask.model_stats)).filter(AnalysisTask.id == task_id).first()
    if not task:
        raise HTTPException(status_code=404, detail="Không tìm thấy tác vụ phân tích")

    violations = violation_query(db).filter(Violation.task_id == task_id).order_by(Violation.id.asc()).all()
    duration = round(task.total_frames / task.fps, 2) if task.fps and task.total_frames else 0.0

    return {
        "task_id": task.id,
        "status": task.status,
        "progress": task.progress,
        "current_frame": task.current_frame,
        "total_frames": task.total_frames,
        "violations_detected": task.violations_detected,
        "vehicles_scanned": task.vehicles_scanned,
        "legitimate_turns": task.legitimate_turns,
        "fps": task.fps,
        "duration_seconds": duration,
        "processing_time_seconds": task.processing_time_sec,
        "output_video_url": task.output_video_path,
        "model_stats": {
            s.model_name: {"weight": s.weight_file, "detections": s.detections, "avg_confidence": s.avg_confidence}
            for s in task.model_stats
        },
        "violations": [violation_to_response(v).model_dump(mode="json") for v in violations],
        "error": task.error_message,
    }


def _latest_completed_task(db: Session) -> Optional[AnalysisTask]:
    return (
        db.query(AnalysisTask)
        .options(joinedload(AnalysisTask.video), joinedload(AnalysisTask.model_stats))
        .filter(AnalysisTask.status == "completed", AnalysisTask.output_video_path.isnot(None))
        .order_by(AnalysisTask.finished_at.desc())
        .first()
    )


def _output_file(task: Optional[AnalysisTask]) -> Optional[str]:
    """File video kết quả của task gần nhất trong DB (không fallback sang file ngoài DB như output.mp4)."""
    if task and task.output_video_path:
        path = os.path.join(BASE_DIR, task.output_video_path.lstrip("/").replace("/", os.sep))
        if os.path.exists(path):
            return path
    return None


@router.get("/output/details", dependencies=_AUTH)
def get_output_details(db: Session = Depends(get_db)):
    """
    Video kết quả gần nhất + thống kê mô hình AI của lần chạy đó + vi phạm CỦA LẦN CHẠY ĐÓ.
    detection_summary.*_count / type_breakdown / violations_detected: tổng trên TOÀN BỘ hồ sơ (đếm bằng SQL,
    không nạp từng dòng) — dùng cho các thẻ "Toàn bộ hồ sơ" trên trang Tổng quan.
    """
    from models.weights import weight_label

    task = _latest_completed_task(db)
    output_path = _output_file(task)
    meta = _video_meta(output_path) if output_path else {}

    counts = violation_counts(db)
    type_counts = dict(
        db.query(ViolationType.name, func.count(Violation.id))
        .join(Violation, Violation.violation_type_id == ViolationType.id)
        .group_by(ViolationType.name).all()
    )
    task_violations = (
        violation_query(db).filter(Violation.task_id == task.id).order_by(Violation.id.asc()).all() if task else []
    )

    stats_by_name = {s.model_name: s for s in task.model_stats} if task else {}
    model_stats = {}
    for key, info in MODEL_INFO.items():
        s = stats_by_name.get(key)
        model_stats[key] = {
            "model_name": info.name,
            "weight_file": s.weight_file if s else weight_label(info.weights),
            "detections": s.detections if s else 0,
            "avg_confidence": s.avg_confidence if s else None,
            "classes": _model_classes(info.module),
        }

    return {
        "status": "success",
        "latest_task": _task_summary(task) if task else None,
        "video_info": {
            "file_name": os.path.basename(output_path) if output_path else None,
            "source_video": task.video.original_name if task else None,
            "file_size_mb": round(os.path.getsize(output_path) / (1024 * 1024), 2) if output_path else 0.0,
            "resolution": f"{meta['width']}x{meta['height']}" if meta else None,
            "width": meta.get("width"),
            "height": meta.get("height"),
            "fps": meta.get("fps"),
            "total_frames": meta.get("total_frames", 0),
            "duration_seconds": meta.get("duration_sec", 0.0),
            "is_ready": bool(meta),
        },
        "detection_summary": {
            "vehicles_scanned": task.vehicles_scanned if task else 0,
            "legitimate_turns": task.legitimate_turns if task else 0,
            "violations_detected": counts["total"],
            "unprocessed_count": counts["pending"],
            "confirmed_count": counts["confirmed"],
            "rejected_count": counts["rejected"],
            "type_breakdown": type_counts,
        },
        "model_stats": model_stats,
        # Chỉ vi phạm của lần phân tích gần nhất (danh sách đầy đủ: /api/v1/violations, có phân trang)
        "violations": [violation_to_response(v).model_dump(mode="json") for v in task_violations],
    }


@router.get("/video/output")
def stream_output_video(db: Session = Depends(get_db)):
    """Phát video kết quả gần nhất. FileResponse tự xử lý HTTP Range (206 / 416, nhiều khoảng) và đọc file
    theo từng khối -> tua video không phải nạp cả file vào RAM."""
    video_path = _output_file(_latest_completed_task(db))
    if not video_path:
        raise HTTPException(status_code=404, detail="Không tìm thấy file video kết quả")
    return FileResponse(video_path, media_type="video/mp4")
