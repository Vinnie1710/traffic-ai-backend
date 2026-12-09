# api/locations.py
# Quản lý địa điểm giám sát. Video upload bắt buộc phải gắn với một địa điểm trong bảng này.
# Mỗi địa điểm có các VÙNG vẽ trên 1 khung hình của camera: làn chờ (xe nào được theo dõi) và lối ra
# rẽ trái / đi thẳng / rẽ phải (hướng đi của xe) -> dùng khi phân tích vượt đèn đỏ.
import json
import os
from typing import List

import cv2
from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from database.connection import get_db
from database.models import AnalysisTask, Location, Video, Violation
from schemas.location import LocationCreate, LocationResponse, LocationUpdate, LocationZones

router = APIRouter(prefix="/api/v1/locations", tags=["Locations"])


def _counts(db: Session):
    """{location_id: (số video, số vi phạm)}"""
    videos = dict(
        db.query(Video.location_id, func.count(Video.id))
        .filter(Video.location_id.isnot(None)).group_by(Video.location_id).all()
    )
    violations = dict(
        db.query(Video.location_id, func.count(Violation.id))
        .join(AnalysisTask, AnalysisTask.video_id == Video.id)
        .join(Violation, Violation.task_id == AnalysisTask.id)
        .filter(Video.location_id.isnot(None)).group_by(Video.location_id).all()
    )
    return videos, violations


def _to_response(loc: Location, videos: dict, violations: dict) -> LocationResponse:
    return LocationResponse(
        id=loc.id, name=loc.name, address=loc.address,
        latitude=loc.latitude, longitude=loc.longitude, created_at=loc.created_at,
        video_count=videos.get(loc.id, 0), violation_count=violations.get(loc.id, 0),
        zones=json.loads(loc.zones) if loc.zones else None,
    )


def _get_or_404(db: Session, location_id: int) -> Location:
    loc = db.get(Location, location_id)
    if not loc:
        raise HTTPException(status_code=404, detail="Không tìm thấy địa điểm")
    return loc


def _ensure_unique_name(db: Session, name: str, exclude_id: int | None = None) -> None:
    # So sánh không phân biệt hoa thường để chặn 'Ngã tư A' và 'ngã tư a'.
    # Làm ở Python (casefold): đúng với mọi chữ có dấu, không phụ thuộc collation của CSDL.
    key = name.casefold()
    for loc_id, existing in db.query(Location.id, Location.name).all():
        if loc_id != exclude_id and existing.casefold() == key:
            raise HTTPException(status_code=409, detail=f"Địa điểm '{existing}' đã tồn tại")


@router.get("", response_model=List[LocationResponse])
def list_locations(db: Session = Depends(get_db)):
    """Danh sách địa điểm (kèm số video / số vi phạm) - dùng cho dropdown khi upload video."""
    videos, violations = _counts(db)
    return [_to_response(l, videos, violations) for l in db.query(Location).order_by(Location.name).all()]


@router.get("/{location_id}", response_model=LocationResponse)
def get_location(location_id: int, db: Session = Depends(get_db)):
    loc = _get_or_404(db, location_id)
    videos, violations = _counts(db)
    return _to_response(loc, videos, violations)


@router.post("", response_model=LocationResponse, status_code=status.HTTP_201_CREATED)
def create_location(payload: LocationCreate, db: Session = Depends(get_db)):
    _ensure_unique_name(db, payload.name)
    loc = Location(**payload.model_dump())
    db.add(loc)
    db.commit()
    db.refresh(loc)
    return _to_response(loc, {}, {})


@router.put("/{location_id}", response_model=LocationResponse)
def update_location(location_id: int, payload: LocationUpdate, db: Session = Depends(get_db)):
    loc = _get_or_404(db, location_id)
    _ensure_unique_name(db, payload.name, exclude_id=location_id)
    for field, value in payload.model_dump().items():
        setattr(loc, field, value)
    db.commit()
    db.refresh(loc)
    videos, violations = _counts(db)
    return _to_response(loc, videos, violations)


@router.put("/{location_id}/zones", response_model=LocationResponse)
def update_zones(location_id: int, payload: LocationZones, db: Session = Depends(get_db)):
    """Lưu các vùng (tọa độ tỉ lệ 0..1). Áp dụng cho các lần phân tích sau, không đổi kết quả đã có."""
    loc = _get_or_404(db, location_id)
    loc.zones = json.dumps(payload.model_dump(exclude_none=True))
    db.commit()
    db.refresh(loc)
    videos, violations = _counts(db)
    return _to_response(loc, videos, violations)


@router.delete("/{location_id}/zones", response_model=LocationResponse)
def delete_zones(location_id: int, db: Session = Depends(get_db)):
    """Xoá toàn bộ vùng của địa điểm -> phải vẽ lại trước lần phân tích tiếp theo. Không đổi kết quả đã có."""
    loc = _get_or_404(db, location_id)
    loc.zones = None
    db.commit()
    db.refresh(loc)
    videos, violations = _counts(db)
    return _to_response(loc, videos, violations)


def video_frame_jpeg(path: str) -> bytes | None:
    """Khung hình ở giây thứ 1 của video (thu nhỏ còn rộng tối đa 1280) dạng JPEG, làm nền để vẽ vùng.
    Không đọc được giây thứ 1 (VD file chỉ có phần đầu, xem /analyze/frame) thì lấy khung đầu tiên."""
    if not path or not os.path.isfile(path):
        return None
    from utils.pipeline import open_video
    frame = None
    for at_frame in ("1s", 0):
        cap = open_video(path)
        try:
            if at_frame == "1s":
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FPS) or 30))
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok:
            break
    if frame is None or not ok:
        return None
    h, w = frame.shape[:2]
    if w > 1280:
        frame = cv2.resize(frame, (1280, int(h * 1280 / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return jpg.tobytes() if ok else None


@router.get("/{location_id}/frame", responses={200: {"content": {"image/jpeg": {}}}})
def sample_frame(location_id: int, db: Session = Depends(get_db)):
    """1 khung hình từ video mới nhất của địa điểm -> làm nền để vẽ vùng."""
    _get_or_404(db, location_id)
    for video in db.query(Video).filter(Video.location_id == location_id).order_by(Video.id.desc()):
        jpg = video_frame_jpeg(video.stored_path)
        if jpg:
            return Response(content=jpg, media_type="image/jpeg")
    raise HTTPException(status_code=404, detail="Địa điểm chưa có video nào; hãy chọn một video hoặc ảnh từ máy")


@router.delete("/{location_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_location(location_id: int, db: Session = Depends(get_db)):
    """Chỉ xóa được địa điểm chưa có video nào (tránh mất liên kết hồ sơ vi phạm)."""
    loc = _get_or_404(db, location_id)
    n_videos = db.query(func.count(Video.id)).filter(Video.location_id == location_id).scalar()
    if n_videos:
        raise HTTPException(
            status_code=409,
            detail=f"Không thể xóa: địa điểm đang có {n_videos} video. Hãy sửa thông tin thay vì xóa.",
        )
    db.delete(loc)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
