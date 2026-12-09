# database/lookups.py
# Các truy vấn dùng chung cho API và phần chạy phân tích
import datetime

from sqlalchemy import func
from sqlalchemy.orm import Session, joinedload

from database.models import (
    STATUS_CONFIRMED, STATUS_PENDING, STATUS_REJECTED, AnalysisTask, Video, Violation, ViolationType,
)


def get_violation_type(db: Session, code: str) -> ViolationType:
    vt = db.query(ViolationType).filter(ViolationType.code == code).first()
    if vt is None:
        raise RuntimeError(f"Thiếu loại vi phạm '{code}' trong bảng violation_types (chưa seed?)")
    return vt


# ── Truy vấn ────────────────────────────────────────────────────────────────
def violation_query(db: Session):
    """Query Violation kèm sẵn các quan hệ cần để build ViolationResponse (tránh N+1)."""
    return db.query(Violation).options(
        joinedload(Violation.violation_type),
        joinedload(Violation.task).joinedload(AnalysisTask.video).joinedload(Video.location),
    )


def violation_counts(db: Session) -> dict:
    """Số hồ sơ: tổng, hôm nay (theo thời điểm vi phạm) và theo từng trạng thái.
    Dùng chung cho thẻ tóm tắt ở trang Vi phạm, Thống kê, Tổng quan và trạng thái hệ thống (đếm bằng SQL)."""
    by_status = dict(db.query(Violation.status, func.count(Violation.id)).group_by(Violation.status).all())
    start = datetime.datetime.combine(datetime.date.today(), datetime.time.min)
    today = (
        db.query(func.count(Violation.id))
        .filter(Violation.occurred_at >= start, Violation.occurred_at < start + datetime.timedelta(days=1))
        .scalar()
    )
    return {
        "total": sum(by_status.values()),
        "today": today or 0,
        "pending": by_status.get(STATUS_PENDING, 0),
        "confirmed": by_status.get(STATUS_CONFIRMED, 0),
        "rejected": by_status.get(STATUS_REJECTED, 0),
    }


def next_violation_code(db: Session) -> str:
    """Sinh mã vi phạm mới không trùng với mã đã có."""
    next_num = (db.query(func.max(Violation.id)).scalar() or 0) + 1
    while True:
        code = f"VP-{next_num:06d}"
        if not db.query(Violation.id).filter(Violation.violation_code == code).first():
            return code
        next_num += 1
