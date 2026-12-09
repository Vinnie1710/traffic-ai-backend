# api/statistics.py
# Thống kê tổng hợp cho trang Thống kê. Đếm / trung bình bằng SQL (GROUP BY, AVG): không nạp từng hồ sơ vi phạm.
from collections import defaultdict

from fastapi import APIRouter, Depends
from sqlalchemy import Date, cast, func
from sqlalchemy.orm import Session

from database.connection import get_db
from database.lookups import violation_counts
from database.models import TaskModelStat, Violation, ViolationType
from utils.labels import vehicle_label

router = APIRouter(prefix="/api/v1/statistics", tags=["Statistics"])


def _pct(rows, total):
    """[(tên, số)] -> [{name, count, percentage}], nhiều nhất trước."""
    return [{"name": n, "count": c, "percentage": round(c / total * 100, 1) if total else 0.0}
            for n, c in sorted(rows, key=lambda x: -x[1])]


def _round(value):
    return round(float(value), 1) if value is not None else None


@router.get("/summary")
def get_statistics_summary(db: Session = Depends(get_db)):
    """Thống kê tổng hợp cho trang Statistics, tính hoàn toàn từ dữ liệu trong DB."""
    counts = violation_counts(db)
    total = counts["total"]

    # Theo loại vi phạm: liệt kê đủ mọi loại trong danh mục (kể cả loại = 0)
    by_type = db.query(ViolationType.name, func.count(Violation.id)) \
        .outerjoin(Violation, Violation.violation_type_id == ViolationType.id) \
        .group_by(ViolationType.id, ViolationType.name).all()

    # Theo loại xe: gộp các tên lớp YOLO / dữ liệu cũ về cùng nhãn tiếng Việt ('motorcycle', 'XE MAY' -> 'Xe máy')
    by_vehicle = defaultdict(int)
    for raw, n in db.query(Violation.vehicle_type, func.count(Violation.id)).group_by(Violation.vehicle_type):
        by_vehicle[vehicle_label(raw) or "Khác"] += n

    day = cast(Violation.occurred_at, Date)
    by_date = db.query(day, func.count(Violation.id)).group_by(day).order_by(day).all()

    # Độ tin cậy trung bình (%) trên các hồ sơ
    avg_overall, avg_vehicle, avg_light, avg_plate = db.query(
        func.avg(Violation.confidence_overall), func.avg(Violation.confidence_vehicle),
        func.avg(Violation.confidence_light), func.avg(Violation.confidence_plate),
    ).one()
    # Độ tin cậy từng mô hình: ưu tiên số liệu thật lúc phân tích (task_model_stats, 0..1), không có thì lấy từ hồ sơ
    model_avg = dict(
        db.query(TaskModelStat.model_name, func.avg(TaskModelStat.avg_confidence))
        .filter(TaskModelStat.avg_confidence.isnot(None)).group_by(TaskModelStat.model_name).all()
    )

    def model_pct(name, fallback):
        v = model_avg.get(name)
        return round(float(v) * 100, 1) if v is not None else _round(fallback)

    return {
        "totalViolations": total,
        "todayViolations": counts["today"],
        "confirmedViolations": counts["confirmed"],
        "pendingApproval": counts["pending"],
        "rejectedViolations": counts["rejected"],
        "avgConfidence": _round(avg_overall) or 0.0,
        "byType": _pct(by_type, total),
        "byVehicle": _pct(by_vehicle.items(), total),
        "byDate": [{"date": d.strftime("%d/%m/%Y"), "count": n} for d, n in by_date],
        "modelAccuracy": {
            "vehicle": model_pct("Vehicle", avg_vehicle),
            "trafficLight": model_pct("Traffic Light", avg_light),
            "plateOcr": model_pct("License Plate", avg_plate),
            "overall": _round(avg_overall),
        },
    }
