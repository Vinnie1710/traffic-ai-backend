# database/migrate.py
# Việc cần làm với CSDL mỗi lần khởi động server.py (sau Base.metadata.create_all):
#   - add_missing_columns(): create_all() chỉ tạo bảng còn thiếu, KHÔNG thêm cột vào bảng đã có
#     -> tự ALTER TABLE thêm các cột được bổ sung sau này (không ảnh hưởng dữ liệu hiện có).
#   - mark_interrupted_tasks(): tác vụ đang chạy dở lúc server tắt -> bỏ kết quả dở dang, đánh dấu failed.
import datetime

from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from database.models import AnalysisTask

# Cột được thêm sau khi bảng đã tồn tại: (bảng, cột, kiểu SQL Server). Luôn cho phép NULL.
ADDED_COLUMNS = [
    ("violations", "subject_crop_image", "NVARCHAR(255)"),
    ("locations", "zones", "NVARCHAR(MAX)"),
]


def add_missing_columns(engine: Engine) -> None:
    """Thêm các cột mới (ADDED_COLUMNS) vào bảng đã có dữ liệu, không ảnh hưởng dữ liệu hiện có."""
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    for table, column, col_type in ADDED_COLUMNS:
        if table not in tables or column in {c["name"] for c in insp.get_columns(table)}:
            continue
        with engine.begin() as conn:
            conn.execute(text(f"ALTER TABLE [dbo].[{table}] ADD [{column}] {col_type} NULL"))
        print(f"🆕 Đã thêm cột {table}.{column}")


def mark_interrupted_tasks(db: Session) -> None:
    """Task đang pending/processing lúc server tắt sẽ không bao giờ chạy tiếp -> bỏ kết quả dở dang, đánh dấu failed."""
    from api.cleanup import delete_task_results

    stale = db.query(AnalysisTask).filter(AnalysisTask.status.in_(["pending", "processing"])).all()
    for t in stale:
        delete_task_results(db, t)
        t.status = "failed"
        t.error_message = "Server đã khởi động lại khi tác vụ đang chạy, vui lòng phân tích lại"
        t.finished_at = datetime.datetime.now()
    if stale:
        db.commit()
        print(f"⚠️ Đánh dấu {len(stale)} tác vụ bị gián đoạn là failed")
