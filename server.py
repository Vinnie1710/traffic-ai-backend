# server.py
# Điểm khởi chạy chính của Backend API (FastAPI) kết nối với Angular Frontend
import io
import os
import re
import sys
import tempfile
import threading

# NumPy (OpenBLAS) mặc định cấp sẵn bộ đệm cho MỖI luồng CPU ngay khi import (tốn hàng trăm MB trên máy nhiều nhân),
# dù hệ thống không cần NumPy tính ma trận lớn (YOLO / OCR chạy trên PyTorch) -> chỉ dùng 1 luồng.
# Phải đặt TRƯỚC khi import numpy / cv2; tiến trình con (chế độ reload) thừa hưởng biến môi trường này.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# Log có emoji / tiếng Việt: console không dùng UTF-8 (ghi log ra file, cmd cp1252) thì in '?' thay cho ký tự
# không hiển thị được, thay vì lỗi UnicodeEncodeError làm dừng server.
for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper):
        _stream.reconfigure(errors="replace")

# File upload lớn được Starlette ghi tạm ra thư mục TEMP của hệ thống (mặc định ổ C). Ổ C đầy -> upload báo
# "There was an error parsing the body". Dùng thư mục tmp/ cạnh backend (cùng ổ với uploads) cho chắc chắn.
_TMP_DIR = os.getenv("UPLOAD_TMP_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmp")
os.makedirs(_TMP_DIR, exist_ok=True)
tempfile.tempdir = _TMP_DIR

if __name__ == "__main__":
    # Chạy `python server.py`: tiến trình này CHỈ khởi động uvicorn; uvicorn tự nạp ứng dụng ("server:app") ở dưới.
    # Đặt ở đây (trước phần nạp ứng dụng) để không khởi tạo CSDL / nạp thư viện 2 lần, và ở chế độ reload tiến trình
    # theo dõi file không phải giữ cả ứng dụng trong bộ nhớ.
    # Mặc định tự khởi động lại khi sửa code (.py). Khởi động lại giữa chừng làm hỏng lần phân tích video đang chạy
    # -> cần phân tích video dài mà không bị gián đoạn thì chạy: python server.py --no-reload
    # Chỉ theo dõi các thư mục code của dự án: không thì uvicorn liên tục quét cả nghìn file trong .venv và ban-cu, tranh
    # CPU với việc giải mã video. (Sửa chính server.py thì phải tự khởi động lại server.)
    import uvicorn
    reload = "--no-reload" not in sys.argv
    code_dirs = [os.path.join(os.path.dirname(os.path.abspath(__file__)), d)
                 for d in ("api", "database", "models", "schemas", "utils")]
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=reload, reload_dirs=code_dirs if reload else None)
    raise SystemExit(0)

from fastapi import Depends, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

import database.models  # noqa: F401  (đăng ký toàn bộ bảng vào Base.metadata)
from api.analyze import router as analyze_router
from api.auth import router as auth_router
from api.deps import MEDIA_COOKIE, find_valid_session, get_current_user
from api.locations import router as locations_router
from api.statistics import router as statistics_router
from api.system import router as system_router
from api.users import router as users_router
from api.violations import router as violations_router
from database.connection import Base, SessionLocal, engine
from database.migrate import add_missing_columns, mark_interrupted_tasks
from database.seed_data import seed_lookups

# 1. Tạo các bảng còn thiếu (users, locations, videos, analysis_tasks, ...) và thêm cột mới vào bảng đã có
Base.metadata.create_all(bind=engine)
add_missing_columns(engine)

# 2. Dữ liệu hệ thống (loại vi phạm, admin) -> dọn task bị gián đoạn
#    Không nạp dữ liệu demo: DB chỉ chứa dữ liệu thật do người dùng tạo.
db = SessionLocal()
try:
    seed_lookups(db)
    mark_interrupted_tasks(db)
finally:
    db.close()


# 2b. Nạp trước mô hình AI ở luồng nền (utils/pipeline.warm_up): server vẫn bật ngay, lần phân tích đầu tiên khỏi chờ
#     ~10 s nạp mô hình / khởi động GPU. Giữ khoá phân tích: video gửi lên trong lúc nạp sẽ chờ nạp xong mới chạy.
def _warm_up_ai():
    import time

    from api.analysis_runner import PIPELINE_LOCK
    from utils.pipeline import warm_up
    with PIPELINE_LOCK:
        started = time.perf_counter()
        try:
            warm_up()
            print(f"✅ Đã nạp sẵn mô hình AI ({time.perf_counter() - started:.1f} s)", flush=True)
        except Exception as exc:     # lỗi GPU / thiếu file trọng số: lần phân tích sau vẫn tự nạp và báo lỗi rõ ràng
            print(f"⚠️  Không nạp trước được mô hình AI: {exc}", flush=True)


threading.Thread(target=_warm_up_ai, name="ai-warmup", daemon=True).start()

# 3. Khởi tạo FastAPI App
app = FastAPI(
    title="Traffic AI Backend API",
    description="Hệ thống Backend RESTful API & AI Vision giám sát vi phạm giao thông thông minh",
    version="2.1.0",
)

# 4a. Bảo vệ file media (ảnh bằng chứng, video upload/kết quả): bắt buộc đăng nhập.
#     <img>/<video> không gửi được header Authorization -> chấp nhận cookie HttpOnly đặt lúc đăng nhập.
#     (Khai báo TRƯỚC CORS để CORS là lớp ngoài cùng, response 401 vẫn có header CORS.)
PROTECTED_MEDIA_PREFIXES = ("/static/", "/api/v1/analyze/video/output")


def _media_session_ok(token: str | None) -> bool:
    db = SessionLocal()
    try:
        return find_valid_session(db, token) is not None
    finally:
        db.close()


@app.middleware("http")
async def protect_media(request: Request, call_next):
    if request.method != "OPTIONS" and request.url.path.startswith(PROTECTED_MEDIA_PREFIXES):
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else request.cookies.get(MEDIA_COOKIE)
        if not await run_in_threadpool(_media_session_ok, token):
            return JSONResponse(status_code=401, content={"detail": "Vui lòng đăng nhập để xem tệp này"})
    return await call_next(request)


# 4b. CORS: Không dùng "*" vì có gửi cookie (allow_credentials).
#     - Cho phép mọi cổng trên máy local: localhost / 127.0.0.1 / [::1] (ng serve 4200, 4201, Live Server 5500...)
#     - Địa chỉ khác (IP mạng LAN, tên miền khi triển khai) thêm qua biến môi trường CORS_ORIGINS, cách nhau dấu phẩy.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=LOCAL_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# 4c. Ghi log khi trình duyệt bị chặn CORS -> biết ngay frontend đang mở ở địa chỉ nào
#     (khai báo SAU CORS nên là lớp ngoài cùng, thấy được cả request OPTIONS bị CORS từ chối).
@app.middleware("http")
async def log_rejected_origin(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin not in CORS_ORIGINS and not re.match(LOCAL_ORIGIN_REGEX, origin):
        print(
            f"⚠️  CORS: chặn yêu cầu {request.method} {request.url.path} từ địa chỉ '{origin}'. "
            f"Hãy mở frontend tại http://localhost:4200 hoặc thêm địa chỉ này vào CORS_ORIGINS trong .env",
            flush=True,
        )
    return await call_next(request)

# 5. Mount thư mục tĩnh để phục vụ ảnh bằng chứng và video kết quả cho Frontend
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
os.makedirs(STATIC_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# 6. Đăng ký các nhóm API Router
# Đăng ký / đăng nhập: công khai
app.include_router(auth_router)
# Các API quản trị: bắt buộc đăng nhập (header Authorization: Bearer <token>)
_auth_required = [Depends(get_current_user)]
app.include_router(violations_router, dependencies=_auth_required)
app.include_router(statistics_router, dependencies=_auth_required)
app.include_router(locations_router, dependencies=_auth_required)
# analyze: từng endpoint tự khai báo đăng nhập; /video/output được middleware protect_media kiểm tra (cookie)
app.include_router(analyze_router)
# Quản lý tài khoản: chỉ admin (kiểm tra trong từng endpoint)
app.include_router(users_router)
# Trạng thái hệ thống / thông báo: đăng nhập (khai báo trong router)
app.include_router(system_router)
