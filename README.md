# Traffic AI — Backend

API FastAPI và pipeline AI phát hiện vi phạm giao thông từ video camera ngã tư:
**vượt đèn đỏ** (xe qua vạch dừng rồi vào vùng ra của hướng bị cấm) và **không dừng đúng vạch khi đèn đỏ**,
kèm **đọc biển số**. Giao diện web ở repo `traffic-ai-frontend` (Angular).

## Cài đặt

Yêu cầu: Python 3.14, Microsoft SQL Server + *ODBC Driver 17/18 for SQL Server*. Không kết nối được SQL Server thì
server dừng và in hướng dẫn kiểm tra.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# PyTorch cài riêng (chọn 1):
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130   # GPU NVIDIA
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu     # chỉ CPU
pip install -r requirements.txt
copy .env.example .env      # rồi sửa giá trị cho máy của bạn
```

Tạo CSDL: mở `database/traffic_ai_schema.sql` trong SSMS và chạy (F5). Server tự tạo bảng còn thiếu khi khởi động.

## Chạy

```powershell
python server.py                      # API tại http://localhost:8000, tài liệu API: /docs (tự khởi động lại khi sửa code)
python server.py --no-reload          # không tự khởi động lại: sửa code không làm hỏng lần phân tích đang chạy
python main.py "video.mp4" out.mp4 --zones vung_ra.json   # phân tích 1 video từ dòng lệnh, không cần CSDL
```

**Lần khởi động đầu tiên** tạo tài khoản quản trị `ADMIN_EMAIL` (mặc định `admin@gmail.com`). Mật khẩu lấy từ
`ADMIN_PASSWORD`; không đặt thì mật khẩu ngẫu nhiên được **in một lần ra console**. Server cảnh báo nếu tài khoản
quản trị còn dùng mật khẩu `123456` của phiên bản cũ.

**Tài khoản tự đăng ký** phải được quản trị viên kích hoạt (trang *Quản lý tài khoản*, nút *Mở khóa*) mới đăng nhập
được. Khi demo trên máy cá nhân có thể đặt `AUTO_APPROVE_REGISTRATION=1`.

## Cấu hình (.env)

| Biến | Ý nghĩa |
|---|---|
| `MSSQL_*` | Kết nối SQL Server (xem `.env.example`) |
| `AI_DEVICE` | `auto` / `cpu` / `cuda` / `0` |
| `ADMIN_EMAIL`, `ADMIN_PASSWORD` | Tài khoản quản trị đầu tiên |
| `AUTO_APPROVE_REGISTRATION` | `1`: tài khoản đăng ký được kích hoạt ngay |
| `SAMPLE_VIDEO` | Video cho nút *Dùng video mẫu* (mặc định tìm `sample.mp4`, `21s_vidnew.mov` trong thư mục backend) |
| `VEHICLE_WEIGHTS`, `LICENSE_PLATE_WEIGHTS`, `OCR_WEIGHTS` | Đổi file trọng số (mặc định trong `weights/`; OCR là file `.onnx`) |
| `CORS_ORIGINS`, `CROSS_SITE_COOKIE` | Khi frontend ở tên miền khác (VD Vercel + Cloudflare Tunnel) |

## Cấu trúc

```
server.py            Khởi tạo CSDL, middleware bảo vệ /static, đăng ký router
main.py              Chạy pipeline trên 1 video từ dòng lệnh
api/                 Các endpoint: auth, users (admin), analyze, violations (+ xuất Excel/PDF), locations, statistics, system
api/analysis_runner.py   Chạy 1 lần phân tích video ở nền: đọc video -> pipeline -> lưu vi phạm, ảnh bằng chứng, video kết quả
database/            Model SQLAlchemy, schema T-SQL, ERD, tài khoản (accounts.py), truy vấn dùng chung (lookups.py), seed, thêm cột mới
models/              2 mô hình YOLO (phương tiện, dò biển số) + OCR biển số (fast-plate-ocr, ONNX chạy bằng PyTorch);
                     models/weights.py là nơi duy nhất khai báo file trọng số
utils/pipeline.py    Xử lý 1 khung hình (dùng chung cho main.py và API); video > 37 fps chỉ xử lý ~25 khung/giây
utils/traffic_violation.py   Đọc màu đèn từ điểm ảnh trong các ROI đèn (không dùng mô hình nhận diện đèn); xe rời làn
                             chờ (= qua vạch) -> vào vùng ra nào -> đối chiếu đèn lúc qua vạch
utils/plate_reader.py        Đọc biển số từng xe qua nhiều khung hình (dò biển + OCR) rồi bình chọn biển đúng nhất
utils/violation_sidebar.py   Hồ sơ vi phạm của lần phân tích + vẽ thanh bên trên video kết quả
utils/draw_style.py          Bảng màu + hình vẽ dùng chung cho thanh bên và bảng thống kê trên video
utils/labels.py      Nhãn loại xe / loại vi phạm dùng chung
training/            Notebook Kaggle huấn luyện thêm OCR biển số trên biển Việt Nam (finetune_ocr_bien_so_vn.ipynb)
```

### Đọc code bắt đầu từ đâu: đường đi của 1 video

Đọc các file theo đúng thứ tự dữ liệu đi qua:

1. **`api/analyze.py` → `start_analysis`**: nhận video tải lên + địa điểm (phải đã vẽ vùng), lưu file, tạo 1 dòng
   `analysis_tasks` trạng thái `pending`, đưa vào hàng đợi chạy nền.
2. **`api/analysis_runner.py` → `_execute`**: mở video, tạo `TrafficPipeline`, duyệt từng khung hình; vi phạm mới →
   lưu ảnh bằng chứng + 1 dòng `violations`; xong → ghi video kết quả, đánh dấu `completed`.
3. **`utils/pipeline.py` → `TrafficPipeline.process`**: việc làm trên **1 khung hình**, theo thứ tự:
   1. mô hình phương tiện + ByteTrack (`models/vehicle.py`) → khung và ID từng xe;
   2. đọc màu đèn trong các ROI đèn (`LightReader`) → luật vượt đèn (`TrafficViolationTracker.update`);
   3. đọc biển số các xe có thể vi phạm (`PlateReader`, dùng `models/license_plate.py` + `models/ocr.py`);
   4. ghi hồ sơ xe vừa bị kết luận vi phạm (`ViolationSidebar.check_violations`);
   5. vẽ vùng, khung xe, thanh bên → khung hình của video kết quả.
4. **`utils/traffic_violation.py`**: trái tim của hệ thống. Mỗi xe đi qua các trạng thái
   `APPROACHING` (trong làn chờ) → `OBSERVING` (đã qua vạch, chờ xem đi hướng nào) →
   `VIOLATION` / `LEGITIMATE` / `LEGAL_PASS`. Sơ đồ ở đầu file, chi tiết ở `utils/traffic_violation.md`.
5. Các trang web chỉ **đọc lại** kết quả trong CSDL: `api/violations.py` (danh sách, duyệt, xuất báo cáo),
   `api/statistics.py`, `api/locations.py` (địa điểm + vẽ vùng).

### Quy tắc vượt đèn đỏ

Mỗi địa điểm phải **vẽ vùng giám sát** trên một khung hình của camera ở trang *Địa điểm → Vẽ vùng* trước khi phân
tích video: **làn chờ** (xe nào được theo dõi), **lối ra** rẽ trái / đi thẳng / rẽ phải và **ROI đèn tín hiệu**
(khung ôm sát từng cột / bóng đèn, chọn loại *đèn tròn* hoặc *mũi tên* và gán các lối ra đèn đó điều khiển; mỗi lối
ra phải có ít nhất một đèn). Màu đèn đọc trực tiếp từ điểm ảnh trong ROI; trên video kết quả viền ROI đèn đổi màu
theo đèn, lối ra tô màu theo đèn của hướng đó. Chi tiết thuật toán: [utils/traffic_violation.md](utils/traffic_violation.md).

Chỉ xét xe đi từ vùng làn chờ ra giao lộ. Mép trên của làn chờ chính là vạch dừng (phải vẽ đúng trên vạch sơn):
không dùng AI phát hiện vạch, xe **rời khỏi làn chờ** là đã qua vạch. Hướng đi xác định theo vùng, **vùng rẽ được ưu tiên**: xe vào vùng
Rẽ trái / Rẽ phải là rẽ; xe đi hết vùng Đi thẳng (phần giao lộ phía trước) mà không vào vùng rẽ là đi thẳng. Hướng
đi được đối chiếu với **đèn tại lúc xe qua vạch**; đèn mới chuyển đỏ sau khi xe đã vào giao lộ không tạo vi phạm.

- Mỗi hướng theo các đèn được gán cho lối ra đó: **mũi tên đang sáng thì theo mũi tên**, mũi tên tắt thì theo đèn tròn.
- Hướng bị cấm khi đèn của hướng đó **đỏ** (vàng không phạt).
- Qua vạch khi đèn đỏ rồi đứng yên quá 5 giây: lỗi *không dừng đúng vạch*.
- Xe mất dấu trước khi vào vùng ra: chỉ kết luận vi phạm khi đèn lúc qua vạch cấm **mọi** hướng.

Lần phân tích bị huỷ, thất bại hoặc gián đoạn (tắt server) sẽ bị xoá kết quả dở dang; chỉ giữ bản ghi trong lịch sử.
