# traffic_violation.py: phát hiện vượt đèn đỏ bằng các vùng vẽ sẵn

Tài liệu cho [traffic_violation.py](traffic_violation.py). Toàn bộ thuật toán nằm trong một lớp
`TrafficViolationTracker`. [Mục 9](#9-số-liệu-thử-nghiệm) ghi số liệu thử nghiệm của cả pipeline (luật vượt đèn,
đọc biển số, tốc độ): trong code chỉ ghi tham số làm gì, lý do chọn con số đó ghi ở đây.

## 1. Ý tưởng

Mỗi camera (mỗi địa điểm) có các vùng vẽ sẵn trên khung hình (trang *Phân tích video → Vẽ vùng*, hoặc
*Địa điểm → Vẽ vùng*):

| Vùng | Khóa JSON | Vai trò |
|---|---|---|
| Làn chờ (bắt buộc) | `bottom` | **Mép trên = vạch dừng.** Chỉ xe xuất hiện ở đây mới được theo dõi; loại vỉa hè, xe đỗ, làn ngược chiều |
| Đi thẳng | `straight` | Phần giao lộ ngay sau làn chờ mà xe đi qua |
| Rẽ trái | `left` | Lối ra bên trái, gồm cả quay đầu |
| Rẽ phải | `right` | Lối ra bên phải |
| ROI đèn tín hiệu | `lights` | Khung ôm sát từng cột / bóng đèn: loại (`round` đèn tròn, `arrow` mũi tên) + các vùng ra đèn đó điều khiển (`controls`) |

Cần làn chờ, ít nhất một vùng ra, và **mỗi vùng ra có ít nhất một ROI đèn** điều khiển. Không dùng AI phát hiện vạch dừng: vạch dừng chính là mép trên của làn chờ.
Một xe bị xét khi:

1. Xuất hiện trong **làn chờ** (vùng `bottom`).
2. **Qua vạch** = rời khỏi làn chờ: tâm đáy xe ở ngoài làn chờ quá 6 px trong 3 khung liên tiếp. Lúc này ghi
   lại **trạng thái đèn**.
3. **Xác định hướng, vùng rẽ được ưu tiên**:
   - vào vùng **Rẽ trái / Rẽ phải** (kể cả sau khi đã đi qua vùng Đi thẳng) → rẽ;
   - vào vùng **Đi thẳng** → chưa kết luận, xe có thể còn rẽ;
   - **đi hết vùng Đi thẳng** (ra khỏi vùng 0,5 s, không vào vùng rẽ) khi đã ra khỏi làn chờ ≥ 1,5 thân xe → đi thẳng.
4. So hướng đi với đèn lúc qua vạch, cho ra *vi phạm*, *rẽ hợp lệ* hoặc *đi thẳng hợp lệ*.

Dùng đèn **lúc qua vạch**, không dùng đèn hiện tại. Xe vào giao lộ lúc đèn xanh hoặc vàng, rồi đèn mới chuyển đỏ,
là hợp lệ.

```
APPROACHING ──qua vạch──▶ OBSERVING ──vào vùng rẽ / đi hết vùng thẳng──▶ VIOLATION / LEGITIMATE / LEGAL_PASS
(làn chờ)                 (đang ở giao lộ)
IGNORED: xe chưa từng vào làn chờ (hướng khác, vỉa hè, làn ngược chiều), không xét
```

"Thân xe" là chiều cao khung xe trên ảnh, nên ngưỡng tự co giãn theo khoảng cách tới camera. Trên 4 video mẫu:
xe đi thẳng thật đã đi ≥ 1,63 thân xe khi bị mất dấu; xe đang rẽ bị mất dấu giữa giao lộ chỉ 1,16–1,29 thân xe
(`STRAIGHT_MIN_LENGTHS = 1.5`).

## 2. Luật đèn

Không dùng mô hình nhận diện đèn. Màu từng ROI đèn đọc từ điểm ảnh (`LightReader`, `classify_light`), trên khung
**gốc** (đèn ở xa chỉ vài chục điểm ảnh trên khung 720p): điểm ảnh *sáng* (V ≥ 170) và *đậm màu* (S ≥ 80) được
đếm theo dải sắc độ đỏ (H 0–8, 165–179), vàng (9–32), xanh (40–100); màu nhiều nhất phải chiếm ≥ 3% diện tích ROI,
ít hơn là đèn tắt. Thử trên 1phut.mov, 5 cột đèn, 20 s đầu: mốc đổi màu lệch ≤ 0,1 s so với mô hình đèn cũ.

Màu của mỗi **hướng** lấy từ các ROI đèn gán cho vùng ra đó:

1. có **mũi tên** đang sáng → theo mũi tên;
2. không thì theo **đèn tròn**;
3. nhiều đèn cùng loại: có đỏ → đỏ, rồi xanh, rồi vàng. Không đèn nào sáng → chưa biết (không phạt).

Hướng **bị cấm khi màu của hướng đó là đỏ**; vàng không phạt (không đo được quãng phanh). Ví dụ 1phut.mov: mũi tên
rẽ phải chỉ sáng xanh nhấp nháy trong pha đỏ, pha xanh thì tắt → hướng rẽ phải theo đèn tròn.

## 3. Trường hợp đặc biệt

| Tình huống | Kết luận |
|---|---|
| Qua vạch khi đèn hướng đi thẳng đỏ (giao lộ không có vùng Đi thẳng: mọi hướng đỏ) rồi đứng yên (đi < 15 px) quá 5 giây | Vi phạm *không dừng đúng vạch* |
| Dừng **đè lên vạch**: bánh sau còn trong làn chờ nhưng đầu xe đã lố qua vạch dừng > 6 px rồi đứng yên quá 5 giây, đèn lúc đầu xe lố vạch như dòng trên | Vi phạm *không dừng đúng vạch* (`_check_front_over`) |
| Mất dấu trong vùng Đi thẳng, đã ra khỏi làn chờ ≥ 1,5 thân xe | Đi thẳng |
| Mất dấu khi chưa rõ hướng (thường ngay sát vạch, giữa đám xe máy) | Chỉ vi phạm nếu đèn lúc qua vạch **cấm mọi hướng** có vùng ra, ví dụ đèn đỏ không có mũi tên xanh. Ngược lại không kết luận |

Đã thử và bỏ hai cách vì phạt oan xe đang rẽ trên 4 video mẫu: coi "mất dấu trong vùng Đi thẳng" là đi thẳng bất kể
đi được bao xa, và đoán hướng theo "vùng gần nhất".

Camera nhìn từ phía sau xe nên **đáy khung xe là bánh sau**: "qua vạch" theo đáy khung nghĩa là cả xe đã qua vạch.
Xe dừng với bánh sau đúng trên vạch và cả thân xe lố qua vạch (1phut.mov: xe máy 33B-1111 suốt pha đỏ) không bao giờ
"qua vạch" theo cách này, nên lỗi dừng sai vạch xét thêm **đầu xe**: ước lượng bằng đáy khung dịch lên 1/4 chiều cao
khung, đo khoảng vượt qua **đường vạch dừng** (cạnh trên làn chờ, chỉ trong bề ngang vạch: xe sát lề hay dải phân cách
không bị tính). Xe máy nhìn từ sau dài ~1/4 chiều cao khung; ô tô, xe buýt dài hơn nên ước lượng ngắn hơn thực tế, chỉ
làm luật khó bắt hơn chứ không phạt oan.

## 4. Đèn tín hiệu ổn định (`_update_lights`)

Đèn LED nhấp nháy theo nguồn điện nên có khung chụp trúng lúc bóng tắt; lúc chuyển màu có 1–2 khung lẫn màu:

- Một màu phải đọc ra ≥ 3 lần trong 0,5 giây mới được tính.
- Mỗi ROI đèn tạm tối (nhấp nháy, bị xe cao che) vẫn giữ màu cuối trong 5 giây. Màu thấy ổn định gần nhất thắng
  (đèn vừa đổi màu).

## 5. Tham số (đầu file)

| Tên | Giá trị | Ý nghĩa |
|---|---|---|
| `LIGHT_CONFIRM_SEC`, `LIGHT_CONFIRM_HITS` | 0,5 s, 3 | chống đọc nhầm màu đèn thoáng qua |
| `LIGHT_HOLD_SEC` | 5 s | giữ màu ROI đèn tạm tối |
| `LIGHT_MIN_V`, `LIGHT_MIN_S`, `LIGHT_MIN_AREA` | 170, 80, 3% | điểm ảnh đèn đang sáng; diện tích tối thiểu của màu |
| `LINE_BAND_PX` | 6 px | tâm đáy xe phải ra ngoài làn chờ quá 6 px mới tính là đã ra (chống rung khung) |
| `CROSS_CONFIRM_FRAMES` | 3 | số khung liên tiếp ở ngoài làn chờ để xác nhận đã qua vạch |
| `STILL_PX` | 15 px | đi chưa tới mức này sau 5 s = đứng yên |
| `LEAVE_CONFIRM_SEC` | 0,5 s | ra khỏi vùng Đi thẳng bao lâu thì tính là đã đi hết vùng |
| `STRAIGHT_MIN_LENGTHS` | 1,5 | phải ra khỏi làn chờ bao nhiêu thân xe mới chốt "đi thẳng" |
| `FRONT_LENGTH_FRAC` | 0,25 | đầu xe = đáy khung xe dịch lên 1/4 chiều cao khung (camera nhìn từ phía sau: đáy khung là bánh sau) |
| `LOST_SEC` | 1 s | không thấy xe 1 s = mất dấu |
| `FORGET_SEC` | 10 s | không thấy xe 10 s: bỏ khỏi bộ nhớ (`forget_stale`, video dài không phình RAM) |

## 6. Giao diện với phần còn lại

```python
tracker = TrafficViolationTracker(fps, zones, frame_size=(1280, 720), observe_seconds=5.0)
reader = LightReader([lt["points"] for lt in zones["lights"]])    # đọc màu các ROI đèn
tracker.update(frame_idx, vehicle_boxes, vehicle_names, light_colors=reader.read(orig_frame))  # mỗi khung hình
tracker.plate_candidates(vehicle_boxes)                # xe ở làn chờ / có thể / đã vi phạm -> đọc biển (tới khi chốt)
tracker.draw_visuals(frame, frame_idx)                 # vẽ các vùng, viền ROI đèn, khung xe, bảng thống kê
tracker.states, tracker.light_states                   # màu theo hướng đi / theo từng ROI đèn
tracker.forget_stale(frame_idx)                        # mỗi giây: bỏ xe đã rời khung hình > 10 s, trả về các ID
tracker.vehicles[track_id]                              # status, violation_type, reason, bbox, class_name, direction
tracker.violation_count, tracker.legitimate_turn_count
```

Xe bị kết luận vi phạm (`_mark_violation`) mang **mã loại vi phạm** `violation_type` (khai báo ở
`utils/labels.VIOLATION_TYPES`, lưu thành `violations.violation_type_id`) và **câu mô tả** `reason` (hiện trên thanh
bên video, lưu vào `violations.ai_reason`):

| Tình huống | `violation_type` | `reason` |
|---|---|---|
| Đi thẳng / rẽ trái / rẽ phải khi đèn hướng đó đỏ | `RED_LIGHT` | *Đi thẳng khi đèn đỏ*, *Rẽ trái khi đèn đỏ*, *Rẽ phải khi đèn đỏ* |
| Mất dấu khi đèn cấm mọi hướng | `RED_LIGHT` | *Vượt đèn đỏ (mất dấu)* |
| Qua vạch rồi đứng yên trong giao lộ | `STOP_LINE` | *Dừng quá vạch khi đèn đỏ* |
| Đầu xe đè lên vạch rồi đứng yên | `STOP_LINE` | *Dừng đè vạch khi đèn đỏ* |

Thêm loại vi phạm mới: khai báo mã trong `VIOLATION_TYPES` rồi gọi `self._mark_violation(v, "MA_MOI", "Câu mô tả")`.

`zones` lấy từ cột `locations.zones` (JSON, tọa độ tỉ lệ 0..1):
`{"bottom": [[x, y], ...], "left": [...], "straight": [...], "right": [...], "lights": [{"points": [[x, y], ...],
"kind": "round" | "arrow", "controls": ["left", "straight", "right"]}, ...]}`. Hướng nào giao lộ không có thì bỏ trống.

## 7. Màu trên video kết quả

| Đối tượng | Màu |
|---|---|
| Vùng Đi thẳng / Rẽ trái / Rẽ phải | nền + viền theo đèn **hiện tại** của hướng đó: xanh (được đi), vàng (đèn vàng), đỏ (cấm), xám (chưa thấy đèn); không ghi chữ |
| Vùng Làn chờ | viền xanh ngọc, không tô nền, không ghi chữ |
| ROI đèn tín hiệu | viền theo màu đèn **đang sáng** (đã làm mượt): đỏ / vàng / xanh, xám khi chưa đọc được màu |
| Khung xe ở làn chờ | xám mảnh |
| Khung xe đã qua vạch, chưa vào vùng ra | vàng |
| Khung xe trong vùng ra / đã kết luận | **xanh** nếu hướng đó được phép, **đỏ** nếu bị cấm |

Khung xe tô theo đèn **lúc xe qua vạch** (giống luật kết luận vi phạm), nên khung đỏ luôn khớp vi phạm được ghi;
nền vùng tô theo đèn **hiện tại**. Vì vậy xe vào giao lộ lúc đèn xanh rồi đèn mới chuyển đỏ sẽ có khung xanh trong
vùng nền đỏ, đúng luật. Xe trong vùng Đi thẳng mà sau đó rẽ thì khung đổi theo vùng rẽ.

## 8. Cách vẽ vùng tốt

- Làn chờ: bao các làn của hướng camera giám sát; **mép trên vẽ đúng trên vạch dừng sơn trên đường**. Mép trên
  vẽ cao hơn vạch thì xe dừng lố vạch vài px vẫn bị coi là còn trong làn chờ (thử trên video mẫu: mép trên cao hơn
  vạch ~8 px làm sót 4 xe "qua vạch rồi đứng yên"). Không lấy vỉa hè, làn ngược chiều.
- Đi thẳng: phần giao lộ ngay sau làn chờ, theo hướng đường đi thẳng.
- Rẽ trái / Rẽ phải: lối ra hai bên, vẽ **sát hoặc chồng nhẹ lên cạnh vùng Đi thẳng**. Nếu có khe hở, xe rẽ đi qua
  khe hở dễ bị mất dấu trước khi tới vùng rẽ (trình vẽ có cảnh báo). Vùng rẽ được ưu tiên nên chồng lên vùng Đi
  thẳng không sao; chỉ làn chờ là không được chồng lên vùng khác.
- ROI đèn: vẽ **ôm sát mặt đèn** (bóng đèn / cụm mũi tên), không lấy trời, tán cây, biển báo phía sau — chỗ sáng
  màu đỏ / vàng / xanh khác trong ROI có thể bị đọc nhầm là đèn. Mỗi bóng đèn có ý nghĩa khác nhau vẽ một ROI riêng
  (đèn tròn, mũi tên trái, mũi tên phải) rồi gán đúng vùng ra: đèn tròn thường điều khiển mọi hướng, mũi tên chỉ
  hướng của nó.

## 9. Số liệu thử nghiệm

Đo trên các video mẫu (`1phut.mov`: ngã tư ở Hà Đông, `30giay.mov`, ...) khi chọn tham số. Trong code chỉ ghi tham số
làm gì; lý do chọn con số đó ghi ở đây.

### Luật vượt đèn (`utils/traffic_violation.py`)

| Lựa chọn | Số liệu |
|---|---|
| Ngưỡng đèn sáng `LIGHT_MIN_V = 170`, `LIGHT_MIN_S = 80` | 1phut.mov, 20 s đầu, 5 cột đèn: mốc đổi màu lệch ≤ 0,1 s so với mô hình YOLO nhận diện đèn trước đây. Chặt hơn (V ≥ 230) bỏ sót đèn đỏ nhấp nháy; lỏng hơn dễ lẫn tán cây, biển báo phía sau |
| `STRAIGHT_MIN_LENGTHS = 1.5` | 4 video mẫu: xe đi thẳng thật mất dấu sau ≥ 1,63 thân xe; xe đang rẽ bị mất dấu giữa giao lộ chỉ 1,16–1,29 thân xe |
| `TURN_ADJACENT_LENGTHS = 1.0` | 1phut.mov: xe máy rẽ trái khi mũi tên trái đỏ, ra khỏi vùng Đi thẳng ở cuối dải phân cách, khuất sau cột cầu khi còn cách vùng Rẽ trái 3 px. Chưa có luật này thì xe bị ghi "mất dấu, chưa rõ hướng" và không bị phạt |
| `FRONT_LENGTH_FRAC = 0.25` (đầu xe đè vạch) | 1phut.mov: xe máy 33B-1111 dừng với bánh sau đúng trên vạch, cả thân xe lố qua vạch suốt pha đỏ; chỉ xét bánh sau thì xe chưa từng "qua vạch" nên bị bỏ sót. 1/4 là độ dài thân xe máy nhìn từ sau so với chiều cao cả người lẫn xe; ô tô, xe buýt dài hơn nên ước lượng ngắn hơn thực tế, chỉ làm luật khó bắt hơn chứ không phạt oan |
| Không nối lại ID khi ByteTrack đổi ID xe bị che | 1phut.mov, 30giay.mov: không đổi kết luận nào mà còn nối nhầm sang xe khác (hồ sơ vi phạm mang biển số, ảnh của người khác) |
| Đọc biển từ lúc xe còn ở làn chờ (`plate_candidates`) | Chỉ đọc sau khi xe qua vạch thì xe đã xa camera: 1phut.mov biển `29V1-48985` bị đọc thành `SC14401` |
| Vùng rẽ cách vùng Đi thẳng ≤ 2% khung hình (cảnh báo khi vẽ, `MAX_TURN_GAP` ở frontend) | 4 video mẫu: có khe hở thì bỏ sót các xe rẽ trái khi đèn đỏ (xe mất dấu trong khe trước khi tới vùng rẽ) |

### Đọc biển số (`utils/plate_reader.py`, `models/ocr.py`)

| Lựa chọn | Số liệu |
|---|---|
| Dò biển trên vùng đuôi xe của khung gốc, không dò trên cả khung 720p | 1phut.mov, 2015 lượt đọc: dò trên cả khung chỉ thấy biển ở 21% lượt, 95% lượt dùng ảnh dò ở đuôi xe. Bỏ dò cả khung đỡ ~20 ms mỗi khung |
| Dò biển riêng từng xe, không gộp lô | 1phut.mov, 20 s đầu: gộp lô 68/90 xe ra đúng biển, chạy riêng 86/90; gộp lô cũng không nhanh hơn |
| `PLATE_READS_PER_SEC = 8` | Mỗi lượt đọc phải chạy lại mô hình dò biển, ~11 ms / xe |
| `SETTLE_VOTES = 3` | Không chốt thì xe chờ đèn đỏ bị đọc trung bình 54 lần (tối đa 458) dù biển không đổi. 109 xe của 1phut.mov (20 s đầu): 45 xe chốt sớm, 42 xe ra đúng biển như khi đọc hết; 1 xe chốt được biển đúng định dạng trong khi đọc hết lại ra chuỗi rác; 2 xe lệch 1–2 ký tự (không rõ bên nào đúng) |
| Mô hình OCR cct-s-v2-global | 33 biển có đáp án (video mẫu): đọc đúng hoàn toàn 85%, đúng 96% ký tự. Đọc chung 1 lần: ~12 ms cho tới 8 biển trên GPU |

### Tốc độ và bộ nhớ

| Lựa chọn | Số liệu |
|---|---|
| CUDA Graph (`models/runtime.py`) | Trên Windows, chi phí CPU khởi chạy từng phép tính của YOLO26m ~10 ms / lần chạy, gấp đôi khi CPU bận giải mã video 4K. 1phut.mov: 12,8 → 16,8 khung/giây; mọi phiếu biển số, kết luận vi phạm giống hệt chạy thường |
| `MAX_GRAPHS = 48` (`models/license_plate.py`) | 1phut.mov: vùng đuôi xe có 33 kích thước khác nhau (cạnh dài luôn 640); mỗi graph sau graph đầu tiên ~10 MB |
| Xử lý ở 1280×720 (`PROCESS_SIZE`) | Nhanh hơn ~5 lần so với 4K |
| `VIDEO_DECODE_THREADS = 2` | Video 4K H.265: số luồng mặc định tốn ~700 MB, 2 luồng ~170 MB |
| `PREFETCH_DEPTH = 3` | Mỗi khung 4K chuẩn bị sẵn ~28 MB (khung gốc + khung 720p) |
| Giải mã ở luồng nền (`FramePrefetcher`) | Giải mã + chuẩn bị khung ~45 ms / khung với video 4K HEVC |
| Ghi video ở luồng nền (`FrameWriter`) | Nén ~1,3 ms / khung; mã hoá 1 ảnh xem trực tiếp 5–10 ms |
| Chép khung xe về CPU 1 lần (`TrafficPipeline.process`) | ~55 xe × vài lần đọc mỗi xe: luật vượt đèn 5,3 ms → 0,5 ms mỗi khung |
| Thanh bên chỉ vẽ lại khi nội dung đổi (`ViolationSidebar.render`) | Vẽ chữ ~7 ms / khung; ảnh ra giống hệt vẽ lại mọi khung |
| Nạp trước mô hình (`warm_up`) | Nạp mô hình 6,5 s, khung đầu 1,4 s, nạp OCR ~2 s |
| `OPENBLAS_NUM_THREADS=1` (`server.py`, `main.py`) | Máy 20 luồng: ~620 MB mỗi tiến trình → ~9 MB |
| Chỉ theo dõi thư mục code khi tự khởi động lại (`server.py`) | Không giới hạn thì uvicorn quét ~9.200 file .py (.venv, ban-cu) mỗi 0,25 s, bận ~0,5–0,8 nhân CPU |
