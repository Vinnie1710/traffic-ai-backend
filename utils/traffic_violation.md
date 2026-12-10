# traffic_violation.py: phát hiện vượt đèn đỏ bằng các vùng vẽ sẵn

Tài liệu cho [traffic_violation.py](traffic_violation.py). Toàn bộ thuật toán nằm trong một lớp
`TrafficViolationTracker`.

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
| Mất dấu trong vùng Đi thẳng, đã ra khỏi làn chờ ≥ 1,5 thân xe | Đi thẳng |
| Mất dấu khi chưa rõ hướng (thường ngay sát vạch, giữa đám xe máy) | Chỉ vi phạm nếu đèn lúc qua vạch **cấm mọi hướng** có vùng ra, ví dụ đèn đỏ không có mũi tên xanh. Ngược lại không kết luận |

Đã thử và bỏ hai cách vì phạt oan xe đang rẽ trên 4 video mẫu: coi "mất dấu trong vùng Đi thẳng" là đi thẳng bất kể
đi được bao xa, và đoán hướng theo "vùng gần nhất".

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
tracker.vehicles[track_id]                              # status, reason, bbox, class_name, direction
tracker.violation_count, tracker.legitimate_turn_count
```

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
