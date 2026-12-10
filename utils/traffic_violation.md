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

Cần làn chờ và ít nhất một vùng ra. Không dùng AI phát hiện vạch dừng: vạch dừng chính là mép trên của làn chờ.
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

| Hướng | Cấm khi | Được phép khi |
|---|---|---|
| Đi thẳng | đèn tròn đỏ | mọi trường hợp khác (vàng không phạt) |
| Rẽ trái / phải | mũi tên đỏ của hướng đó; hoặc không có mũi tên và đèn tròn đỏ | mũi tên xanh của hướng đó |

## 3. Trường hợp đặc biệt

| Tình huống | Kết luận |
|---|---|
| Qua vạch khi đèn tròn đỏ rồi đứng yên (đi < 15 px) quá 5 giây | Vi phạm *không dừng đúng vạch* |
| Mất dấu trong vùng Đi thẳng, đã ra khỏi làn chờ ≥ 1,5 thân xe | Đi thẳng |
| Mất dấu khi chưa rõ hướng (thường ngay sát vạch, giữa đám xe máy) | Chỉ vi phạm nếu đèn lúc qua vạch **cấm mọi hướng** có vùng ra, ví dụ đèn đỏ không có mũi tên xanh. Ngược lại không kết luận |

Đã thử và bỏ hai cách vì phạt oan xe đang rẽ trên 4 video mẫu: coi "mất dấu trong vùng Đi thẳng" là đi thẳng bất kể
đi được bao xa, và đoán hướng theo "vùng gần nhất".

## 4. Đèn tín hiệu ổn định (`_smooth_lights`)

Mô hình đèn hay nhận nhầm 1–2 khung (lúc đèn LED chuyển màu) và hay bỏ sót một bóng đèn vài khung:

- Ngưỡng tin cậy 0,5: bóng tối lúc chuyển màu bị nhận nhầm thành đỏ chỉ đạt 0,25–0,37.
- Một màu phải thấy ≥ 3 lần trong 0,5 giây mới được tính.
- Mỗi bóng đèn (tròn / mũi tên trái / mũi tên phải) tạm không thấy vẫn giữ màu cuối trong 5 giây. Trong cùng một
  bóng, màu thấy ổn định gần nhất thắng (đèn vừa đổi màu).

## 5. Tham số (đầu file)

| Tên | Giá trị | Ý nghĩa |
|---|---|---|
| `LIGHT_CONF_THRESH` | 0,5 | độ tin cậy tối thiểu của đèn |
| `LIGHT_CONFIRM_SEC`, `LIGHT_CONFIRM_HITS` | 0,5 s, 3 | chống nhận nhầm đèn thoáng qua |
| `LIGHT_HOLD_SEC` | 5 s | giữ màu bóng đèn tạm không thấy |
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
tracker.update(frame_idx, vehicle_boxes, vehicle_names, traffic_light_boxes, light_names)  # mỗi khung hình
tracker.plate_candidates(vehicle_boxes)                # xe ở làn chờ / có thể / đã vi phạm -> đọc biển (tới khi chốt)
tracker.draw_visuals(frame, frame_idx)                 # vẽ các vùng, khung xe, bảng thống kê
tracker.forget_stale(frame_idx)                        # mỗi giây: bỏ xe đã rời khung hình > 10 s, trả về các ID
tracker.vehicles[track_id]                              # status, reason, bbox, class_name, direction
tracker.violation_count, tracker.legitimate_turn_count
```

`zones` lấy từ cột `locations.zones` (JSON, tọa độ tỉ lệ 0..1):
`{"bottom": [[x, y], ...], "left": [...], "straight": [...], "right": [...]}`. Hướng nào giao lộ không có thì bỏ trống.

## 7. Màu trên video kết quả

| Đối tượng | Màu |
|---|---|
| Vùng Đi thẳng / Rẽ trái / Rẽ phải | nền + viền theo đèn **hiện tại** của hướng đó: xanh (được đi), vàng (đèn vàng), đỏ (cấm), xám (chưa thấy đèn); không ghi chữ |
| Vùng Làn chờ | viền xanh ngọc, không tô nền, không ghi chữ |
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
