# traffic_violation.py — đầu vào, đầu ra của từng hàm

Tài liệu này giúp đọc [traffic_violation.py](traffic_violation.py). Mỗi hàm được mô tả theo cùng một khuôn:
**nhận gì → trả gì → thay đổi gì trong `self`**.

## Mục lục

1. [Bức tranh tổng thể](#1-bức-tranh-tổng-thể)
2. [Các cấu trúc dữ liệu dùng chung](#2-các-cấu-trúc-dữ-liệu-dùng-chung)
3. [Hàm độc lập](#3-hàm-độc-lập)
4. [Lớp `TrafficViolationTracker` — hàm gọi từ bên ngoài](#4-lớp-trafficviolationtracker--hàm-gọi-từ-bên-ngoài)
5. [Lớp `TrafficViolationTracker` — hàm nội bộ](#5-lớp-trafficviolationtracker--hàm-nội-bộ)
6. [Gợi ý thứ tự đọc code](#6-gợi-ý-thứ-tự-đọc-code)

---

## 1. Bức tranh tổng thể

Mỗi frame video, [pipeline.py](pipeline.py) gọi tracker theo thứ tự sau:

```python
# 1. Cập nhật trạng thái (hàm chính)
self.tracker.update(
    frame_idx=frame_idx,
    vehicle_boxes=vehicle.boxes, vehicle_names=vehicle.names,
    traffic_light_boxes=light.boxes, light_names=light.names,
    stopline_bbox=self.active_stopline, stopline_segment=self.stopline_segment,
)

# 2. Lấy các xe được nhận diện để đọc biển số
rec_boxes = self.tracker.get_recognized_boxes(vehicle.boxes)

# 3. Sidebar đọc self.tracker.vehicles để lưu vi phạm

# 4. Vẽ kết quả lên frame
frame = self.tracker.draw_visuals(frame, frame_idx, extra_lines=[...])
```

Bên trong `update()`, dữ liệu chảy như sau:

```mermaid
flowchart TD
    A[Box đèn YOLO] --> B[parse_traffic_lights]
    B --> C{Frame có thấy đèn?}
    C -- có --> D[light_state mới, lưu vào _held_lights]
    C -- không, mất ≤ 1 s --> E[dùng lại _held_lights]
    F[Box xe + track_id] --> G["điểm (cx, y2) đáy xe"]
    H[Vạch dừng] --> I[signed_distance]
    G --> I
    I --> J{ROI TOP / BOTTOM}
    J --> K[cập nhật vehicles id: status]
    K -- "ở TOP ≥ 3 frame" --> L[OBSERVING + chụp đèn lúc qua vạch]
    L --> M[_add_lane_line → _update_vanishing_point]
    L --> N[Mỗi frame: tính dx, forward_depth, _lane_offset]
    N -- đủ căn cứ --> O[_resolve]
    O --> P[straight_allowed / turn_allowed]
    P -- bị cấm --> Q[_mark_violation]
    P -- được phép --> R[LEGITIMATE / LEGAL_PASS]
```

---

## 2. Các cấu trúc dữ liệu dùng chung

Hầu hết hàm trao đổi với nhau qua 4 cấu trúc dưới đây. Hiểu chúng là hiểu được 80% code.

### 2.1. Box của Ultralytics: `traffic_light_boxes` và `vehicle_boxes`

Cả hai là thuộc tính `.boxes` của kết quả YOLO, kiểu `ultralytics.engine.results.Boxes`. Pipeline lấy chúng như sau:

```python
light   = detect_traffic_light(frame)[0]        # model.predict(conf=0.25), KHÔNG tracking
vehicle = detect_vehicle(frame, track=True)[0]  # model.track(), có track_id

traffic_light_boxes = light.boxes     # Boxes, N đèn
light_names         = light.names     # dict id lớp -> tên lớp
vehicle_boxes       = vehicle.boxes   # Boxes, M xe
vehicle_names       = vehicle.names
```

Tọa độ tính theo ảnh đã resize về **1280×720** (`PROCESS_SIZE` trong pipeline), gốc `(0, 0)` ở góc trên trái, y tăng xuống dưới.

#### Cả đối tượng `Boxes` (N box)

Bên trong là các tensor PyTorch, mỗi hàng là một box:

| Thuộc tính | Shape | Kiểu | Ý nghĩa |
|---|---|---|---|
| `boxes.xyxy` | `(N, 4)` | float | `[x1, y1, x2, y2]`: góc trên trái, góc dưới phải, pixel |
| `boxes.conf` | `(N,)` | float | độ tin cậy 0..1 |
| `boxes.cls` | `(N,)` | float | id lớp (số nguyên lưu dạng float, ví dụ `4.`) |
| `boxes.id` | `(N,)` hoặc `None` | float | track_id. **Box đèn luôn là `None`** vì model đèn không chạy tracking |
| `len(boxes)` | | int | N, số box |

Không phát hiện được gì thì `len(boxes) == 0`. Code cũng chấp nhận `None` hoặc list rỗng.

#### Một box khi lặp `for box in boxes`

Mỗi `box` vẫn là `Boxes`, nhưng chỉ có 1 hàng, nên code phải lấy phần tử `[0]`:

| Cách đọc trong code | Shape gốc | Kết quả |
|---|---|---|
| `box.xyxy[0].tolist()` | `(1, 4)` | `[x1, y1, x2, y2]`, ví dụ `[612.4, 88.1, 631.9, 140.7]` |
| `float(box.conf[0])` | `(1,)` | ví dụ `0.87` |
| `int(box.cls[0])` | `(1,)` | ví dụ `4` → tra `names[4]` = `"red_light"` |
| `int(box.id[0])` | `(1,)` | track_id, ví dụ `17` (chỉ có ở box xe) |

#### Model đèn: `traffic_light_boxes` và `light_names`

Mỗi box là **một bóng đèn hoặc một mũi tên đang sáng**. Một cột đèn có thể ra nhiều box, ví dụ đèn tròn đỏ và mũi tên xanh rẽ phải cùng lúc.

`light_names` của `weights_demo/dengiaothong.pt`:

```python
{0: 'green_left_arrow', 1: 'green_light', 2: 'green_right_arrow',
 3: 'red_left_arrow',   4: 'red_light',   5: 'red_right_arrow',
 6: 'yellow_left_arrow', 7: 'yellow_light', 8: 'yellow_right_arrow'}
```

Ví dụ một frame có 2 đèn:

```python
traffic_light_boxes.xyxy  # tensor([[612.4,  88.1, 631.9, 140.7],
                          #         [640.2,  90.3, 659.0, 112.5]])
traffic_light_boxes.conf  # tensor([0.87, 0.64])
traffic_light_boxes.cls   # tensor([4., 2.])   -> red_light, green_right_arrow
traffic_light_boxes.id    # None
```

`parse_traffic_lights()` chỉ dùng `conf` và `cls`, **bỏ qua tọa độ**: không quan tâm đèn nằm ở đâu, có bao nhiêu cột đèn. Nhãn nào xuất hiện (conf ≥ 0.25) là bật cờ nhãn đó.

#### Model xe: `vehicle_boxes` và `vehicle_names`

`vehicle_names` của `weights_demo/phuongtienmoi.pt`:

```python
{0: 'bicycle', 1: 'bus', 2: 'car', 3: 'motorcycle', 4: 'truck', 5: 'van'}
```

Khác với đèn, box xe **có `id`** (track_id giữ nguyên qua các frame cho cùng một xe). Box nào chưa được gán id (`box.id is None`) thì `update()` bỏ qua. `update()` dùng cả 4 trường: tọa độ để tính điểm đáy xe, `cls` để lấy tên loại xe, `id` để làm khóa trong `self.vehicles`.

### 2.2. `light_state` — trạng thái đèn

Trả về từ `parse_traffic_lights()`, được `straight_allowed()`, `turn_allowed()`, `_resolve()` dùng.

```python
{
    "red_light": True,          # đèn tròn đỏ
    "green_light": False,       # đèn tròn xanh
    "yellow_light": False,      # đèn tròn vàng
    "green_left_arrow": False,  "green_right_arrow": True,
    "red_left_arrow": False,    "red_right_arrow": False,
    "yellow_left_arrow": False, "yellow_right_arrow": False,
    "active_labels": ["red_light", "green_right_arrow"],  # các nhãn đang sáng
}
```

Tên khóa trùng với 9 tên lớp của model đèn (`weights_demo/dengiaothong.pt`, xem [2.1](#21-box-của-ultralytics-traffic_light_boxes-và-vehicle_boxes)). Nếu đổi model và tên lớp khác đi thì nhãn đó bị bỏ qua, không báo lỗi.

### 2.3. Vạch dừng: `stopline_bbox`, `stopline_segment` và `segment`

`update()` nhận vạch dừng ở 2 dạng. Cả hai đều do `StoplineStabilizer.update()` trong [ROI.py](ROI.py) trả về: `self.active_stopline, self.stopline_segment = self.stopline_stabilizer.update(frame, detected)`.

#### `stopline_bbox` — khung chữ nhật của vạch

```python
stopline_bbox = (x1, y1, x2, y2)   # tuple 4 số int, pixel
# ví dụ: (212, 398, 1105, 431)
```

| Phần tử | Ý nghĩa |
|---|---|
| `x1, y1` | góc **trên trái** của khung |
| `x2, y2` | góc **dưới phải** của khung |

- Luôn có `x1 ≤ x2`, `y1 ≤ y2` (stabilizer đã sắp lại).
- Gốc tọa độ `(0, 0)` ở góc trên trái ảnh, x tăng sang phải, **y tăng xuống dưới**.
- Đây là khung được làm mượt: median của tối đa 30 lần phát hiện gần nhất, làm tròn về int. Sau khi ổn định thì bị khóa cố định.
- Lấy từ model "Stop Line": pipeline chọn box có conf cao nhất trong các box có `y1` nằm trong khoảng 35–65% chiều cao ảnh.
- Là `None` nếu chưa từng phát hiện được vạch. Frame nào không thấy vạch thì dùng lại khung cũ.

#### `stopline_segment` — đoạn thẳng của vạch

```python
stopline_segment = ((xa, ya), (xb, yb))   # 2 điểm, số float, pixel
# ví dụ: ((212.0, 409.5), (1105.0, 420.0))
```

| Phần tử | Ý nghĩa |
|---|---|
| `(xa, ya)` | đầu trái của vạch. `xa` bằng `x1` của bbox |
| `(xb, yb)` | đầu phải của vạch. `xb` bằng `x2` của bbox |

- `ya`, `yb` là độ cao của vạch sơn thật ở hai đầu, ước lượng bằng `estimate_stopline_segment()` từ ảnh, nằm trong khoảng `y1..y2` của bbox. Vì vậy đoạn này có thể **nghiêng**, khớp với vạch trên ảnh tốt hơn bbox.
- Là `None` khi `stopline_bbox` là `None`.

#### `segment` — giá trị mà `update()` thực sự dùng

```python
segment = stopline_segment
if segment is None and stopline_bbox is not None:
    segment = horizontal_segment_from_bbox(stopline_bbox)
```

- Có `stopline_segment` → dùng luôn.
- Chỉ có `stopline_bbox` → lấy đường **nằm ngang qua tâm** khung:
  `((x1, (y1 + y2) / 2), (x2, (y1 + y2) / 2))`.
  Ví dụ bbox `(212, 398, 1105, 431)` → `((212.0, 414.5), (1105.0, 414.5))`.
- Cả hai đều `None` → `segment = None`, mọi xe bị coi là ngoài vùng giám sát (`IGNORED`), không phát hiện được vi phạm.

Hai điểm của `segment` chỉ dùng để xác định một **đường thẳng kéo dài hết khung hình**, không giới hạn trong khoảng `xa..xb`. Đường này chia ảnh thành 2 vùng:

| Vùng | Điều kiện | Ý nghĩa |
|---|---|---|
| ROI TOP | `signed_distance((cx, cy), segment) < -6` | đã qua vạch, nằm trong giao lộ |
| ROI BOTTOM | còn lại | làn đang tiến tới vạch |

`(cx, cy)` là **tâm cạnh đáy** của box xe: `cx = (x1 + x2) // 2`, `cy = y2`. Dùng đáy vì đó là điểm bánh xe chạm đường.

### 2.4. `self.vehicles[track_id]` — bản ghi một xe

Đây là "bộ nhớ" chính của tracker. Mỗi xe có một dict:

| Khóa | Kiểu | Ý nghĩa |
|---|---|---|
| `status` | str | một giá trị của `VehicleStatus` |
| `class_name` | str | tên loại xe, ví dụ `"car"` |
| `bbox` | `(x1, y1, x2, y2)` | box ở frame gần nhất |
| `last_frame` | int | frame cuối cùng thấy xe |
| `was_in_bottom` | bool | xe đã từng ở ROI BOTTOM chưa |
| `passed_stopline` | bool | đã xác nhận qua vạch chưa |
| `is_recognized` | bool | có được theo dõi và vẽ không. `True` khi xe từng ở ROI BOTTOM (kể cả lúc chưa qua vạch), `False` với xe `IGNORED` |
| `top_streak` | int | số frame liên tiếp đang ở TOP (chưa xác nhận qua vạch) |
| `cross_candidate` | `(frame, (cx, cy), light_state)` hoặc `None` | frame đầu tiên ở TOP của chuỗi hiện tại |
| `start_frame`, `start_pos` | int, `(x, y)` | frame và vị trí lúc qua vạch |
| `lights_at_crossing` | `light_state` | **đèn lúc qua vạch**, dùng để kết luận vi phạm |
| `direction` | str | `"UNKNOWN"`, `"RIGHT"`, `"LEFT"`, `"STRAIGHT"`, `"STRAIGHT_OR_LEFT"` |
| `reason` | str | câu giải thích trạng thái, hiện lên sidebar |
| `lost` | bool | (chỉ có khi xe mất dấu) đã xử lý mất dấu chưa |

### 2.5. `VehicleStatus` — các trạng thái

```
xe mới ở TOP ──► IGNORED ──(vào BOTTOM)──┐
xe mới ở BOTTOM ─────────────────────────┴─► APPROACHING ──(TOP ≥ 3 frame)──► OBSERVING
                                                                                │
                                ┌───────────────────────────────────────────────┤
                                ▼                     ▼                         ▼
                           VIOLATION             LEGITIMATE                LEGAL_PASS
                      (hướng bị cấm)        (rẽ được phép)        (đi thẳng khi đèn không đỏ)
```

| Trạng thái | Ý nghĩa | Có vẽ không |
|---|---|---|
| `IGNORED` | xe từ làn khác đi thẳng vào giao lộ, không theo dõi | không |
| `APPROACHING` | đang ở dưới vạch, tiến tới | có (khung xanh lá) |
| `OBSERVING` | đã qua vạch, đang đo quỹ đạo tối đa 5 s | có (vàng) |
| `VIOLATION` | vượt đèn đỏ | có (đỏ) |
| `LEGITIMATE` | rẽ hợp lệ | có (xanh ngọc) |
| `LEGAL_PASS` | đi thẳng hợp lệ | có (xanh) |

Ba trạng thái cuối không thay đổi nữa.

---

## 3. Hàm độc lập

### `parse_traffic_lights(traffic_light_boxes, class_names, conf_thresh=0.25)` — dòng 16

Chuyển kết quả YOLO của đèn thành dict bool dễ dùng.

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `traffic_light_boxes` | `Boxes` / list / `None` | `light.boxes` của model đèn, xem [2.1](#21-box-của-ultralytics-traffic_light_boxes-và-vehicle_boxes) |
| `class_names` | `dict[int, str]` | `light.names`, ví dụ `{4: 'red_light', 2: 'green_right_arrow', ...}` |
| `conf_thresh` | float | bỏ box có conf thấp hơn ngưỡng này |

**Trả về:** `light_state` (xem [2.2](#22-light_state--trạng-thái-đèn)). Không có box nào thì trả dict toàn `False` và `active_labels = []`.

**Không thay đổi gì** (hàm thuần).

```python
# boxes.cls  = tensor([4., 2.])     -> red_light, green_right_arrow
# boxes.conf = tensor([0.90, 0.10])
parse_traffic_lights(boxes, light.names)
# → red_light=True, green_right_arrow=False (conf 0.10 < 0.25), active_labels=["red_light"]
```

### `straight_allowed(lights)` — dòng 70

| Đầu vào | Trả về |
|---|---|
| `lights`: `light_state` | `bool`: `True` nếu được đi thẳng |

Luật: chỉ cấm khi có `red_light`. Mũi tên đỏ chỉ cấm hướng rẽ của nó, không cấm đi thẳng.

```python
straight_allowed({"red_light": True})                        # False
straight_allowed({"red_light": False, "red_left_arrow": True})  # True
straight_allowed({})                                          # True (không thấy đèn → không đủ căn cứ phạt)
```

### `turn_allowed(lights, direction)` — dòng 75

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `lights` | `light_state` | |
| `direction` | `"LEFT"` hoặc `"RIGHT"` | giá trị khác `"LEFT"` đều được coi là phải |

**Trả về:** `bool`. Xét theo thứ tự, gặp điều kiện nào trước thì dừng:

1. Có mũi tên **xanh** hướng đó → `True`
2. Có mũi tên **đỏ** hướng đó → `False` (kể cả khi đèn tròn xanh)
3. Còn lại → `not red_light`

```python
turn_allowed({"red_light": True, "green_right_arrow": True}, "RIGHT")  # True
turn_allowed({"green_light": True, "red_left_arrow": True}, "LEFT")    # False
turn_allowed({"red_light": True}, "LEFT")                              # False
```

---

## 4. Lớp `TrafficViolationTracker` — hàm gọi từ bên ngoài

### `__init__(fps=30.0, observe_seconds=5.0, deep_threshold_px=150, history_len=90, line_band_px=6, cross_confirm_frames=3, straight_depth_px=60, right_guard_px=20)` — dòng 92

Lưu các ngưỡng và tạo bộ nhớ rỗng. Pipeline tạo bằng `TrafficViolationTracker(fps=fps, observe_seconds=5.0, deep_threshold_px=150)`.

| Tham số | Mặc định | Dùng để |
|---|---|---|
| `fps` | 30 | đổi giây ra số frame |
| `observe_seconds` | 5.0 | thời gian theo dõi tối đa sau khi qua vạch |
| `deep_threshold_px` | 150 | tiến sâu ≥ 150 px mà không rẽ → chắc chắn đi thẳng |
| `history_len` | 90 | số điểm quỹ đạo tối đa lưu cho mỗi xe |
| `line_band_px` | 6 | phải ở trên vạch quá 6 px mới tính là TOP (chống rung) |
| `cross_confirm_frames` | 3 | số frame liền ở TOP để xác nhận đã qua vạch |
| `straight_depth_px` | 60 | độ sâu tối thiểu để kết luận đi thẳng theo quỹ đạo |
| `right_guard_px` | 20 | độ lệch phải tối thiểu so với hướng làn để tính là rẽ phải |

**Thuộc tính được tạo ra** (sau này các hàm khác đọc và ghi):

| Thuộc tính | Kiểu | Ý nghĩa |
|---|---|---|
| `max_observe_frames` | int | `fps × observe_seconds` (ít nhất 20) |
| `lost_frames` | int | mất dấu bao nhiêu frame thì coi là mất hẳn (ít nhất 31) |
| `light_hold_frames` | int | giữ đèn cũ bao lâu khi không thấy đèn (1 s) |
| `vehicles` | `dict[int, dict]` | bản ghi từng xe, xem [2.4](#24-selfvehiclestrack_id--bản-ghi-một-xe) |
| `trajectories` | `dict[int, deque[(x, y, frame)]]` | quỹ đạo **sau** vạch |
| `approach_paths` | `dict[int, deque[(x, y)]]` | quỹ đạo **trước** vạch, dùng để ước lượng làn |
| `lane_lines` | `deque[(vx, vy, x0, y0)]` | các đường làn đã fit (tối đa 60) |
| `vanishing_point` | `(x, y)` hoặc `None` | điểm tụ của các làn |
| `violation_count`, `violation_ids` | int, set | số xe vi phạm (mỗi id chỉ đếm 1 lần) |
| `legitimate_turn_count`, `legitimate_right_count`, `legitimate_left_count`, `legitimate_ids` | int, set | số xe rẽ hợp lệ |

### `update(frame_idx, vehicle_boxes, vehicle_names, traffic_light_boxes, light_names, stopline_bbox, stopline_segment=None)` — dòng 171

**Hàm chính, gọi mỗi frame.**

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `frame_idx` | int | số thứ tự frame, phải tăng dần |
| `vehicle_boxes` | `Boxes` | `vehicle.boxes`, box xe **có track_id**, xem [2.1](#21-box-của-ultralytics-traffic_light_boxes-và-vehicle_boxes) |
| `vehicle_names` | `dict[int, str]` | `vehicle.names`, ví dụ `{2: 'car', 3: 'motorcycle', ...}` |
| `traffic_light_boxes` | `Boxes` | `light.boxes`, box đèn, không có id |
| `light_names` | `dict[int, str]` | `light.names`, ví dụ `{4: 'red_light', ...}` |
| `stopline_bbox` | `(x1, y1, x2, y2)` int hoặc `None` | khung vạch dừng đã ổn định, xem [2.3](#23-vạch-dừng-stopline_bbox-stopline_segment-và-segment) |
| `stopline_segment` | `((xa, ya), (xb, yb))` float hoặc `None` | đoạn vạch (có thể nghiêng), ưu tiên hơn bbox, xem [2.3](#23-vạch-dừng-stopline_bbox-stopline_segment-và-segment) |

**Trả về:** `light_state` của frame này. Nếu frame không thấy đèn nhưng mới mất chưa quá 1 s thì trả đèn cũ.

**Thay đổi trong `self`:** cập nhật `vehicles`, `trajectories`, `approach_paths`, `lane_lines`, `vanishing_point`, các bộ đếm. Kết quả chính nằm ở đây, không ở giá trị trả về: bên ngoài đọc `tracker.vehicles[id]["status"]` và `["reason"]`.

Các bước bên trong:

| Bước | Dòng | Làm gì |
|---|---|---|
| 1 | 191–195 | đọc đèn, giữ đèn cũ ≤ 1 s nếu frame không thấy đèn |
| 2 | 197–199 | chọn `segment` vạch dừng |
| 3 | 213–221 | với mỗi xe: tính `(cx, cy)` và xác định TOP/BOTTOM |
| 4 | 223–259 | xe mới → tạo bản ghi (BOTTOM: `APPROACHING`, TOP: `IGNORED`). Xe cũ → cập nhật bbox, `last_frame` |
| 5 | 263–270 | ở BOTTOM → ghi `approach_paths`. Xe `IGNORED` đi vào BOTTOM → đổi thành `APPROACHING` |
| 6 | 272–291 | ở TOP đủ 3 frame liền → `OBSERVING`, lưu `start_pos`, `lights_at_crossing`, gọi `_add_lane_line` |
| 7 | 293–310 | cập nhật `is_recognized`; xe đang theo dõi thì thêm điểm vào `trajectories` |
| 8 | 312–350 | xe `OBSERVING` → đoán hướng, đủ căn cứ thì gọi `_resolve` (xem bảng dưới) |
| 9 | 352–383 | xe `OBSERVING` mất dấu ≥ `lost_frames` → đoán hướng từ điểm cuối và gọi `_resolve` với ghi chú `"(mat dau)"` |

**Bước 8 — cách đoán hướng.** Trục Y của ảnh hướng xuống, nên đi vào giao lộ thì `cy` giảm:

```python
dx            = cx - start_x               # > 0: dạt sang phải
forward_depth = start_y - cy               # đã tiến sâu bao nhiêu pixel
lateral       = dx + 0.80 * forward_depth  # bù việc xe trôi ngang do phối cảnh
lane_offset   = self._lane_offset(...)     # độ lệch so với hướng làn (None nếu chưa có điểm tụ)
```

| Ưu tiên | Hướng | Điều kiện |
|---|---|---|
| 1 | `RIGHT` | `dx > 15` và `forward_depth ≥ 15` và (`lateral ≥ 40` hoặc `dx ≥ 45`) và (`lane_offset` là `None` hoặc `≥ 20`) |
| 2 | `LEFT` | (`forward_depth ≥ 20` và `lateral ≤ -50`) hoặc (`start_x ≤ 450` và `dx ≤ -50` và `forward_depth ≥ 15`) |
| 3 | `STRAIGHT` | không rẽ, và một trong: `forward_depth ≥ 60` với `|lateral| < 35` · `forward_depth ≥ 150` · hết 5 s với `forward_depth ≥ 25` · hết 5 s mà đèn lúc qua là đỏ |

Chưa thỏa điều kiện nào thì xe vẫn `OBSERVING`, frame sau xét lại.

> Lưu ý: `start_x ≤ 450` là số pixel viết cứng, phụ thuộc độ phân giải và góc camera.

### `is_vehicle_recognized(track_id)` — dòng 149

| Đầu vào | Trả về |
|---|---|
| `track_id`: int | `bool`: **giá trị** của `vehicles[track_id]["is_recognized"]`, `False` nếu chưa có xe này |

Không thay đổi gì.

Các bước:

1. `track_id` không có trong `self.vehicles` → trả `False`.
2. Ngược lại → trả **giá trị** của key `is_recognized` (không phải kiểm tra key có tồn tại). Key này luôn được tạo khi khởi tạo xe, nhưng giá trị có thể là `True` hoặc `False`.

Khi nào xe có `is_recognized = True`:

| Xe | `is_recognized` |
|---|---|
| Đang ở ROI BOTTOM, tiến tới vạch (`APPROACHING`) | `True` |
| Từng ở BOTTOM rồi qua vạch (`OBSERVING`, `VIOLATION`, `LEGITIMATE`, `LEGAL_PASS`) | `True` |
| Từ làn khác đi thẳng vào ROI TOP, chưa từng ở BOTTOM (`IGNORED`) | `False` |

Tóm lại: chỉ xe **từng xuất hiện ở ROI BOTTOM** mới được nhận diện. Xe `IGNORED` mà sau đó đi vào BOTTOM (khi chưa qua vạch) sẽ được đổi thành `APPROACHING` và `is_recognized = True` (dòng 267–270).

### `get_recognized_boxes(vehicle_boxes)` — dòng 159

| Đầu vào | Trả về |
|---|---|
| `vehicle_boxes`: `Boxes` / list / `None` | `list` các box mà `is_vehicle_recognized(id)` là `True`. Box không có id bị bỏ |

Không thay đổi gì. Pipeline dùng danh sách này để chỉ đọc biển số những xe từng ở ROI BOTTOM (đang tiến tới vạch hoặc đã qua vạch), bỏ qua xe từ làn khác.

### `draw_visuals(frame, frame_idx, extra_lines=None)` — dòng 479

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `frame` | `np.ndarray` (BGR, H×W×3) | ảnh để vẽ lên |
| `frame_idx` | int | để biết xe nào vừa thấy (chỉ vẽ box của xe thấy trong 2 frame gần nhất) |
| `extra_lines` | list tuple | dòng thêm vào bảng HUD, ví dụ `[("Không đội mũ bảo hiểm", 5, (r, g, b))]` |

**Trả về:** chính `frame` đó, đã vẽ thêm (vẽ trực tiếp lên mảng, không copy).

Vẽ 3 thứ: vết quỹ đạo, box và nhãn màu theo trạng thái, bảng HUD (gọi `_draw_hud`). Chỉ vẽ xe có `is_recognized = True`.

---

## 5. Lớp `TrafficViolationTracker` — hàm nội bộ

Các hàm bắt đầu bằng `_` chỉ được gọi bên trong lớp.

### `_add_lane_line(track_id, stopline_y)` — dòng 387

Gọi một lần khi xe vừa được xác nhận qua vạch.

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `track_id` | int | xe vừa qua vạch |
| `stopline_y` | số | tọa độ y lúc qua vạch, truyền tiếp cho `_update_vanishing_point` |

**Trả về:** `None`.

**Thay đổi:** lấy ra và xóa `approach_paths[track_id]`, fit một đường thẳng (`cv2.fitLine`) qua các điểm đó rồi thêm vào `lane_lines`, sau đó gọi `_update_vanishing_point`. Bỏ qua (không thêm) nếu quỹ đạo có < 15 điểm, trải dọc < 60 px, hoặc quá nghiêng (`|vx/vy| > 1.5`).

### `_update_vanishing_point(stopline_y)` — dòng 401

| Đầu vào | Trả về |
|---|---|
| `stopline_y`: số | `None` |

**Thay đổi:** `self.vanishing_point`. Tìm điểm gần tất cả các đường làn nhất (bình phương tối thiểu), loại các đường lệch nhiều (thường là xe chuyển làn) rồi tính lại, lặp 2 lần. Cần ≥ 3 đường. Chỉ nhận kết quả nếu điểm tụ nằm trên vạch ít nhất 50 px.

### `_lane_offset(start_x, start_y, dx, forward_depth)` — dòng 419

| Đầu vào | Ý nghĩa |
|---|---|
| `start_x, start_y` | vị trí lúc qua vạch |
| `dx, forward_depth` | độ dịch ngang và độ sâu hiện tại (như bước 8) |

**Trả về:** `float` hoặc `None`. Là độ dạt ngang (pixel, dương = sang phải) so với hướng làn của chính xe, tức đường từ `start_pos` đi về điểm tụ. `None` khi chưa có điểm tụ hoặc điểm tụ quá gần (`start_y - vp_y < 20`).

Không thay đổi gì. Mục đích: xe ở làn trái đi thẳng cũng trôi sang phải trên ảnh do phối cảnh. So với hướng làn thì độ trôi đó gần 0, nên không bị nhận nhầm là rẽ phải.

### `_resolve(track_id, v_info, direction, cross_lights, stood_still=False, note="")` — dòng 431

Chốt kết quả cho một xe.

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `track_id` | int | |
| `v_info` | dict | chính là `self.vehicles[track_id]` (sửa trực tiếp) |
| `direction` | str | `"RIGHT"`, `"LEFT"`, `"STRAIGHT"`, `"STRAIGHT_OR_LEFT"` |
| `cross_lights` | `light_state` | đèn **lúc qua vạch** |
| `stood_still` | bool | `True` nếu xe đứng yên sau vạch khi đèn đỏ (chỉ đổi câu lý do) |
| `note` | str | thêm vào cuối lý do, ví dụ `" (mat dau)"` |

**Trả về:** `None`.

**Thay đổi:** `v_info["direction"]`, `v_info["status"]`, `v_info["reason"]`, và các bộ đếm.

| `direction` | Kiểm tra bằng | Được phép → | Bị cấm → |
|---|---|---|---|
| `STRAIGHT`, `STRAIGHT_OR_LEFT` | `straight_allowed` | `LEGAL_PASS` | `_mark_violation` |
| `RIGHT`, `LEFT` | `turn_allowed` | `LEGITIMATE`, cộng `legitimate_*_count` một lần cho mỗi id | `_mark_violation` |

> Dùng đèn lúc qua vạch chứ không dùng đèn hiện tại: xe vào giao lộ khi đèn xanh/vàng, sau đó đèn mới chuyển đỏ, vẫn hợp lệ.

### `_mark_violation(track_id, v_info, reason)` — dòng 472

| Đầu vào | Trả về |
|---|---|
| `track_id`, `v_info`, `reason` (str) | `None` |

**Thay đổi:** `v_info["status"] = VIOLATION`, `v_info["reason"] = reason`. Nếu id chưa có trong `violation_ids` thì thêm vào và cộng `violation_count` (mỗi xe chỉ đếm 1 lần).

### `_draw_hud(frame, frame_idx, extra_lines)` — dòng 589

| Đầu vào | Kiểu | Ý nghĩa |
|---|---|---|
| `frame` | `np.ndarray` | vẽ trực tiếp |
| `frame_idx` | int | đếm xe đang theo dõi (thấy trong 5 frame gần nhất) |
| `extra_lines` | list | mỗi phần tử `(nhãn, giá trị, màu BGR)`, hoặc kiểu cũ `(nhãn, màu BGR)` |

**Trả về:** `None`. Vẽ bảng tối góc trên phải gồm: số xe đang theo dõi, số vượt đèn đỏ, số rẽ hợp lệ (phải / trái), rồi các dòng `extra_lines`. Chữ tiếng Việt được vẽ qua `TextLayer` trong [text_render.py](text_render.py).

---

## 6. Gợi ý thứ tự đọc code

1. `VehicleStatus` và 3 hàm độc lập (dòng 7–89): ngắn, không phụ thuộc gì.
2. `__init__` (dòng 92–147): biết tracker nhớ những gì.
3. `update` (dòng 171–385) theo bảng các bước ở mục 4. Đọc bước 3–7 trước (xác định qua vạch), rồi mới đến bước 8–9 (đoán hướng).
4. `_resolve` và `_mark_violation` (dòng 431–477): nơi ra kết luận.
5. `_add_lane_line`, `_update_vanishing_point`, `_lane_offset` (dòng 387–429): phần hình học, có thể đọc sau cùng. Nếu chưa có điểm tụ, `_lane_offset` trả `None` và code vẫn chạy được.
6. `draw_visuals`, `_draw_hud`: chỉ là phần vẽ, không ảnh hưởng kết quả.
