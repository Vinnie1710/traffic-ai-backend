# models/runtime.py — môi trường chạy chung của các mô hình AI:
# 1) Chọn thiết bị chạy AI dùng chung cho mọi mô hình YOLO (GPU NVIDIA nếu có, không thì CPU).
# 2) Ultralytics khai báo kiểu trả về của predict()/track() rất rộng (list | Iterator, Results | Tensor),
#    khiến trình soạn thảo báo lỗi khi dùng result[0].boxes. as_results() chỉ "nói rõ kiểu" cho
#    trình kiểm tra kiểu, KHÔNG thay đổi dữ liệu (predict với stream=False luôn trả list[Results]).
# 3) Chạy mô hình bằng CUDA Graph (GraphedForward, graph_yolo): ghi lại MỘT LẦN toàn bộ chuỗi phép tính GPU của 1 lần
#    chạy (theo kích thước đầu vào) rồi mỗi lần sau chỉ phát lại bằng 1 lệnh -> đỡ chi phí CPU khởi chạy hàng trăm
#    phép tính nhỏ, kết quả giống hệt chạy thường. Tắt để so sánh / gỡ lỗi: biến môi trường AI_CUDA_GRAPHS=0.
import os
from typing import Any, cast

import torch
from ultralytics.engine.results import Results


def _select_device() -> tuple[str | int, bool]:
    """
    AI_DEVICE trong .env / biến môi trường: 'auto' (mặc định) | 'cpu' | 'cuda' | '0', '1'...
    GPU: dùng FP16 (half) -> nhanh hơn ~2 lần, độ chính xác gần như không đổi.
    """
    wanted = os.getenv("AI_DEVICE", "auto").strip().lower()
    if wanted == "cpu" or not torch.cuda.is_available():
        if wanted not in ("auto", "cpu"):
            print(f"⚠️  AI_DEVICE={wanted} nhưng không có GPU CUDA khả dụng -> dùng CPU", flush=True)
        return "cpu", False
    index = 0 if wanted in ("auto", "cuda") else int(wanted.replace("cuda:", ""))
    return index, True


DEVICE, HALF = _select_device()
# Truyền vào mọi lệnh model.predict(...) / model.track(...).
# Ultralytics 8.4 thay tham số 'half' (đã lỗi thời) bằng 'quantize': 16 = FP16, None = FP32.
INFER_KW: dict[str, Any] = {"device": DEVICE, "quantize": 16 if HALF else None}

if DEVICE == "cpu":
    DEVICE_NAME = "CPU"
    print("ℹ️  AI chạy trên CPU (chậm). Có GPU NVIDIA thì cài PyTorch bản CUDA để tăng tốc.", flush=True)
else:
    DEVICE_NAME = f"GPU {torch.cuda.get_device_name(DEVICE)}"
    print(f"🚀 AI chạy trên {DEVICE_NAME} (FP16)", flush=True)


def as_results(output: Any) -> list[Results]:
    """Kết quả predict()/track() (stream=False) -> list[Results]."""
    return cast(list[Results], list(output))


# ───────────────────────────── CUDA Graph ─────────────────────────────
CUDA_GRAPHS = os.getenv("AI_CUDA_GRAPHS", "1").strip() != "0"


def _clone(out: Any) -> Any:
    """Sao đầu ra của graph (bộ nhớ cố định, lần phát lại sau sẽ ghi đè) — giữ nguyên cấu trúc tuple / list / dict."""
    if isinstance(out, torch.Tensor):
        return out.clone()
    if isinstance(out, (list, tuple)):
        return type(out)(_clone(o) for o in out)
    if isinstance(out, dict):
        return {k: _clone(v) for k, v in out.items()}
    return out


class GraphedForward:
    """
    Bọc hàm chạy mô hình fn(x) (x: tensor CUDA, không cần đạo hàm): mỗi kích thước đầu vào được ghi thành 1 CUDA graph
    (tối đa max_graphs kích thước; kích thước khác chạy như thường). Gọi kèm tham số khác (VD augment=True) hoặc trên
    CPU -> chạy như thường. Ghi graph lỗi -> báo 1 lần rồi chạy như thường mãi.
    keep_alive(): các tensor mô hình tự lưu đệm (VD lưới điểm neo theo kích thước ảnh) mà graph vừa ghi đọc tới -> giữ
    tham chiếu cùng graph, để chúng không bị giải phóng / dùng lại khi mô hình thay bộ đệm mới (xem yolo_cached_tensors).
    """

    def __init__(self, fn, name, max_graphs=1, keep_alive=None):
        self.fn, self.name, self.max_graphs, self.keep_alive = fn, name, max_graphs, keep_alive
        self.graphs = {}          # (kích thước, kiểu, thiết bị) -> (graph, đầu vào cố định, đầu ra cố định, giữ sống)
        self.failed = not CUDA_GRAPHS

    def __call__(self, x, *args, **kwargs) -> Any:
        if (self.failed or args or any(v is not None and v is not False for v in kwargs.values())
                or not isinstance(x, torch.Tensor) or not x.is_cuda or torch.is_grad_enabled()):
            return self.fn(x, *args, **kwargs)
        key = (tuple(x.shape), x.dtype, x.device)
        entry = self.graphs.get(key)
        if entry is None:
            if len(self.graphs) >= self.max_graphs:
                return self.fn(x)
            try:
                entry = self.graphs[key] = self._capture(x)
            except Exception as exc:          # phép tính không ghi được thành graph -> chạy như thường
                self.failed = True
                print(f"⚠️  Không dùng được CUDA Graph cho {self.name}: {exc}. Chạy như thường.", flush=True)
                return self.fn(x)
        graph, static_in, static_out, _ = entry      # phần tử cuối: tensor giữ sống cùng graph
        static_in.copy_(x)
        graph.replay()
        return _clone(static_out)

    def _capture(self, x):
        static_in = x.clone()
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream(x.device))
        with torch.cuda.stream(stream):                    # chạy thử trên luồng phụ trước khi ghi (yêu cầu của graph)
            for _ in range(2):
                self.fn(static_in)
        torch.cuda.current_stream(x.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            static_out = self.fn(static_in)
        alive = self.keep_alive() if self.keep_alive is not None else None
        return graph, static_in, static_out, alive


def yolo_cached_tensors(net) -> list:
    """Đầu ra phát hiện của YOLO lưu sẵn lưới điểm neo (anchors, strides) theo kích thước ảnh vào và chỉ tính lại khi
    kích thước đổi (gán tensor MỚI, không sửa tại chỗ). Graph vừa ghi đọc thẳng lưới của kích thước đó -> giữ tham chiếu
    để vùng nhớ không bị giải phóng khi mô hình chạy thường với kích thước khác. (Không thể tính lại lưới ngay trong
    graph: phép tính đó chép dữ liệu từ CPU sang GPU, CUDA graph không cho phép.)"""
    return [(m.anchors, m.strides) for m in net.modules() if hasattr(m, "anchors") and hasattr(m, "strides")]


def graph_yolo(yolo, name, max_graphs) -> None:
    """Bật CUDA graph cho mô hình Ultralytics `yolo` (gọi SAU lần dự đoán đầu tiên, khi predictor đã dựng xong;
    gọi lại nhiều lần không sao). Graph bọc phần tính toán mạng (AutoBackend.model.forward); tiền xử lý / hậu xử lý /
    ByteTrack của Ultralytics giữ nguyên."""
    predictor = getattr(yolo, "predictor", None)
    backend = getattr(predictor, "model", None)
    net = getattr(backend, "model", None)
    if not CUDA_GRAPHS or net is None or isinstance(net.forward, GraphedForward):
        return
    net.forward = GraphedForward(net.forward, name, max_graphs=max_graphs, keep_alive=lambda: yolo_cached_tensors(net))
