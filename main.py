# main.py — chạy phân tích 1 video từ dòng lệnh: ghi video kết quả + in bảng tổng kết.
# Xử lý từng khung hình dùng CHUNG pipeline với giao diện web (utils/pipeline.py).
#   Cách chạy:  python main.py "video 18s.mp4" --zones vung_ra.json                (ghi output_1.mp4, output_2.mp4, ...)
#               python main.py "video 18s.mp4" ket_qua.mp4 --zones vung_ra.json    (chọn tên video kết quả)
# vung_ra.json: các vùng của camera, tọa độ tỉ lệ 0..1 (giống cột locations.zones vẽ ở trang Địa điểm), VD:
#   {"bottom": [[0.2, 0.52], [0.7, 0.52], [0.9, 1.0], [0.0, 1.0]], "left": [...], "straight": [...], "right": [...],
#    "lights": [{"points": [[0.41, 0.17], [0.42, 0.17], [0.42, 0.2], [0.41, 0.2]], "kind": "round",
#                "controls": ["left", "straight", "right"]}, ...]}      (ROI đèn: mỗi vùng ra phải có đèn điều khiển)
# Không bao giờ ghi đè video kết quả của lần chạy trước.
import argparse
import io
import json
import os
import sys
import time
from collections import Counter

# NumPy chỉ dùng 1 luồng: mặc định nó cấp bộ đệm cho mọi luồng CPU, tốn RAM mà không cần (xem server.py)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import cv2  # noqa: E402

# Bảng tổng kết có emoji / tiếng Việt: ghi ra file hoặc console không phải UTF-8 thì in '?' thay vì báo lỗi
for _stream in (sys.stdout, sys.stderr):
    if isinstance(_stream, io.TextIOWrapper):
        _stream.reconfigure(errors="replace")

from utils.labels import VIOLATION_TYPES, vehicle_label
from utils.pipeline import (
    FramePrefetcher, FrameWriter, TrafficPipeline, VideoFrames, check_frames_read, open_video, read_fps,
)


def violation_label(v: dict) -> str:
    """Tên loại vi phạm (giống bảng violation_types) từ 1 mục sidebar.violations_history.
    Dùng utils/labels.py (không import database.*) để main.py chạy độc lập, không kết nối SQL Server."""
    return VIOLATION_TYPES[v["violation_type"]][0]


def print_summary(video_path: str, output_path: str, total_frames: int, fps: float, elapsed_sec: float,
                  pipeline: TrafficPipeline) -> None:
    """In bảng tóm tắt: thông tin video, vi phạm (theo loại + danh sách biển số), thống kê từng mô hình AI."""
    tracker, violations = pipeline.tracker, pipeline.sidebar.violations_history
    sep = "═" * 70
    print(f"\n{sep}\n  🚦  BÁO CÁO TỔNG KẾT XỬ LÝ VIDEO TRAFFIC AI\n{sep}")

    print("\n📹  THÔNG TIN VIDEO")
    print(f"   Đầu vào   : {video_path}")
    print(f"   Đầu ra    : {output_path}")
    print(f"   Tổng frame : {total_frames:,}")
    print(f"   FPS        : {fps:.2f}")
    print(f"   Thời lượng : {total_frames / fps if fps > 0 else 0:.1f}s")
    speed = f"{total_frames / elapsed_sec:.1f} FPS" if elapsed_sec > 0 else "N/A"
    print(f"   Thời gian xử lý: {elapsed_sec:.1f}s  (tốc độ: {speed})")

    print("\n🚨  KẾT QUẢ PHÁT HIỆN VI PHẠM")
    print(f"   Phương tiện đã quét  : {len(pipeline.seen_track_ids)}")
    print(f"   Rẽ hợp lệ            : {tracker.legitimate_turn_count}")
    print(f"   Tổng vi phạm         : {len(violations)}")

    type_counts = Counter(violation_label(v) for v in violations)
    if type_counts:
        print("\n   📋  Phân loại vi phạm:")
        for vtype, count in type_counts.most_common():
            print(f"       • {vtype:<35}: {count}")
    if violations:
        print("\n   🔖  Danh sách xe vi phạm:")
        print(f"   {'STT':<5} {'Biển số':<14} {'Loại xe':<10} {'Loại vi phạm':<34} {'Mốc video'}")
        print("   " + "─" * 85)
        for idx, v in enumerate(reversed(violations), 1):      # violations_history: mới nhất ở đầu
            print(f"   {idx:<5} {v.get('plate_text', 'N/A'):<14} {vehicle_label(v.get('cls_name')) or 'Xe':<10} "
                  f"{violation_label(v):<34} {v.get('time_str', 'N/A')}")

    print("\n🤖  THỐNG KÊ MÔ HÌNH AI")
    print(f"   {'Mô hình':<22} {'File weights':<35} {'Detections':>12} {'Avg Conf':>10}")
    print("   " + "─" * 82)
    for name, st in pipeline.model_stats().items():
        print(f"   {name:<22} {st['weight']:<35} {st['detections']:>12,} {st['avg_confidence'] or 0.0:>9.3f}")
    print(f"\n{sep}\n")


def next_output_path(requested: str | None = None) -> str:
    """
    Tên file kết quả chưa tồn tại, để mỗi lần chạy ra 1 file mới:
    - Không chỉ định: output_1.mp4, output_2.mp4, ... (số nhỏ nhất còn trống).
    - Chỉ định tên: dùng nguyên tên nếu chưa có; đã có -> thêm _1, _2, ... trước phần mở rộng.
    """
    if requested and not os.path.exists(requested):
        return requested
    base, ext = os.path.splitext(requested or "output.mp4")
    ext = ext or ".mp4"
    n = 1
    while os.path.exists(f"{base}_{n}{ext}"):
        n += 1
    return f"{base}_{n}{ext}"


def run(video_path: str, zones: dict, output_path: str | None = None) -> None:
    output_path = next_output_path(output_path)
    print(f"Video kết quả sẽ ghi vào: {output_path}")
    cap = open_video(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video {video_path}")
    fps = read_fps(cap)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    pipeline = TrafficPipeline(fps, zones)            # video 50 / 60 fps: xử lý ~25 khung/giây
    out = cv2.VideoWriter(output_path, cv2.VideoWriter.fourcc(*"mp4v"), pipeline.fps, pipeline.output_size)

    frames = FramePrefetcher(VideoFrames(cap, pipeline.stride), pipeline.prepare)   # giải mã ở luồng nền
    writer = FrameWriter(out)                                                       # ghi video ở luồng nền
    start_time = time.time()
    try:
        for frame_idx, (video_frame, raw, frame) in enumerate(frames, 1):
            result = pipeline.process(raw, frame_idx, frame)
            writer.write(result.canvas)
            if frame_idx % 30 == 0:
                print(
                    f"Xử lý frame {video_frame}/{total_frames} | Vi phạm: {pipeline.tracker.violation_count}"
                    f" | Rẽ hợp lệ: {pipeline.tracker.legitimate_turn_count}",
                    flush=True,
                )
    finally:
        frames.close()                     # dừng luồng đọc trước khi giải phóng VideoCapture
        cap.release()
        writer.close()                     # ghi nốt khung còn trong hàng đợi trước khi giải phóng VideoWriter
        out.release()
    if writer.error is not None:
        raise writer.error
    check_frames_read(frames.read, total_frames)

    print_summary(video_path, output_path, frames.read, fps, time.time() - start_time, pipeline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Phân tích vượt đèn đỏ trên 1 video")
    parser.add_argument("video", help="đường dẫn video đầu vào")
    parser.add_argument("output", nargs="?", help="tên video kết quả (mặc định output_N.mp4)")
    parser.add_argument("--zones", required=True,
                        help="file JSON: làn chờ (bottom) + vùng ra left / straight / right + ROI đèn (lights)")
    args = parser.parse_args()
    with open(args.zones, encoding="utf-8") as f:
        run(args.video, json.load(f), args.output)
