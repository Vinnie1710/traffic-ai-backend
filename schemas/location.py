# schemas/location.py
import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator

# 1 đa giác (vùng / ROI đèn): >= 3 điểm [x, y], tọa độ tỉ lệ 0..1 theo khung hình (không phụ thuộc độ phân giải video)
Polygon = list[tuple[float, float]]
ExitName = Literal["left", "straight", "right"]
EXIT_LABELS = {"left": "Rẽ trái", "straight": "Đi thẳng", "right": "Rẽ phải"}


def _polygon(v: Polygon) -> Polygon:
    if len(v) < 3:
        raise ValueError("Mỗi vùng cần ít nhất 3 điểm")
    if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in v):
        raise ValueError("Tọa độ điểm phải nằm trong khung hình (0..1)")
    return [(round(x, 4), round(y, 4)) for x, y in v]


class LocationBase(BaseModel):
    name: str = Field(..., min_length=1, max_length=255, description="Tên địa điểm, VD: 'Ngã tư Nguyễn Trãi - Khuất Duy Tiến'")
    address: Optional[str] = Field(None, max_length=255)
    latitude: Optional[float] = Field(None, ge=-90, le=90)
    longitude: Optional[float] = Field(None, ge=-180, le=180)

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        v = " ".join(v.split())  # bỏ khoảng trắng thừa để tránh tạo trùng
        if not v:
            raise ValueError("Tên địa điểm không được để trống")
        return v

    @field_validator("address")
    @classmethod
    def _strip_address(cls, v: Optional[str]) -> Optional[str]:
        v = " ".join(v.split()) if v else None
        return v or None


class LocationCreate(LocationBase):
    pass


class LocationUpdate(LocationBase):
    """PUT: gửi đầy đủ thông tin địa điểm."""


class LightZone(BaseModel):
    """1 ROI đèn tín hiệu: đa giác ôm sát cột / bóng đèn (màu đèn đọc từ điểm ảnh trong ROI: utils/traffic_violation.LightReader).
    - kind: 'round' đèn tròn | 'arrow' đèn mũi tên. Vùng ra có mũi tên đang sáng thì theo mũi tên, không thì theo
      đèn tròn (VD mũi tên rẽ phải chỉ sáng xanh trong pha đỏ).
    - controls: các vùng ra đèn này điều khiển (VD đèn tròn -> ['left', 'straight', 'right'], mũi tên trái -> ['left'])."""
    points: Polygon
    kind: Literal["round", "arrow"] = "round"
    controls: list[ExitName] = Field(default_factory=list)

    @field_validator("points")
    @classmethod
    def _check_points(cls, v: Polygon) -> Polygon:
        return _polygon(v)

    @field_validator("controls")
    @classmethod
    def _unique(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))


class LocationZones(BaseModel):
    """Các vùng của camera tại địa điểm:
    - bottom: làn chờ trước vạch dừng — chỉ xe xuất hiện ở đây mới được theo dõi (bắt buộc)
    - left / straight / right: lối ra; xe qua vạch rồi vào vùng nào thì hướng đi là hướng đó.
      Giao lộ không có hướng nào thì bỏ trống vùng đó (VD ngã ba không có đi thẳng).
    - lights: các ROI đèn tín hiệu và vùng ra mỗi đèn điều khiển (LightZone).
    Dùng để TRẢ VỀ vùng đã lưu (địa điểm vẽ trước khi có ROI đèn vẫn đọc được); lưu mới dùng LocationZonesInput."""
    bottom: Optional[Polygon] = None
    left: Optional[Polygon] = None
    straight: Optional[Polygon] = None
    right: Optional[Polygon] = None
    lights: Optional[list[LightZone]] = None

    @field_validator("bottom", "left", "straight", "right")
    @classmethod
    def _check_polygon(cls, v: Optional[Polygon]) -> Optional[Polygon]:
        return _polygon(v) if v else None

    @model_validator(mode="after")
    def _required(self):
        if not self.bottom:
            raise ValueError("Cần vẽ vùng làn chờ (bottom)")
        if not (self.left or self.straight or self.right):
            raise ValueError("Cần vẽ ít nhất một vùng ra (rẽ trái / đi thẳng / rẽ phải)")
        return self


class LocationZonesInput(LocationZones):
    """Vùng gửi lên để lưu / dùng để phân tích: bắt buộc có ROI đèn, mỗi vùng ra đã vẽ có ít nhất 1 đèn điều khiển,
    mỗi đèn điều khiển ít nhất 1 vùng ra đã vẽ (bỏ các vùng ra chưa vẽ khỏi controls)."""

    @model_validator(mode="after")
    def _lights_mapped(self):
        exits = [n for n in EXIT_LABELS if getattr(self, n)]
        if not self.lights:
            raise ValueError("Cần vẽ ít nhất một ROI đèn tín hiệu")
        for i, light in enumerate(self.lights, 1):
            light.controls = [n for n in light.controls if n in exits]
            if not light.controls:
                raise ValueError(f"Đèn {i} chưa gán vùng ra nào")
        missing = [EXIT_LABELS[n] for n in exits if not any(n in lt.controls for lt in self.lights)]
        if missing:
            raise ValueError(f"Chưa gán đèn cho vùng: {', '.join(missing)}")
        return self


class LocationResponse(LocationBase):
    id: int
    created_at: datetime.datetime
    video_count: int = 0
    violation_count: int = 0
    zones: Optional[LocationZones] = None
