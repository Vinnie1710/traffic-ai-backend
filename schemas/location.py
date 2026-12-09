# schemas/location.py
import datetime
from typing import Optional
from pydantic import BaseModel, Field, field_validator, model_validator

# 1 đa giác vùng ra: >= 3 điểm [x, y], tọa độ tỉ lệ 0..1 theo khung hình (không phụ thuộc độ phân giải video)
Polygon = list[tuple[float, float]]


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
    pass


class LocationZones(BaseModel):
    """Các vùng của camera tại địa điểm:
    - bottom: làn chờ trước vạch dừng — chỉ xe xuất hiện ở đây mới được theo dõi (bắt buộc)
    - left / straight / right: lối ra; xe qua vạch rồi vào vùng nào thì hướng đi là hướng đó.
      Giao lộ không có hướng nào thì bỏ trống vùng đó (VD ngã ba không có đi thẳng)."""
    bottom: Optional[Polygon] = None
    left: Optional[Polygon] = None
    straight: Optional[Polygon] = None
    right: Optional[Polygon] = None

    @field_validator("bottom", "left", "straight", "right")
    @classmethod
    def _check_polygon(cls, v: Optional[Polygon]) -> Optional[Polygon]:
        if not v:
            return None
        if len(v) < 3:
            raise ValueError("Mỗi vùng cần ít nhất 3 điểm")
        if any(not (0 <= x <= 1 and 0 <= y <= 1) for x, y in v):
            raise ValueError("Tọa độ điểm phải nằm trong khung hình (0..1)")
        return [(round(x, 4), round(y, 4)) for x, y in v]

    @model_validator(mode="after")
    def _required(self):
        if not self.bottom:
            raise ValueError("Cần vẽ vùng làn chờ (bottom)")
        if not (self.left or self.straight or self.right):
            raise ValueError("Cần vẽ ít nhất một vùng ra (rẽ trái / đi thẳng / rẽ phải)")
        return self


class LocationResponse(LocationBase):
    id: int
    created_at: datetime.datetime
    video_count: int = 0
    violation_count: int = 0
    zones: Optional[LocationZones] = None
