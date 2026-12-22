from pydantic import BaseModel, ConfigDict


class ProtocolModel(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class Point2D(ProtocolModel):
    x_mm: float
    y_mm: float


class BBox2D(ProtocolModel):
    min_x_mm: float
    min_y_mm: float
    max_x_mm: float
    max_y_mm: float

    @classmethod
    def from_bounds(cls, bounds) -> "BBox2D":
        return cls(**dict(zip(cls.model_fields, bounds, strict=True)))

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return self.min_x_mm, self.min_y_mm, self.max_x_mm, self.max_y_mm


