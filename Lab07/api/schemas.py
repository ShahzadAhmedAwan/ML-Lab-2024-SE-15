"""Request shape accepted by the prediction API."""
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from ml.features import KM_CAP


class CarIn(BaseModel):
    """Validated car details for POST /api/predict."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    brand: str = Field(..., min_length=1, max_length=80, examples=["Honda"])
    model: str = Field(..., min_length=1, max_length=100, examples=["Civic EXi"])
    year: int = Field(..., ge=1800, le=2100, examples=[2014])
    km: Optional[int] = Field(None, ge=0, le=KM_CAP,
                              description="Kilometres driven; leave out if unknown")
    fuel: Optional[str] = Field(None, min_length=1, max_length=40)
    condition: Optional[str] = Field(None, min_length=1, max_length=40)
    city: Optional[str] = Field(None, min_length=1, max_length=80)
    sale_type: Optional[str] = Field(None, min_length=1, max_length=60)
