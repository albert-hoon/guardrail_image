from __future__ import annotations

import uuid
from typing import Optional

from pydantic import BaseModel, Field


class ImageRequest(BaseModel):
    image_base64: Optional[str] = None
    image_url: Optional[str] = None
    media_type: str = "image/jpeg"


class CategoryResult(BaseModel):
    flagged: bool = False
    score: float = Field(0.0, ge=0.0, le=1.0)


class ClassificationResponse(BaseModel):
    safe: bool
    categories: dict[str, CategoryResult]
    flagged_categories: list[str]
    explanation: str = ""
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
