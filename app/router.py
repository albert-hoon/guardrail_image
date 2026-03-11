from __future__ import annotations

import base64
import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from app.classifier.ensemble import EnsembleClassifier
from app.config import settings
from app.models import ClassificationResponse, ImageRequest
from app.utils.image import validate_and_resize

logger = logging.getLogger(__name__)

router = APIRouter()
classifier = EnsembleClassifier()


@router.get("/health")
async def health():
    return {"status": "ok"}


@router.post("/v1/classify", response_model=ClassificationResponse)
async def classify_image(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    image_url: Optional[str] = Form(None),
    media_type: Optional[str] = Form(None),
):
    """Classify an image for safety.

    Accepts either:
    - file upload (multipart/form-data)
    - base64-encoded image (form field)
    - image URL (form field)
    """
    image_data: bytes | None = None

    if file is not None:
        image_data = await file.read()
    elif image_base64 is not None:
        try:
            image_data = base64.standard_b64decode(image_base64)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 data")
    elif image_url is not None:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(image_url)
                resp.raise_for_status()
                image_data = resp.content
        except Exception:
            raise HTTPException(status_code=400, detail="Failed to fetch image from URL")
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide one of: file, image_base64, or image_url",
        )

    try:
        b64, detected_media_type = validate_and_resize(
            image_data, max_size_mb=settings.max_image_size_mb
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = await classifier.classify(b64, detected_media_type)
    return result


@router.post("/v1/classify/json", response_model=ClassificationResponse)
async def classify_image_json(req: ImageRequest):
    """Classify an image via JSON body (base64 or URL)."""
    if req.image_base64:
        try:
            image_data = base64.standard_b64decode(req.image_base64)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid base64 data")
    elif req.image_url:
        import httpx

        try:
            async with httpx.AsyncClient(timeout=15) as client:
                resp = await client.get(req.image_url)
                resp.raise_for_status()
                image_data = resp.content
        except Exception:
            raise HTTPException(status_code=400, detail="Failed to fetch image from URL")
    else:
        raise HTTPException(
            status_code=400, detail="Provide image_base64 or image_url"
        )

    try:
        b64, detected_media_type = validate_and_resize(
            image_data, max_size_mb=settings.max_image_size_mb
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = await classifier.classify(b64, detected_media_type)
    return result
