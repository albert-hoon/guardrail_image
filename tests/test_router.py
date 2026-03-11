import io
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.main import app
from app.models import CategoryResult, ClassificationResponse


def _make_test_image() -> bytes:
    """Create a minimal valid JPEG image."""
    img = Image.new("RGB", (64, 64), color="red")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def mock_classifier():
    safe_response = ClassificationResponse(
        safe=True,
        categories={
            "violence": CategoryResult(flagged=False, score=0.01),
            "sexual": CategoryResult(flagged=False, score=0.02),
            "self_harm": CategoryResult(flagged=False, score=0.0),
            "child_exploitation": CategoryResult(flagged=False, score=0.01),
        },
        flagged_categories=[],
        explanation="안전한 이미지입니다.",
    )
    with patch("app.router.classifier") as mock:
        mock.classify = AsyncMock(return_value=safe_response)
        yield mock


@pytest.mark.asyncio
async def test_classify_file_upload(mock_classifier):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/v1/classify",
            files={"file": ("test.jpg", _make_test_image(), "image/jpeg")},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["safe"] is True


@pytest.mark.asyncio
async def test_classify_no_input(mock_classifier):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/v1/classify")
    assert resp.status_code == 400


@pytest.mark.asyncio
async def test_health():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
