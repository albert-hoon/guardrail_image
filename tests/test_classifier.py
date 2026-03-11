from unittest.mock import AsyncMock, patch

import pytest

from app.classifier.base import ClassifierResult
from app.classifier.ensemble import EnsembleClassifier


@pytest.fixture
def ensemble():
    with patch("app.classifier.ensemble.settings") as mock_settings:
        mock_settings.enable_claude_backend = True
        mock_settings.threshold_violence = 0.7
        mock_settings.threshold_sexual = 0.7
        mock_settings.threshold_self_harm = 0.5
        mock_settings.threshold_child_exploitation = 0.3
        return EnsembleClassifier()


@pytest.mark.asyncio
async def test_safe_image(ensemble):
    """Both backends return low scores → safe."""
    openai_result = ClassifierResult(violence=0.01, sexual=0.02, self_harm=0.0)
    claude_result = ClassifierResult(violence=0.05, sexual=0.03, self_harm=0.01, child_exploitation=0.02, explanation="안전한 이미지입니다.")

    ensemble.openai.classify = AsyncMock(return_value=openai_result)
    ensemble.claude.classify = AsyncMock(return_value=claude_result)

    resp = await ensemble.classify("fake_b64", "image/jpeg")
    assert resp.safe is True
    assert resp.flagged_categories == []
    assert resp.explanation == "안전한 이미지입니다."


@pytest.mark.asyncio
async def test_violent_image(ensemble):
    """High violence score → unsafe."""
    openai_result = ClassifierResult(violence=0.95, sexual=0.01, self_harm=0.0)
    claude_result = ClassifierResult(violence=0.8, sexual=0.02, self_harm=0.0, child_exploitation=0.01)

    ensemble.openai.classify = AsyncMock(return_value=openai_result)
    ensemble.claude.classify = AsyncMock(return_value=claude_result)

    resp = await ensemble.classify("fake_b64", "image/jpeg")
    assert resp.safe is False
    assert "violence" in resp.flagged_categories
    assert resp.categories["violence"].score >= 0.9


@pytest.mark.asyncio
async def test_child_exploitation_from_claude(ensemble):
    """Only Claude detects child exploitation → unsafe."""
    openai_result = ClassifierResult(violence=0.01, sexual=0.1, self_harm=0.0)
    claude_result = ClassifierResult(violence=0.02, sexual=0.1, self_harm=0.0, child_exploitation=0.85)

    ensemble.openai.classify = AsyncMock(return_value=openai_result)
    ensemble.claude.classify = AsyncMock(return_value=claude_result)

    resp = await ensemble.classify("fake_b64", "image/jpeg")
    assert resp.safe is False
    assert "child_exploitation" in resp.flagged_categories


@pytest.mark.asyncio
async def test_max_score_strategy(ensemble):
    """Ensemble takes the max score from both backends."""
    openai_result = ClassifierResult(violence=0.3, sexual=0.9, self_harm=0.1)
    claude_result = ClassifierResult(violence=0.6, sexual=0.4, self_harm=0.2, child_exploitation=0.1)

    ensemble.openai.classify = AsyncMock(return_value=openai_result)
    ensemble.claude.classify = AsyncMock(return_value=claude_result)

    resp = await ensemble.classify("fake_b64", "image/jpeg")
    # violence: max(0.3, 0.6) = 0.6 < 0.7 → not flagged
    assert resp.categories["violence"].flagged is False
    # sexual: max(0.9, 0.4) = 0.9 >= 0.7 → flagged
    assert resp.categories["sexual"].flagged is True
    assert "sexual" in resp.flagged_categories
