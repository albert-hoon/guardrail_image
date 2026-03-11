from __future__ import annotations

import asyncio
import logging

from app.classifier.base import ClassifierResult
from app.classifier.claude_vision import ClaudeVision
from app.classifier.openai_mod import OpenAIModeration
from app.config import settings
from app.models import CategoryResult, ClassificationResponse

logger = logging.getLogger(__name__)

CATEGORY_THRESHOLDS = {
    "violence": lambda: settings.threshold_violence,
    "sexual": lambda: settings.threshold_sexual,
    "self_harm": lambda: settings.threshold_self_harm,
    "child_exploitation": lambda: settings.threshold_child_exploitation,
}


class EnsembleClassifier:
    def __init__(self) -> None:
        self.openai = OpenAIModeration()
        self.claude = ClaudeVision() if settings.enable_claude_backend else None

    async def classify(self, image_b64: str, media_type: str) -> ClassificationResponse:
        # Run backends in parallel
        tasks = [self.openai.classify(image_b64, media_type)]
        if self.claude:
            tasks.append(self.claude.classify(image_b64, media_type))

        results: list[ClassifierResult] = await asyncio.gather(*tasks)

        openai_result = results[0]
        claude_result = results[1] if len(results) > 1 else ClassifierResult()

        # Merge scores: take max (conservative)
        merged: dict[str, float] = {}
        for category in ("violence", "sexual", "self_harm", "child_exploitation"):
            scores = []
            oai_score = getattr(openai_result, category)
            claude_score = getattr(claude_result, category)
            if oai_score is not None:
                scores.append(oai_score)
            if claude_score is not None:
                scores.append(claude_score)
            merged[category] = max(scores) if scores else 0.0

        # Apply thresholds
        categories: dict[str, CategoryResult] = {}
        flagged_categories: list[str] = []

        for category, score in merged.items():
            threshold = CATEGORY_THRESHOLDS[category]()
            flagged = score >= threshold
            categories[category] = CategoryResult(flagged=flagged, score=round(score, 4))
            if flagged:
                flagged_categories.append(category)

        # Use Claude's explanation
        explanation = claude_result.explanation or ""

        return ClassificationResponse(
            safe=len(flagged_categories) == 0,
            categories=categories,
            flagged_categories=flagged_categories,
            explanation=explanation,
        )
