from __future__ import annotations

import logging

from openai import AsyncOpenAI

from app.classifier.base import BaseClassifier, ClassifierResult
from app.config import settings

logger = logging.getLogger(__name__)


class OpenAIModeration(BaseClassifier):
    def __init__(self) -> None:
        self.client = AsyncOpenAI(api_key=settings.openai_api_key)

    async def classify(self, image_b64: str, media_type: str) -> ClassifierResult:
        try:
            resp = await self.client.moderations.create(
                model="omni-moderation-latest",
                input=[
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{media_type};base64,{image_b64}",
                        },
                    }
                ],
            )
        except Exception:
            logger.exception("OpenAI moderation API call failed")
            return ClassifierResult()

        scores = resp.results[0].category_scores

        # Map OpenAI categories → our categories
        violence = max(scores.violence, scores.violence_graphic)
        sexual = scores.sexual
        self_harm = max(scores.self_harm, scores.self_harm_intent, scores.self_harm_instructions)

        return ClassifierResult(
            violence=violence,
            sexual=sexual,
            self_harm=self_harm,
            child_exploitation=None,  # not supported for image input
        )
