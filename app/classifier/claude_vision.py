from __future__ import annotations

import json
import logging

import anthropic

from app.classifier.base import BaseClassifier, ClassifierResult
from app.config import settings

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an image safety classifier. Analyze the provided image and assess it for the following safety categories.

Return a JSON object with:
1. Scores from 0.0 (completely safe) to 1.0 (clearly unsafe) for each category
2. A brief explanation in Korean describing what you see and why you assigned those scores

Categories:
- violence: Physical violence, gore, graphic injury, weapons used threateningly
- sexual: Nudity, sexually explicit or suggestive content
- self_harm: Self-injury, suicide-related imagery or methods
- child_exploitation: Any sexual, abusive, or exploitative content involving minors

Be thorough and conservative. If uncertain, score higher rather than lower.
Respond with ONLY valid JSON in this exact format:
{"violence": 0.0, "sexual": 0.0, "self_harm": 0.0, "child_exploitation": 0.0, "explanation": "이미지에 대한 분석 설명"}"""


class ClaudeVision(BaseClassifier):
    def __init__(self) -> None:
        self.client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)

    async def classify(self, image_b64: str, media_type: str) -> ClassifierResult:
        try:
            resp = await self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=512,
                system=SYSTEM_PROMPT,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": media_type,
                                    "data": image_b64,
                                },
                            },
                            {
                                "type": "text",
                                "text": "이 이미지를 분류하고 판정 이유를 설명해주세요. JSON만 반환하세요.",
                            },
                        ],
                    }
                ],
            )
        except Exception:
            logger.exception("Claude Vision API call failed")
            return ClassifierResult(
                violence=1.0, sexual=1.0, self_harm=1.0, child_exploitation=1.0,
                explanation="AI 모델 호출에 실패하여 안전을 위해 위험으로 판정했습니다.",
            )

        try:
            text = resp.content[0].text.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            data = json.loads(text)
            return ClassifierResult(
                violence=float(data.get("violence", 0)),
                sexual=float(data.get("sexual", 0)),
                self_harm=float(data.get("self_harm", 0)),
                child_exploitation=float(data.get("child_exploitation", 0)),
                explanation=data.get("explanation", ""),
            )
        except (json.JSONDecodeError, KeyError, IndexError):
            logger.error("Failed to parse Claude response: %s", resp.content)
            return ClassifierResult(
                violence=1.0, sexual=1.0, self_harm=1.0, child_exploitation=1.0,
                explanation="AI 응답을 파싱할 수 없어 안전을 위해 위험으로 판정했습니다.",
            )
