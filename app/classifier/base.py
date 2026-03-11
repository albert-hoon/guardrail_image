from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class CategoryScore:
    __slots__ = ("score",)

    def __init__(self, score: float):
        self.score = max(0.0, min(1.0, score))


class ClassifierResult:
    """Raw scores from a single classifier backend.

    A None value means the backend does not support that category.
    """

    __slots__ = ("violence", "sexual", "self_harm", "child_exploitation", "explanation")

    def __init__(
        self,
        violence: Optional[float] = None,
        sexual: Optional[float] = None,
        self_harm: Optional[float] = None,
        child_exploitation: Optional[float] = None,
        explanation: str = "",
    ):
        self.violence = violence
        self.sexual = sexual
        self.self_harm = self_harm
        self.child_exploitation = child_exploitation
        self.explanation = explanation


class BaseClassifier(ABC):
    @abstractmethod
    async def classify(self, image_b64: str, media_type: str) -> ClassifierResult:
        ...
