"""Provide a deterministic placeholder intent model."""

import math
from typing import Any

from ..contract import PersonPose
from ..registry import BaseIntentModel, register_intent_model
from ..schema import DEFAULT_CLASS_ACTIONS, PLANNER_ACTIONS, IntentPrediction


@register_intent_model("placeholder")
class PlaceholderIntentModel(BaseIntentModel):
    """Lightweight placeholder model that always reports unknown intent."""

    model_name = "placeholder"
    model_version = "0.1.0-placeholder"

    def __init__(self, params: dict[str, Any] | None = None):
        """Initialize the processor configuration and state."""
        super().__init__(params)
        p = self.params
        self.default_intent = p.get("default_intent", "unknown")
        if (
            not isinstance(self.default_intent, str)
            or self.default_intent not in self.classes
            and self.default_intent not in ("none", "unknown")
        ):
            raise ValueError(f"Invalid default_intent: {self.default_intent!r}")
        self.default_action = p.get(
            "default_action", DEFAULT_CLASS_ACTIONS.get(self.default_intent, "pause")
        )
        if self.default_action not in PLANNER_ACTIONS:
            raise ValueError(f"Invalid default_action: {self.default_action!r}")
        self.default_confidence = float(p.get("default_confidence", 0.0))
        if not math.isfinite(self.default_confidence) or not 0.0 <= self.default_confidence <= 1.0:
            raise ValueError("default_confidence must be finite and in [0, 1]")

    def predict(
        self,
        persons: list[PersonPose],
        context: dict[str, Any] | None = None,
    ) -> IntentPrediction:
        """Predict collaborative intent from the supplied person poses."""
        ctx = context or {}
        primary = max(persons, key=lambda item: item.person_conf) if persons else None
        confidence = self.default_confidence
        scores = [0.0] * len(self.classes)
        if self.default_intent in self.classes:
            scores[self.classes.index(self.default_intent)] = confidence
        return IntentPrediction(
            intent_class=self.default_intent,
            confidence=confidence,
            planner_action=self.default_action,
            model_name=self.model_name,
            model_version=self.model_version,
            scores=tuple(scores),
            window_start_ns=int(ctx.get("window_start_ns", ctx.get("stamp_ns", 0)) or 0),
            primary_person_index=primary.person_index if primary else -1,
            evidence=f"placeholder_model(persons={len(persons)})",
        )
