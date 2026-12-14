"""Register and construct interchangeable intent models."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from .contract import PersonPose
from .schema import DEFAULT_INTENT_CLASSES, IntentPrediction


class BaseIntentModel(ABC):
    """Pluggable interface for O-38 human action intent recognition models."""

    model_name: str = "base"
    model_version: str = "1.0.0"

    def __init__(self, params: dict[str, Any] | None = None):
        """Initialize the processor configuration and state."""
        self.params = dict(params or {})
        self.classes = list(self.params.get("classes", DEFAULT_INTENT_CLASSES))

    @abstractmethod
    def predict(
        self,
        persons: list[PersonPose],
        context: dict[str, Any] | None = None,
    ) -> IntentPrediction:
        """Predict collaborative human intent from COCO-17 keypoints."""

    def reset(self) -> None:
        """Reset any internal temporal state."""


class IntentModelRegistry:
    """Register reference, placeholder, and learned intent models for runtime switching."""

    def __init__(self) -> None:
        """Initialize the processor configuration and state."""
        self._factories: dict[str, type[BaseIntentModel]] = {}

    def register(self, name: str, cls: type[BaseIntentModel], overwrite: bool = False) -> None:
        """Register a model class under a normalized name."""
        if not isinstance(name, str):
            raise TypeError("Intent model name must be a string")
        key = name.strip().lower()
        if not key:
            raise ValueError("Model registry name cannot be empty")
        if not isinstance(cls, type) or not issubclass(cls, BaseIntentModel):
            raise TypeError(f"{cls!r} must subclass BaseIntentModel")
        if key in self._factories and not overwrite:
            raise ValueError(f"Intent model already registered: {key}")
        self._factories[key] = cls

    def create(self, name: str, params: dict[str, Any] | None = None) -> BaseIntentModel:
        """Construct a registered model with the supplied parameters."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Intent model name must be a non-empty string")
        if params is not None and not isinstance(params, dict):
            raise TypeError("Intent model params must be a dictionary")
        key = name.strip().lower()
        if key not in self._factories:
            available = ", ".join(sorted(self._factories)) or "(none)"
            raise KeyError(f"Unknown intent model '{name}'. Registered models: {available}")
        return self._factories[key](params=params)

    def list_models(self) -> list[str]:
        """Return registered model names in sorted order."""
        return sorted(self._factories)

    def has(self, name: str) -> bool:
        """Return whether a normalized name is registered."""
        return isinstance(name, str) and name.strip().lower() in self._factories


DEFAULT_REGISTRY = IntentModelRegistry()


def register_intent_model(
    name: str,
    *,
    registry: IntentModelRegistry = DEFAULT_REGISTRY,
    overwrite: bool = False,
) -> Callable[[type[BaseIntentModel]], type[BaseIntentModel]]:
    """Decorate a model class to register it under the supplied name."""

    def decorator(cls: type[BaseIntentModel]) -> type[BaseIntentModel]:
        """Handle decorator."""
        registry.register(name, cls, overwrite=overwrite)
        cls.model_name = name.strip().lower()
        return cls

    return decorator


def create_intent_model(
    name: str,
    params: dict[str, Any] | None = None,
    *,
    registry: IntentModelRegistry = DEFAULT_REGISTRY,
) -> BaseIntentModel:
    """Construct an intent model from the selected registry."""
    return registry.create(name, params=params)


def list_intent_models(*, registry: IntentModelRegistry = DEFAULT_REGISTRY) -> list[str]:
    """Return the available intent models from the selected registry."""
    return registry.list_models()
