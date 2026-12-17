"""Register the built-in O-38 intent models."""

from .placeholder import PlaceholderIntentModel
from .rule_based import RuleBasedIntentModel

__all__ = ["PlaceholderIntentModel", "RuleBasedIntentModel"]
