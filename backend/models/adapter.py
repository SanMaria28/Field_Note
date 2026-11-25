from abc import ABC, abstractmethod
from typing import Any


class ModelAdapter(ABC):
    @abstractmethod
    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        """Return risk probability, MMSE estimate, base value, and contributions."""
