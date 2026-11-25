from typing import Any

from backend.models.adapter import ModelAdapter


class RealModel(ModelAdapter):
    """Reserved adapter for a future trained model and dataset."""

    def __init__(self) -> None:
        # TODO: Load the trained model file and its feature schema here.
        pass

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        raise NotImplementedError(
            "The real model is not implemented. Configure MODEL_BACKEND=stub until a trained model is available."
        )
