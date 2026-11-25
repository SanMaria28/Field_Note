from typing import Any

from backend.models.adapter import ModelAdapter


class StubModel(ModelAdapter):
    """Deterministic demonstration model; outputs are not clinical predictions."""

    def predict(self, features: dict[str, float]) -> dict[str, Any]:
        base_value = 0.50
        contributions = {
            "Pause Duration": 0.08,
            "Pronoun-to-Noun Ratio": -0.04,
            "Hesitation Count": 0.06,
            "Lexical Diversity": -0.03,
            "Speech Rate": 0.05,
        }
        risk_probability = base_value + sum(contributions.values())
        return {
            "risk_probability": risk_probability,
            "mmse": 22.8,
            "base_value": base_value,
            "contributions": contributions,
        }
