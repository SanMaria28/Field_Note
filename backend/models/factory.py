from backend.config import load_config
from backend.models.adapter import ModelAdapter
from backend.models.real_model import RealModel
from backend.models.stub_model import StubModel


def build_model() -> ModelAdapter:
    backend = load_config()["MODEL_BACKEND"]
    if backend == "stub":
        return StubModel()
    return RealModel()
