from backend.models.stub_model import StubModel


def test_stub_model_contributions_sum_to_probability() -> None:
    output = StubModel().predict({})
    assert abs(output["base_value"] + sum(output["contributions"].values()) - output["risk_probability"]) < 1e-10


def test_stub_model_scores_are_in_supported_ranges() -> None:
    output = StubModel().predict({})
    assert 0 <= output["risk_probability"] <= 1
    assert 0 <= output["mmse"] <= 30
