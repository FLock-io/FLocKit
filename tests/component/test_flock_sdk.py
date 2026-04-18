"""Tests for flock_sdk — Flask HTTP API and FlockModel integration."""

from __future__ import annotations

import base64
import math

import pytest

from constants import FALLBACK_LOSS_VALUE
from flock_sdk import FlockModel, FlockSDK


class DummyModel(FlockModel):
    def __init__(self) -> None:
        self.last_train_parameters = None
        self.last_eval_parameters = None
        self.last_aggregate_parameters = None
        self.loss = 0.123

    def init_dataset(self, dataset_path: str) -> None:
        return None

    def train(self, parameters: bytes | None = None) -> bytes:
        self.last_train_parameters = parameters
        if parameters is None:
            return b"trained"
        return b"trained:" + parameters

    def evaluate(self, parameters: bytes | None = None) -> float:
        self.last_eval_parameters = parameters
        return self.loss

    def aggregate(self, parameters_list: list[bytes]) -> bytes:
        self.last_aggregate_parameters = parameters_list
        return b"|".join(parameters_list or [])

    def get_model_info(self) -> dict:
        return {"model": "dummy", "version": 1}


class DummyModelWithRound(FlockModel):
    def __init__(self) -> None:
        self.last_round = None
        self.last_aggregate_round = None

    def init_dataset(self, dataset_path: str) -> None:
        return None

    def train(
        self,
        parameters: bytes | None = None,
        comm_round_idx: int | None = None,
    ) -> bytes:
        self.last_round = comm_round_idx
        return b"round:" + str(comm_round_idx).encode("ascii")

    def evaluate(self, parameters: bytes | None = None) -> float:
        return 0.0

    def aggregate(
        self,
        parameters_list: list[bytes],
        comm_round_idx: int | None = None,
    ) -> bytes:
        self.last_aggregate_round = comm_round_idx
        return b"agg-round:" + str(comm_round_idx).encode("ascii")


@pytest.fixture()
def sdk_client() -> tuple[FlockSDK, DummyModel]:
    model = DummyModel()
    sdk = FlockSDK(model=model, debug=False, port=5009)
    return sdk, model


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def test_health_endpoint(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.get("/")
    assert response.status_code == 200
    payload = response.get_json()
    # Backward-compatible legacy fields — must remain so existing
    # health-check tooling that pins ``service: "FLock SDK"`` keeps
    # passing across the FLocKit branding rollout.
    assert payload["status"] == "running"
    assert payload["service"] == "FLock SDK"
    # Additive brand fields stamped by the FLocKit branding (constants.py).
    assert payload["product"] == "FLocKit"
    assert payload["vendor"] == "FLock.io"
    assert isinstance(payload["version"], str) and payload["version"]


def test_call_train_without_parameters(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, model = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"method": "train"})
    assert response.status_code == 200

    payload = response.get_json()
    assert payload is not None
    assert payload["parameters"] == _b64(b"trained")
    assert model.last_train_parameters is None


def test_call_train_with_parameters(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, model = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"method": "train", "parameters": _b64(b"abc")})
    assert response.status_code == 200

    payload = response.get_json()
    assert payload is not None
    assert payload["parameters"] == _b64(b"trained:abc")
    assert model.last_train_parameters == b"abc"


def test_call_train_forwards_comm_round_idx_to_supported_models() -> None:
    model = DummyModelWithRound()
    sdk = FlockSDK(model=model, debug=False, port=5010)
    client = sdk.flask.test_client()

    response = client.post(
        "/call",
        json={"method": "train", "parameters": _b64(b"abc"), "comm_round_idx": 7},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload is not None
    assert payload["parameters"] == _b64(b"round:7")
    assert model.last_round == 7


def test_call_aggregate_forwards_comm_round_idx_to_supported_models() -> None:
    model = DummyModelWithRound()
    sdk = FlockSDK(model=model, debug=False, port=5011)
    client = sdk.flask.test_client()

    response = client.post(
        "/call",
        json={
            "method": "aggregate",
            "parameters_list": [_b64(b"a"), _b64(b"b")],
            "comm_round_idx": 9,
        },
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload is not None
    assert payload["parameters"] == _b64(b"agg-round:9")
    assert model.last_aggregate_round == 9


def test_call_ignores_unknown_optional_fields_for_legacy_models(
    sdk_client: tuple[FlockSDK, DummyModel],
) -> None:
    sdk, model = sdk_client
    client = sdk.flask.test_client()

    response = client.post(
        "/call",
        json={"method": "train", "parameters": _b64(b"abc"), "comm_round_idx": 11},
    )
    assert response.status_code == 200
    payload = response.get_json()
    assert payload is not None
    assert payload["parameters"] == _b64(b"trained:abc")
    assert model.last_train_parameters == b"abc"


def test_call_evaluate_finite_and_non_finite_loss(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, model = sdk_client
    client = sdk.flask.test_client()

    model.loss = 1.25
    response = client.post("/call", json={"method": "evaluate", "parameters": _b64(b"x")})
    assert response.status_code == 200
    assert response.get_json() == {"loss": 1.25}
    assert model.last_eval_parameters == b"x"

    model.loss = math.inf
    response = client.post("/call", json={"method": "evaluate", "parameters": _b64(b"y")})
    assert response.status_code == 200
    assert response.get_json() == {"loss": FALLBACK_LOSS_VALUE}


def test_call_aggregate_decodes_list_and_returns_base64(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, model = sdk_client
    client = sdk.flask.test_client()

    response = client.post(
        "/call",
        json={"method": "aggregate", "parameters_list": [_b64(b"a"), _b64(b"b")]},
    )
    assert response.status_code == 200

    payload = response.get_json()
    assert payload is not None
    assert payload["parameters"] == _b64(b"a|b")
    assert model.last_aggregate_parameters == [b"a", b"b"]


def test_call_get_model_info(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"method": "get_model_info"})
    assert response.status_code == 200
    assert response.get_json() == {"model": "dummy", "version": 1}


def test_call_rejects_missing_method(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"parameters": _b64(b"x")})
    assert response.status_code == 400
    payload = response.get_json()
    assert payload is not None
    assert payload["status"] == "error"
    assert "Missing required field 'method'" in payload["error"]


def test_call_rejects_invalid_method(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"method": "unknown_method"})
    assert response.status_code == 400
    payload = response.get_json()
    assert payload is not None
    assert "Invalid SDK method" in payload["error"]


def test_call_rejects_invalid_base64(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"method": "train", "parameters": "not@@base64"})
    assert response.status_code == 400
    payload = response.get_json()
    assert payload is not None
    assert "Invalid base64 content" in payload["error"]


def test_call_rejects_non_list_parameters_list(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json={"method": "aggregate", "parameters_list": "abc"})
    assert response.status_code == 400
    payload = response.get_json()
    assert payload is not None
    assert "must be a list" in payload["error"]


def test_call_rejects_non_object_json(sdk_client: tuple[FlockSDK, DummyModel]) -> None:
    sdk, _ = sdk_client
    client = sdk.flask.test_client()

    response = client.post("/call", json=["not", "an", "object"])
    assert response.status_code == 400
    payload = response.get_json()
    assert payload is not None
    assert "must be an object" in payload["error"]


def test_decode_base64_payload_type_validation() -> None:
    with pytest.raises(ValueError, match="must be a base64 string"):
        FlockSDK._decode_base64_payload(123, "parameters")  # type: ignore[arg-type]
