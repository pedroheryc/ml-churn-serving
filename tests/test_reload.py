import threading
from concurrent.futures import ThreadPoolExecutor

import joblib
import pytest
from fastapi.testclient import TestClient

from churn_serving import model_store


@pytest.fixture()
def client(store, monkeypatch):
    """API running on a private two-version store with v0002 active."""
    monkeypatch.setenv("CHURN_MODEL_DIR", str(store))
    monkeypatch.delenv("CHURN_MODEL_VERSION", raising=False)
    from churn_serving.api import app

    with TestClient(app) as c:
        yield c


def _served_version(client, payload) -> str:
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    return response.json()["model_version"]


def test_reload_serves_the_newly_activated_version(client, store, example_request):
    before = client.post("/predict", json=example_request).json()
    model_store.set_active("v0001", store)
    # Moving the pointer alone must not change what a running API serves.
    assert _served_version(client, example_request) == "v0002"

    response = client.post("/admin/reload")
    assert response.status_code == 200
    assert response.json() == {"model_version": "v0001", "previous_version": "v0002"}

    after = client.post("/predict", json=example_request).json()
    assert after["model_version"] == "v0001"
    # The weights changed too, not just the reported label.
    assert after["predictions"] != before["predictions"]
    assert client.get("/health").json()["model_version"] == "v0001"
    assert client.get("/model").json()["version"] == "v0001"


def test_reload_picks_up_the_first_model_without_restart(store, tmp_path, monkeypatch):
    from churn_serving.api import app

    root = tmp_path / "late"
    monkeypatch.setenv("CHURN_MODEL_DIR", str(root))
    monkeypatch.delenv("CHURN_MODEL_VERSION", raising=False)
    with TestClient(app) as c:
        assert c.get("/health").json()["status"] == "no-model"
        assert c.post("/admin/reload").status_code == 500  # nothing to load yet
        store.rename(root)
        assert c.post("/admin/reload").json() == {
            "model_version": "v0002",
            "previous_version": None,
        }
        assert c.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize(
    "damage", ["corrupt_model", "not_a_model", "missing_model", "corrupt_registry"]
)
def test_failed_load_keeps_serving_the_previous_model(client, store, example_request, damage):
    model_store.set_active("v0001", store)
    model_file = store / "v0001" / model_store.MODEL_FILE
    if damage == "corrupt_model":
        model_file.write_bytes(b"not a joblib file")
    elif damage == "not_a_model":  # unpickles fine but cannot score
        joblib.dump({"stub": True}, model_file)
    elif damage == "missing_model":
        model_file.unlink()
    else:
        (store / model_store.REGISTRY_FILE).write_text("{")

    response = client.post("/admin/reload")
    assert response.status_code == 500
    assert "still serving v0002" in response.json()["detail"]
    assert _served_version(client, example_request) == "v0002"


def test_predictions_are_served_while_a_reload_is_loading(
    client, store, example_request, monkeypatch
):
    loading, finish = threading.Event(), threading.Event()
    real_load = model_store.load_model

    def slow_load(*args, **kwargs):
        loading.set()
        assert finish.wait(timeout=10)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(model_store, "load_model", slow_load)
    model_store.set_active("v0001", store)
    with ThreadPoolExecutor(max_workers=1) as pool:
        reload = pool.submit(client.post, "/admin/reload")
        try:
            assert loading.wait(timeout=10)
            assert _served_version(client, example_request) == "v0002"
        finally:
            finish.set()
        assert reload.result(timeout=10).status_code == 200
    assert _served_version(client, example_request) == "v0001"


def test_reload_is_refused_when_the_version_is_pinned(client, store, example_request, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_VERSION", "v0002")
    model_store.set_active("v0001", store)
    response = client.post("/admin/reload")
    assert response.status_code == 409
    assert "pinned to v0002" in response.json()["detail"]
    assert _served_version(client, example_request) == "v0002"
