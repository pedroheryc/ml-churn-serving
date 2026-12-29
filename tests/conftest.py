import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from churn_serving.train import train

EXAMPLE_REQUEST = Path(__file__).resolve().parents[1] / "examples" / "request.json"


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("models")
    train(model_dir=root, tracking_uri=None)
    return root


@pytest.fixture()
def client(model_dir, monkeypatch):
    monkeypatch.setenv("CHURN_MODEL_DIR", str(model_dir))
    from churn_serving.api import app

    with TestClient(app) as c:  # context manager runs the lifespan (model load)
        yield c


@pytest.fixture(scope="session")
def two_versions(tmp_path_factory):
    root = tmp_path_factory.mktemp("two_versions")
    train(n_rows=800, c=1.0, model_dir=root, tracking_uri=None)
    train(n_rows=800, c=0.1, model_dir=root, tracking_uri=None)
    return root


@pytest.fixture()
def store(two_versions, tmp_path):
    # Copy so each test starts from v0002 active without leaking pointer changes.
    root = tmp_path / "models"
    shutil.copytree(two_versions, root)
    return root


@pytest.fixture(scope="session")
def example_request() -> dict:
    return json.loads(EXAMPLE_REQUEST.read_text(encoding="utf-8"))
