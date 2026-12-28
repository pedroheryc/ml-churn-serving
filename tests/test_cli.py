import shutil

import pytest

from churn_serving import model_store
from churn_serving.cli import main
from churn_serving.train import train


@pytest.fixture(scope="module")
def two_versions(tmp_path_factory):
    root = tmp_path_factory.mktemp("cli_models")
    train(n_rows=800, c=1.0, model_dir=root, tracking_uri=None)
    train(n_rows=800, c=0.1, model_dir=root, tracking_uri=None)
    return root


@pytest.fixture()
def store(two_versions, tmp_path):
    # Copy so each test starts from v0002 active without leaking pointer changes.
    root = tmp_path / "models"
    shutil.copytree(two_versions, root)
    return root


def test_list_marks_active_version_and_shows_params(store, capsys):
    assert main(["--model-dir", str(store), "list"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("  v0001  C=1.0  roc_auc=")
    assert lines[1].startswith("* v0002  C=0.1  roc_auc=")


def test_activate_switches_the_version_the_api_loads(store, monkeypatch, capsys):
    assert main(["--model-dir", str(store), "activate", "v0001"]) == 0
    assert "active model: v0001 (was v0002)" in capsys.readouterr().out

    from fastapi.testclient import TestClient

    from churn_serving.api import app

    monkeypatch.setenv("CHURN_MODEL_DIR", str(store))
    with TestClient(app) as client:  # a fresh lifespan is the "API restart"
        assert client.get("/health").json()["model_version"] == "v0001"


def test_rollback_returns_to_previously_active_version(store, capsys):
    main(["--model-dir", str(store), "activate", "v0001"])
    assert main(["--model-dir", str(store), "rollback"]) == 0
    assert "rolled back: v0001 -> v0002" in capsys.readouterr().out
    assert model_store.active_version(store) == "v0002"


def test_unknown_version_exits_non_zero_with_clear_message(store, capsys):
    assert main(["--model-dir", str(store), "activate", "v0099"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: unknown model version 'v0099'")
    assert "v0001" in err and "v0002" in err
    assert model_store.active_version(store) == "v0002"


def test_rollback_without_history_exits_non_zero(tmp_path, capsys):
    train(n_rows=800, model_dir=tmp_path, tracking_uri=None)
    assert main(["--model-dir", str(tmp_path), "rollback"]) == 2
    assert "no previous active version" in capsys.readouterr().err


def test_list_on_empty_store_exits_non_zero(tmp_path, capsys):
    assert main(["--model-dir", str(tmp_path), "list"]) == 1
    assert "run `churn-train` first" in capsys.readouterr().err


def test_model_dir_defaults_to_env_var(store, monkeypatch, capsys):
    monkeypatch.setenv("CHURN_MODEL_DIR", str(store))
    assert main(["list"]) == 0
    assert "* v0002" in capsys.readouterr().out
