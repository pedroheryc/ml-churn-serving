import json

import pytest

from churn_serving import model_store


def _save(root, n: int) -> list[str]:
    # The store does not inspect the pipeline, so a placeholder keeps these tests fast.
    return [model_store.save_model({"stub": i}, {"params": {}}, root) for i in range(n)]


def test_set_active_switches_version_and_records_previous(tmp_path):
    _save(tmp_path, 2)
    model_store.set_active("v0001", tmp_path)
    assert model_store.active_version(tmp_path) == "v0001"
    assert model_store.load_model(tmp_path).version == "v0001"
    assert model_store.activation_history(tmp_path) == ["v0001", "v0002"]


def test_rollback_returns_to_previously_active_version(tmp_path):
    _save(tmp_path, 3)  # v0003 active, history [v0001, v0002]
    model_store.set_active("v0001", tmp_path)
    assert model_store.rollback(tmp_path) == "v0003"
    assert model_store.active_version(tmp_path) == "v0003"
    # Rolling back again walks further back instead of toggling.
    assert model_store.rollback(tmp_path) == "v0002"
    assert model_store.rollback(tmp_path) == "v0001"


def test_reactivating_the_active_version_does_not_grow_history(tmp_path):
    _save(tmp_path, 1)
    model_store.set_active("v0001", tmp_path)
    assert model_store.activation_history(tmp_path) == []


def test_rollback_without_history_fails_and_keeps_active(tmp_path):
    _save(tmp_path, 1)
    with pytest.raises(LookupError, match="no previous active version"):
        model_store.rollback(tmp_path)
    assert model_store.active_version(tmp_path) == "v0001"


def test_unknown_version_leaves_registry_untouched(tmp_path):
    _save(tmp_path, 2)
    before = (tmp_path / "registry.json").read_text()
    with pytest.raises(KeyError, match="v0099"):
        model_store.set_active("v0099", tmp_path)
    assert (tmp_path / "registry.json").read_text() == before


def test_registry_without_history_field_still_supports_rollback(tmp_path):
    _save(tmp_path, 2)
    legacy = {"active": "v0002", "versions": ["v0001", "v0002"]}
    (tmp_path / "registry.json").write_text(json.dumps(legacy))
    model_store.set_active("v0001", tmp_path)
    assert model_store.rollback(tmp_path) == "v0002"
