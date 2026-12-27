from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app import model_loader


def test_model_download_requires_hf_token(monkeypatch):
    monkeypatch.setenv("MODEL_REPO_ID", model_loader.EXPECTED_MODEL_REPO_ID)
    monkeypatch.delenv("HF_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="HF_TOKEN is required"):
        model_loader._download_model_files()


@pytest.mark.parametrize(
    ("repo_id", "message"),
    [
        (None, "MODEL_REPO_ID is required"),
        ("test-owner/private-models", "other repositories are not accepted"),
    ],
)
def test_model_download_requires_expected_repository(monkeypatch, repo_id, message):
    monkeypatch.setenv("HF_TOKEN", "test-only-not-a-credential")
    monkeypatch.setenv("MODEL_REVISION", "b" * 40)
    if repo_id is None:
        monkeypatch.delenv("MODEL_REPO_ID", raising=False)
    else:
        monkeypatch.setenv("MODEL_REPO_ID", repo_id)

    with pytest.raises(RuntimeError, match=message):
        model_loader._download_model_files()


@pytest.mark.parametrize(
    ("revision", "message"),
    [
        ("", "MODEL_REVISION must be set"),
        ("main", "40-character Hugging Face commit hash"),
    ],
)
def test_model_download_requires_immutable_revision(monkeypatch, revision, message):
    monkeypatch.setenv("HF_TOKEN", "test-only-not-a-credential")
    monkeypatch.setenv("MODEL_REPO_ID", model_loader.EXPECTED_MODEL_REPO_ID)
    monkeypatch.setenv("MODEL_REVISION", revision)

    with pytest.raises(RuntimeError, match=message):
        model_loader._download_model_files()


def test_model_download_uses_private_repo_token_and_explicit_files(
    monkeypatch, tmp_path
):
    calls = []
    visibility_checks = []

    def fake_hf_hub_download(**kwargs):
        calls.append(kwargs)
        artifact = tmp_path / kwargs["filename"]
        artifact.write_bytes(b"test artifact")
        return str(artifact)

    def fake_model_info(**kwargs):
        visibility_checks.append(
            (kwargs["repo_id"], kwargs["revision"], kwargs["token"])
        )
        return SimpleNamespace(private=True)

    fake_model_info_mock = Mock(side_effect=fake_model_info)

    monkeypatch.setenv("HF_TOKEN", "test-only-not-a-credential")
    monkeypatch.setenv("MODEL_REPO_ID", model_loader.EXPECTED_MODEL_REPO_ID)
    monkeypatch.setenv("MODEL_REVISION", "b" * 40)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr("huggingface_hub.HfApi.model_info", fake_model_info_mock)

    downloaded = model_loader._download_model_files()

    assert visibility_checks == [
        (
            model_loader.EXPECTED_MODEL_REPO_ID,
            "b" * 40,
            "test-only-not-a-credential",
        )
    ]
    assert tuple(downloaded) == model_loader.MODEL_FILENAMES
    assert [call["filename"] for call in calls] == list(model_loader.MODEL_FILENAMES)
    assert all(
        call["repo_id"] == model_loader.EXPECTED_MODEL_REPO_ID
        and call["repo_type"] == "model"
        and call["revision"] == "b" * 40
        and call["token"] == "test-only-not-a-credential"
        for call in calls
    )
    assert all(Path(path).is_file() for path in downloaded.values())


def test_model_download_rejects_public_repository(monkeypatch):
    downloads = []

    monkeypatch.setenv("HF_TOKEN", "test-only-not-a-credential")
    monkeypatch.setenv("MODEL_REPO_ID", model_loader.EXPECTED_MODEL_REPO_ID)
    monkeypatch.setenv("MODEL_REVISION", "c" * 40)

    monkeypatch.setattr(
        "huggingface_hub.HfApi.model_info",
        Mock(return_value=SimpleNamespace(private=False)),
    )
    monkeypatch.setattr(
        "huggingface_hub.hf_hub_download",
        lambda **kwargs: downloads.append(kwargs),
    )

    with pytest.raises(PermissionError, match="must be private"):
        model_loader._download_model_files()

    assert downloads == []
