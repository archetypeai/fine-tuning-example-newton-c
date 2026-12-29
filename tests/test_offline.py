"""Network-free tests: the official client is faked (python -m pytest)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO), str(REPO / "5_evaluate")]
import atai_ft  # noqa: E402
import evaluate_results  # noqa: E402
import jos  # noqa: E402


class FakeClient:
    """Stands in for ArchetypeAI: records POSTs and uploads, answers GETs from a list."""
    api_endpoint = "https://x/api"

    def __init__(self, gets=()):
        self.gets, self.posts, self.uploads = list(gets), [], []
        self.files = self.local = self

    def get_metadata(self, file_id):
        if file_id not in [name for name, _ in self.uploads]:
            raise atai_ft.ApiError({}, status_code=404)
        return {"is_valid": True}

    def upload(self, path):
        self.uploads.append((Path(path).name, Path(path).read_text()))
        return {"file_id": Path(path).name}

    def requests_get(self, url, params=None):
        answer = self.gets.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def requests_post(self, url, data_payload, additional_headers=None, idempotent=False):
        self.posts.append((url, json.loads(data_payload), idempotent))
        return {"id": "ftj_1"}

    def requests_download(self, url):
        return SimpleNamespace(text=url)


@pytest.fixture
def use(monkeypatch):
    def install(*gets):
        fake = FakeClient(gets)
        for module in (atai_ft, jos):
            monkeypatch.setattr(module, "client", lambda: fake)
        monkeypatch.setattr(atai_ft.time, "sleep", lambda _: None)
        return fake
    return install


@pytest.mark.parametrize("endpoint", ["https://platform.u1.archetypeai.app", "https://platform.u1.archetypeai.app/api/"])
def test_client_is_tagged(monkeypatch, endpoint):
    monkeypatch.setenv("ATAI_API_KEY", "k")
    monkeypatch.setenv("ATAI_API_ENDPOINT", endpoint)
    client = atai_ft.client.__wrapped__()
    assert client.api_endpoint == "https://platform.u1.archetypeai.app/api"
    assert client.auth_headers["X-Atai-Client"] == "agent_skills"


def test_upload_uses_the_given_name(use, tmp_path):
    fake = use()
    (tmp_path / "train.jsonl").write_text("{}")
    for _ in range(2):  # the second time it is reused, not replaced
        assert atai_ft.upload_file(tmp_path / "train.jsonl", "newton_c_train_1.jsonl") == "newton_c_train_1.jsonl"
    assert fake.uploads == [("newton_c_train_1.jsonl", "{}")]


def test_create_is_sent_once_with_both_file_lists(use):
    fake = use()
    atai_ft.create_newton_job(["t.jsonl"], ["v.jsonl"], name="run", seed=42)
    [(url, body, idempotent)] = fake.posts
    assert url == "https://x/api/fine-tuning/jobs" and idempotent is False
    assert (body["model"], body["name"], body["seed"], body["method"]["type"]) == ("newton", "run", 42, "lora")
    assert body["validation_files"] == [{"type": "plain", "file_id": "v.jsonl", "format": "jsonl"}]


def test_watch_shows_the_workers_error_and_survives_an_outage(use, capsys):
    log = {"id": "e1", "level": "FAILED", "type": "training.failed", "message": "Read-only file system"}
    use({"status": "RUNNING"}, {"data": [log]}, atai_ft.ApiError({}, status_code=503),
        {"status": "FAILED"}, {"data": [log]})
    assert not atai_ft.succeeded(atai_ft.watch("ftj_1"))
    assert capsys.readouterr().out.count("Read-only file system") == 1


def test_completed_needs_a_good_outcome():
    assert atai_ft.succeeded({"status": "COMPLETED", "outcome": "SUCCESS"})
    assert not atai_ft.succeeded({"status": "COMPLETED", "outcome": "FAILED"})


def test_outputs_follow_the_cursor_and_keep_one_api_prefix(use):
    use({"data": [3, 2], "has_more": True, "next_cursor": "c"}, {"data": [1], "has_more": False})
    assert jos.get_outputs("job_1") == [1, 2, 3]
    assert jos.fetch_output_text("/api/files/fil_1/content") == "https://x/api/files/fil_1/content"


def test_longest_class_wins():
    classes = ["Basketball", "BasketballDunk"]
    assert evaluate_results.predicted_class("Basketball Dunk", classes) == "BasketballDunk"
    result = evaluate_results.score(["BasketballDunk", "Basketball"], ["Basketball", "Basketball"], classes)
    assert (result["correct"], result["n"]) == (1, 2)
