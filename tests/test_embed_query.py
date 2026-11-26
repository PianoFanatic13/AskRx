from unittest.mock import MagicMock, patch

import pytest
import requests

from backend.retrieval import dense


def _response(status: int, body: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = body or {}
    if status >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(response=resp)
    return resp


@pytest.fixture(autouse=True)
def _api_key(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")


def test_returns_embedding_and_calls_openrouter_with_model_and_key():
    ok = _response(200, {"data": [{"embedding": [0.1, 0.2, 0.3]}]})
    with patch.object(dense.requests, "post", return_value=ok) as post:
        assert dense._embed_query("metformin side effects") == [0.1, 0.2, 0.3]

    args, kwargs = post.call_args
    assert args[0] == "https://openrouter.ai/api/v1/embeddings"
    assert kwargs["json"] == {"model": "baai/bge-large-en-v1.5", "input": "metformin side effects"}
    assert kwargs["headers"]["Authorization"] == "Bearer test-key"


def test_retries_on_429_then_succeeds():
    ok = _response(200, {"data": [{"embedding": [1.0]}]})
    with patch.object(dense.requests, "post", side_effect=[_response(429), ok]) as post, patch.object(
        dense.time, "sleep"
    ):
        assert dense._embed_query("x") == [1.0]
    assert post.call_count == 2


def test_out_of_credits_402_is_not_retried():
    with patch.object(dense.requests, "post", return_value=_response(402)) as post, pytest.raises(
        requests.exceptions.HTTPError
    ):
        dense._embed_query("x")
    assert post.call_count == 1
