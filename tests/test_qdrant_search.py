from unittest.mock import MagicMock, patch

import pytest
import requests

from backend.retrieval import dense

QUERY_URL = "https://qdrant.example.com/collections/chunks/points/query"


def _response(status: int, body: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.json.return_value = body or {}
    if status >= 400:
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError(response=resp)
    return resp


def _hits(*pairs: tuple[int, float]) -> dict:
    return {"result": {"points": [{"id": i, "score": s} for i, s in pairs]}}


@pytest.fixture(autouse=True)
def _qdrant_env(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "https://qdrant.example.com/")
    monkeypatch.setenv("QDRANT_API_KEY", "qd-key")
    monkeypatch.setattr(dense, "_qdrant_session", None)


@pytest.fixture
def session():
    with patch.object(dense.requests, "Session") as session_cls:
        yield session_cls.return_value


def test_returns_postgres_rows_in_qdrant_order_with_scores(session):
    session.post.return_value = _response(200, _hits((7, 0.91), (3, 0.85)))
    rows = {3: {"id": 3, "chunk_text": "three"}, 7: {"id": 7, "chunk_text": "seven"}}

    with patch.object(dense, "_fetch_chunks", return_value=rows) as fetch:
        results = dense.dense_search("q", query_embedding=[0.1, 0.2], top_k=2)

    assert results == [
        {"id": 7, "chunk_text": "seven", "similarity": 0.91},
        {"id": 3, "chunk_text": "three", "similarity": 0.85},
    ]
    fetch.assert_called_once_with([7, 3], dense._DEFAULT_DSN)

    args, kwargs = session.post.call_args
    assert args[0] == QUERY_URL
    assert kwargs["headers"] == {"api-key": "qd-key"}
    assert kwargs["json"]["query"] == [0.1, 0.2]
    assert kwargs["json"]["limit"] == 2
    assert "filter" not in kwargs["json"]


def test_rxcui_becomes_a_payload_filter(session):
    session.post.return_value = _response(200, _hits((1, 0.5)))
    with patch.object(dense, "_fetch_chunks", return_value={1: {"id": 1}}):
        dense.dense_search("q", query_embedding=[0.1], rxcui="161")

    body = session.post.call_args.kwargs["json"]
    assert body["filter"] == {"must": [{"key": "rxcui", "match": {"value": "161"}}]}


def test_no_hits_skips_postgres(session):
    session.post.return_value = _response(200, _hits())
    with patch.object(dense, "_fetch_chunks") as fetch:
        assert dense.dense_search("q", query_embedding=[0.1]) == []
    fetch.assert_not_called()


def test_hits_missing_from_postgres_are_dropped(session):
    session.post.return_value = _response(200, _hits((1, 0.9), (99, 0.8)))
    with patch.object(dense, "_fetch_chunks", return_value={1: {"id": 1}}):
        results = dense.dense_search("q", query_embedding=[0.1])
    assert [r["id"] for r in results] == [1]


def test_retries_on_503_then_succeeds(session):
    session.post.side_effect = [_response(503), _response(200, _hits((1, 0.9)))]
    with patch.object(dense, "_fetch_chunks", return_value={1: {"id": 1}}), patch.object(dense.time, "sleep"):
        results = dense.dense_search("q", query_embedding=[0.1])
    assert [r["id"] for r in results] == [1]
    assert session.post.call_count == 2


def test_one_session_is_reused_across_searches():
    with patch.object(dense.requests, "Session") as session_cls, patch.object(
        dense, "_fetch_chunks", return_value={1: {"id": 1}}
    ):
        session_cls.return_value.post.return_value = _response(200, _hits((1, 0.9)))
        dense.dense_search("q", query_embedding=[0.1])
        dense.dense_search("q", query_embedding=[0.1])
    assert session_cls.call_count == 1
