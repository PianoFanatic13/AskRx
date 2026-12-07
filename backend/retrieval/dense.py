import logging
import os
import time

import psycopg
import requests
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

load_dotenv()

log = logging.getLogger(__name__)

_DEFAULT_DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/asrx")
_EMBED_MODEL = "baai/bge-large-en-v1.5"
_EMBED_URL = "https://openrouter.ai/api/v1/embeddings"
_QDRANT_COLLECTION = "chunks"

_COLUMNS = """
    id, setid, drug_name, rxcui, loinc_code, section_title_path, section_type,
    chunk_text, token_count
"""

# IVFFlat searches only this many of the index's 100 clusters per query. The
# default of 1 found just 43% of the true top 10 on unfiltered queries; more
# probes trade latency for recall, and some higher values make Postgres skip
# the index for a slow exact scan, so change this only with a measurement.
_IVFFLAT_PROBES = 10

# ORDER BY uses the raw <=> expression (not the derived "similarity" alias) so
# Postgres recognizes it against the chunks_embedding_idx IVFFlat index and
# runs an approximate nearest-neighbor search instead of a full sort.
_QUERY = """
    SELECT {columns},
           1 - (embedding <=> %(query_vector)s::vector) AS similarity
    FROM chunks
    {rxcui_filter}
    ORDER BY embedding <=> %(query_vector)s::vector
    LIMIT %(top_k)s
"""

_qdrant_session: requests.Session | None = None


def _post_json(post, url: str, *, what: str, **kwargs) -> dict:
    """POST and return the JSON body, retrying 429/5xx and transient network errors.

    Backoff pattern matches pipeline/rxnorm.py. Other HTTP errors (for
    example a 402 out-of-credits) are not retried and surface immediately.
    """
    retries = 3
    for attempt in range(retries):
        try:
            resp = post(url, timeout=15, **kwargs)
            resp.raise_for_status()
            return resp.json()
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt
            log.warning("%s request failed (%s), retrying in %ds", what, e, wait)
            time.sleep(wait)
        except requests.exceptions.HTTPError as e:
            if e.response.status_code in (429, 500, 502, 503, 504):
                if attempt == retries - 1:
                    raise
                wait = 2 ** attempt
                log.warning("%s HTTP %d, retrying in %ds", what, e.response.status_code, wait)
                time.sleep(wait)
            else:
                raise


def _embed_query(text: str) -> list[float]:
    """Embed a single query string via OpenRouter (BGE-large-en-v1.5).

    OpenRouter returns unit-length vectors that match the locally computed
    ingestion embeddings (cosine 1.0 on corpus chunks), so they can query the
    existing corpus as-is.
    """
    token = os.environ["OPENROUTER_API_KEY"]
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"model": _EMBED_MODEL, "input": text}
    body = _post_json(requests.post, _EMBED_URL, what="Embedding", headers=headers, json=payload)
    return body["data"][0]["embedding"]


def _qdrant_search(query_embedding: list[float], rxcui: str | None, top_k: int) -> list[tuple[int, float]]:
    """Return (chunk id, cosine similarity) pairs from Qdrant, best first.

    One shared session keeps the TLS connection open between searches; a new
    connection per search cost about 0.6s from a laptop versus about 50ms
    when reused. Quantized vectors are searched first, then the best
    candidates are rescored against the full-precision originals.
    """
    global _qdrant_session
    if _qdrant_session is None:
        _qdrant_session = requests.Session()

    body = {
        "query": query_embedding,
        "limit": top_k,
        "params": {"hnsw_ef": 128, "quantization": {"rescore": True, "oversampling": 2.0}},
    }
    if rxcui is not None:
        body["filter"] = {"must": [{"key": "rxcui", "match": {"value": rxcui}}]}

    url = f"{os.environ['QDRANT_URL'].rstrip('/')}/collections/{_QDRANT_COLLECTION}/points/query"
    data = _post_json(
        _qdrant_session.post, url, what="Qdrant", headers={"api-key": os.environ["QDRANT_API_KEY"]}, json=body
    )
    return [(p["id"], p["score"]) for p in data["result"]["points"]]


def _fetch_chunks(ids: list[int], dsn: str) -> dict[int, dict]:
    """Load chunk rows by id in a single query."""
    with psycopg.connect(dsn) as conn, conn.cursor(row_factory=dict_row) as cur:
        cur.execute(f"SELECT {_COLUMNS} FROM chunks WHERE id = ANY(%s)", (ids,))
        return {row["id"]: row for row in cur.fetchall()}


def dense_search(
    query_text: str,
    *,
    query_embedding: list[float] | None = None,
    rxcui: str | None = None,
    top_k: int = 30,
    dsn: str = _DEFAULT_DSN,
) -> list[dict]:
    """Semantic search over chunk embeddings, ranked by cosine similarity.

    Embeds query_text via the hosted BGE-large model (unit-length vectors,
    matching ingestion) unless query_embedding is supplied directly — tests
    and other callers that already have a vector can bypass the API call
    entirely.

    When QDRANT_URL is set, Qdrant finds the nearest chunk ids and their text
    is then read from Postgres by id. Otherwise pgvector in Postgres does both.
    """
    if query_embedding is None:
        query_embedding = _embed_query(query_text)

    if os.getenv("QDRANT_URL"):
        hits = _qdrant_search(query_embedding, rxcui, top_k)
        if not hits:
            return []
        rows = _fetch_chunks([chunk_id for chunk_id, _ in hits], dsn)
        missing = [chunk_id for chunk_id, _ in hits if chunk_id not in rows]
        if missing:
            log.warning("Qdrant returned %d chunk ids not found in Postgres: %s", len(missing), missing[:5])
        return [{**rows[chunk_id], "similarity": score} for chunk_id, score in hits if chunk_id in rows]

    rxcui_filter = "WHERE rxcui = %(rxcui)s" if rxcui is not None else ""
    sql = _QUERY.format(columns=_COLUMNS, rxcui_filter=rxcui_filter)

    params = {"query_vector": query_embedding, "top_k": top_k}
    if rxcui is not None:
        params["rxcui"] = rxcui

    with psycopg.connect(dsn) as conn:
        register_vector(conn)
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute("SELECT set_config('ivfflat.probes', %s, true)", (str(_IVFFLAT_PROBES),))
            cur.execute(sql, params)
            return cur.fetchall()
