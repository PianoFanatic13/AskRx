import argparse
import logging
import os

import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from tqdm import tqdm

load_dotenv()

log = logging.getLogger(__name__)

_DEFAULT_DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/asrx")
_COLLECTION = "chunks"


def _count(dsn: str, start_id: int, limit: int) -> int:
    with psycopg.connect(dsn) as conn:
        total = conn.execute("SELECT count(*) FROM chunks WHERE id > %s", (start_id,)).fetchone()[0]
    return min(total, limit) if limit else total


def _points(dsn: str, start_id: int, limit: int):
    """Stream chunks as Qdrant points; the point id is the chunk id so results map back to Postgres rows."""
    sql = "SELECT id, rxcui, embedding FROM chunks WHERE id > %s ORDER BY id"
    if limit:
        sql += f" LIMIT {int(limit)}"
    with psycopg.connect(dsn) as conn:
        register_vector(conn)
        with conn.cursor(name="qdrant_upload") as cur:
            cur.itersize = 1000
            cur.execute(sql, (start_id,))
            for chunk_id, rxcui, embedding in cur:
                yield PointStruct(
                    id=chunk_id,
                    vector=embedding.tolist(),
                    payload={"rxcui": rxcui} if rxcui else {},
                )


def upload(dsn: str, start_id: int, limit: int, batch_size: int, parallel: int) -> None:
    client = QdrantClient(
        url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"], prefer_grpc=True, timeout=120
    )
    total = _count(dsn, start_id, limit)
    points = tqdm(_points(dsn, start_id, limit), total=total, desc="Uploading")
    client.upload_points(
        _COLLECTION, points, batch_size=batch_size, parallel=parallel, max_retries=5, wait=True
    )
    log.info("collection now holds %d points", client.count(_COLLECTION, exact=True).count)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Upload chunk embeddings from Postgres to a Qdrant collection (idempotent: points are upserted by chunk id)."
    )
    parser.add_argument("--dsn", default=_DEFAULT_DSN)
    parser.add_argument("--start-id", default=0, type=int, help="Resume after this chunk id")
    parser.add_argument("--limit", default=0, type=int, help="Upload only this many chunks (0 = all)")
    parser.add_argument("--batch-size", default=128, type=int)
    parser.add_argument("--parallel", default=2, type=int)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    upload(args.dsn, args.start_id, args.limit, args.batch_size, args.parallel)


if __name__ == "__main__":
    main()
