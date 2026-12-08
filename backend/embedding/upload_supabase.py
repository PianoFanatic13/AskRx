import argparse
import logging
import os

import psycopg
from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from tqdm import tqdm

load_dotenv()

log = logging.getLogger(__name__)

_DEFAULT_DSN = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/asrx")

_COLUMNS = (
    "id, setid, drug_name, rxcui, dosage_form, route, loinc_code, loinc_source, "
    "section_title_path, section_type, chunk_text, token_count, merged, merged_title_paths, created_at"
)

# db/schema.sql without the embedding column: vectors live in Qdrant, and
# leaving them out is what lets the corpus fit in Supabase's 500MB free tier.
_TABLE = """
CREATE TABLE IF NOT EXISTS chunks (
    id                  BIGSERIAL PRIMARY KEY,
    setid               TEXT NOT NULL,
    drug_name           TEXT NOT NULL,
    rxcui               TEXT,
    dosage_form         TEXT,
    route               TEXT,
    loinc_code          TEXT,
    loinc_source        TEXT CHECK (loinc_source IN ('direct', 'inherited', 'title_inferred')),
    section_title_path  TEXT[],
    section_type        TEXT CHECK (section_type IN (
                            'standard', 'medication_guide', 'ppi', 'otc_drug_facts',
                            'patient_counseling', 'clinical_pharmacology'
                        )),
    chunk_text          TEXT NOT NULL,
    token_count         INTEGER NOT NULL,
    merged              BOOLEAN NOT NULL DEFAULT FALSE,
    merged_title_paths  JSONB,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

# Built after the load, which is much faster than maintaining them row by row.
_INDEXES = (
    "CREATE INDEX IF NOT EXISTS chunks_fts_idx ON chunks USING GIN (to_tsvector('english', chunk_text))",
    "CREATE INDEX IF NOT EXISTS chunks_rxcui_idx ON chunks (rxcui)",
    "CREATE INDEX IF NOT EXISTS chunks_setid_idx ON chunks (setid)",
    "CREATE INDEX IF NOT EXISTS chunks_loinc_idx ON chunks (loinc_code)",
)

# Supabase serves every table in the public schema over its web API. Row level
# security with no policies blocks that, while the table owner the app connects
# as is unaffected. The checkpoint tables hold users' conversations.
_PRIVATE_TABLES = ("chunks", "checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations")


def upload(source_dsn: str, target_dsn: str) -> None:
    with psycopg.connect(target_dsn, autocommit=True) as target:
        target.execute("SET statement_timeout = 0")
        target.execute(_TABLE)
        if target.execute("SELECT EXISTS (SELECT 1 FROM chunks)").fetchone()[0]:
            log.info("target chunks table already has rows, skipping the copy")
        else:
            _copy(source_dsn, target)

        for statement in _INDEXES:
            log.info("%s", statement)
            target.execute(statement)
        target.execute("SELECT setval(pg_get_serial_sequence('chunks', 'id'), (SELECT max(id) FROM chunks))")

        with PostgresSaver.from_conn_string(target_dsn) as checkpointer:
            checkpointer.setup()
        for table in _PRIVATE_TABLES:
            target.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        target.execute("ANALYZE chunks")

        rows, size = target.execute(
            "SELECT (SELECT count(*) FROM chunks), pg_size_pretty(pg_database_size(current_database()))"
        ).fetchone()
        log.info("target holds %d chunks, database size %s", rows, size)


def _copy(source_dsn: str, target: psycopg.Connection) -> None:
    """Stream every chunk across in one transaction, so a dropped connection leaves no partial table."""
    with (
        psycopg.connect(source_dsn) as source,
        source.cursor() as read,
        target.transaction(),
        target.cursor() as write,
        read.copy(f"COPY (SELECT {_COLUMNS} FROM chunks ORDER BY id) TO STDOUT (FORMAT BINARY)") as outgoing,
        write.copy(f"COPY chunks ({_COLUMNS}) FROM STDIN (FORMAT BINARY)") as incoming,
        tqdm(unit="B", unit_scale=True, desc="Copying", mininterval=10) as progress,
    ):
        for data in outgoing:
            incoming.write(data)
            progress.update(len(data))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy chunks (without embeddings) from local Postgres to Supabase and build its indexes."
    )
    parser.add_argument("--source-dsn", default=_DEFAULT_DSN)
    parser.add_argument("--target-dsn", default=os.getenv("SUPABASE_DB_URL"), help="Defaults to SUPABASE_DB_URL")
    args = parser.parse_args()
    if not args.target_dsn:
        parser.error("set SUPABASE_DB_URL or pass --target-dsn")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    upload(args.source_dsn, args.target_dsn)


if __name__ == "__main__":
    main()
