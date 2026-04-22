import psycopg2
import os

DB_CONFIG = {
    "dbname": os.getenv("DB_NAME", "rag"),
    "user": os.getenv("DB_USER", "myuser"),
    "password": os.getenv("DB_PASSWORD", "mypassword"),
    "host": os.getenv("DB_HOST", "localhost"),
    "port": os.getenv("DB_PORT", "5432"),
}

SQL = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rust_chunks (
    id SERIAL PRIMARY KEY,
    content TEXT,
    url TEXT,
    section TEXT,
    embedding VECTOR(384)
);

CREATE INDEX IF NOT EXISTS rust_chunks_embedding_idx
ON rust_chunks
USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
"""


def main():
    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = True

    cur = conn.cursor()

    print("Creating extension + table...")

    cur.execute(SQL)

    print("Database initialized successfully")

    cur.close()
    conn.close()


if __name__ == "__main__":
    main()