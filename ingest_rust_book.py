import json
import psycopg2
from huggingface_utils import hugembeddings, text_splitter
from setup_db import DB_CONFIG

# -----------------------------
# CONFIG
# -----------------------------


# -----------------------------
# DB CONNECTION
# -----------------------------
conn = psycopg2.connect(**DB_CONFIG)
cur = conn.cursor()


# -----------------------------
# UTILS
# -----------------------------
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# -----------------------------
# INGEST FUNCTION
# -----------------------------
def ingest(data):

    for page in data:
        url = page.get("url", "")
        raw_chunks = page.get("html", "")
        section = page.get("title", [])

        split_chunks = text_splitter.split_text(raw_chunks)

        for chunk in split_chunks:
            chunk = chunk.strip()
            if not chunk:
                continue

            print(f"Embedding: {section} | {chunk[:50]}...")
            vec = hugembeddings.embed_query(chunk)

            cur.execute(
                """
                INSERT INTO rust_chunks (content, url, section, embedding)
                VALUES (%s, %s, %s, %s)
                """,
                (chunk, url, section, vec)
            )

    conn.commit()
    print("Ingestion complete")


# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    data = load_json("rust_book_scrape.json")
    print(f"Loaded pages: {len(data)}")
    ingest(data)