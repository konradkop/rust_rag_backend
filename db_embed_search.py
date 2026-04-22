from db import get_pool

def retrieve_chunks(query_embedding, k=5):
    pool = get_pool()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT content, url, section
                FROM rust_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (query_embedding, k)
            )

            return cur.fetchall()

    finally:
        pool.putconn(conn)