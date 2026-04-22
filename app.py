from fastapi import FastAPI
from llm_ollama import run_agent
from huggingface_utils import hugembeddings
from db import get_pool, init_pool
app = FastAPI()

@app.get("/")
def root():
    return {"message": "RAG backend is running"}

@app.get("/query")
def query(q: str):
    answer = run_agent(q)
    return {
        "question": q,
        "answer": answer
    }

@app.on_event("startup")
def startup():
    init_pool()
    pool = get_pool()
    conn = pool.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("SET ivfflat.probes = 10;")
        conn.commit()
    finally:
        pool.putconn(conn)

    print("Loading embedding model...")
    hugembeddings.embed_query("warmup")
    answer = run_agent('What is Rust?')
    print("Model answer is", answer)
    print("Model loaded successfully...")