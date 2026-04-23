from fastapi import FastAPI
from llm_chatgpt import run_agent
from huggingface_utils import hugembeddings
from db import get_pool, init_pool
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    # Allowed origins everything for testing, once deployed replace with your frontend URL KONRAD!!
    # allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def root():
    return {"message": "RAG backend is running"}

@app.get("/query")
def query(q: str):
    print("Query hit:", q)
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