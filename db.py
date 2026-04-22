from psycopg2.pool import SimpleConnectionPool
from setup_db import DB_CONFIG

pool = None

def init_pool():
    global pool
    pool = SimpleConnectionPool(1, 10, **DB_CONFIG)

def get_pool():
    return pool