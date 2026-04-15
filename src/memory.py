import sqlite3
from datetime import datetime

DB_PATH = 'manas_audit_ledger.db'

def init_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS Chat_Logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            user_query TEXT,
            qwen_response TEXT
        )
    ''')
    conn.commit()
    return conn

def log_to_sql(user_query: str, qwen_response: str):
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    cursor = conn.cursor()
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT INTO Chat_Logs (timestamp, user_query, qwen_response)
        VALUES (?, ?, ?)
    ''', (current_time, user_query, qwen_response))
    conn.commit()
    conn.close()