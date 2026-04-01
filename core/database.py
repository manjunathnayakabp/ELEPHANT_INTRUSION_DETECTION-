import sqlite3
from datetime import datetime
import os

# Define where the database file will live
DB_PATH = 'data/elephant_logs.db'

def init_db():
    """Creates the database and the table if they don't exist."""
    # Ensure the data directory exists
    os.makedirs('data', exist_ok=True)
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Create a simple table with an ID, a Timestamp, and the Event Details
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            event_type TEXT
        )
    ''')
    conn.commit()
    conn.close()
    print("[DATABASE] SQLite initialized successfully.")

def log_intrusion():
    """Saves a new elephant detection event to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Get the exact current date and time
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    cursor.execute("INSERT INTO alerts (timestamp, event_type) VALUES (?, ?)", 
                   (now, "Elephant Detected - Deterrence Activated"))
    
    conn.commit()
    conn.close()
    print(f"[DATABASE] Logged new event at {now}")

def get_recent_logs(limit=5):
    """Fetches the most recent logs to display on the web dashboard."""
    try:
        conn = sqlite3.connect(DB_PATH)
        cursor = conn.cursor()
        # Grab the newest rows first
        cursor.execute("SELECT timestamp, event_type FROM alerts ORDER BY id DESC LIMIT ?", (limit,))
        logs = cursor.fetchall()
        conn.close()
        return logs
    except sqlite3.OperationalError:
        # If the database hasn't been created yet, return an empty list
        return []

# Run this once when the file is loaded to ensure the DB exists
init_db()