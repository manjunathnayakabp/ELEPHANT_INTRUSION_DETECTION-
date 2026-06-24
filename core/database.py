from pymongo import MongoClient
import time
from datetime import datetime

# ==========================================
# MONGODB CONFIGURATION
# ==========================================
# For local edge deployment: 'mongodb://localhost:27017/'
# For cloud sync (Atlas): 'mongodb+srv://<user>:<password>@cluster.mongodb.net/'
MONGO_URI = 'mongodb://localhost:27017/'

try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    db = client['krushi_edge_defense']
    collection = db['intrusion_logs']
except Exception as e:
    print(f"[CRITICAL] Failed to initialize MongoDB client: {e}")

def init_db():
    """Pings the MongoDB server to ensure the connection is active."""
    try:
        # The ismaster command is cheap and requires no auth
        client.admin.command('ismaster')
        print("[DATABASE] MongoDB Telemetry Pipeline Online!")
    except Exception as e:
        print(f"[ERROR] MongoDB Connection Refused. Is the database running? Error: {e}")

def log_intrusion():
    """Constructs a JSON document and inserts it into the NoSQL collection."""
    try:
        # In NoSQL, we can easily add dynamic fields later (like GPS or Temp)
        event_document = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "unix_time": time.time(),
            "event_type": "Seismic & Vision Trigger",
            "threat_level": "CRITICAL",
            "action": "Hardware Deterrence Deployed"
        }
        
        collection.insert_one(event_document)
        print(f"[DATABASE] Intrusion logged to MongoDB at {event_document['timestamp']}")
    except Exception as e:
        print(f"[ERROR] Failed to write to MongoDB: {e}")

def get_recent_logs(limit=5):
    """Retrieves the latest logs and formats them for the React frontend."""
    try:
        # Sort by unix_time descending (-1) to get the newest first
        cursor = collection.find().sort("unix_time", -1).limit(limit)
        
        formatted_logs = []
        for doc in cursor:
            # Map the MongoDB document back to the [Timestamp, Event] array format our React UI expects
            formatted_logs.append([doc["timestamp"], doc["event_type"]])
            
        return formatted_logs
    except Exception as e:
        print(f"[ERROR] Failed to read from MongoDB: {e}")
        return []