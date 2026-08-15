from pymongo import MongoClient
import os

# En Docker : MONGO_URI pointe vers le service "mongodb"
# En local  : fallback sur localhost
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017/")
MONGO_DB  = os.environ.get("MONGO_DB", "EmergencyDB")

client = MongoClient(MONGO_URI)
db     = client[MONGO_DB]

hopitaux        = db["hospitals"]
patients        = db["patients"]
recommandations = db["recommandation"]

db.list_collection_names()
print(f"Connexion MongoDB reussie ! ({MONGO_URI})")