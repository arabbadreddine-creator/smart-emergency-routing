from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
import json
from datetime import datetime

TOPIC = "patient_events"
_producer = None


def get_producer():
    """Connexion Kafka paresseuse — ne plante jamais à l'import du module"""
    global _producer
    if _producer is None:
        _producer = KafkaProducer(
            bootstrap_servers=['localhost:9092'],
            value_serializer=lambda v: json.dumps(v).encode('utf-8'),
            request_timeout_ms=3000,
            api_version_auto_timeout_ms=3000,
        )
    return _producer


def kafka_disponible():
    """Test rapide de disponibilité, utilisable avant la démo"""
    try:
        get_producer()
        return True
    except Exception:
        return False


def publier_evenement(recommandation, patient):
    """Publie un événement dans Kafka après une recommandation"""
    evenement = {
        "timestamp"     : datetime.now().isoformat(),
        "patient_id"    : patient.get("_id", ""),
        "patient_nom"   : f"{patient.get('nom', '')} {patient.get('prenom', '')}",
        "age"           : patient.get("age", 0),
        "ville"         : patient.get("adresse_patient", {}).get("ville", ""),
        "type_cas"      : patient.get("type_cas", ""),
        "niveau_urgence": patient.get("niveau_urgence", ""),
        "militaire"     : patient.get("militaire", False),
        "hopital_id"    : recommandation.get("hopital_id", ""),
        "hopital_nom"   : recommandation.get("hopital_nom", ""),
        "score"         : recommandation.get("score", 0),
        "statut"        : recommandation.get("statut", "")
    }

    producer = get_producer()
    producer.send(TOPIC, value=evenement)
    producer.flush()
    print(f"Evenement publie dans Kafka : {patient.get('nom')} -> {recommandation.get('hopital_nom')}")
    return evenement