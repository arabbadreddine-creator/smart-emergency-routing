from kafka import KafkaConsumer
import json
from collections import defaultdict

# ── Connexion au topic Kafka ───────────────────────────────
consumer = KafkaConsumer(
    "patient_events",
    bootstrap_servers=['localhost:9092'],
    auto_offset_reset='earliest',
    value_deserializer=lambda v: json.loads(v.decode('utf-8'))
)

# ── Statistiques en mémoire ────────────────────────────────
stats = {
    "total_recommandations" : 0,
    "par_hopital"           : defaultdict(int),
    "par_type_cas"          : defaultdict(int),
    "par_niveau_urgence"    : defaultdict(int),
    "par_ville"             : defaultdict(int),
    "score_moyen"           : []
}


def afficher_stats():
    """Affiche les statistiques en temps réel"""
    print("\n" + "="*55)
    print("   STATISTIQUES EN TEMPS REEL")
    print("="*55)
    print(f"Total recommandations : {stats['total_recommandations']}")

    print("\nPar hopital :")
    for hopital, count in stats["par_hopital"].items():
        print(f"  {hopital} : {count}")

    print("\nPar type de cas :")
    for cas, count in stats["par_type_cas"].items():
        print(f"  {cas} : {count}")

    print("\nPar niveau urgence :")
    for urgence, count in stats["par_niveau_urgence"].items():
        print(f"  {urgence} : {count}")

    if stats["score_moyen"]:
        moyenne = sum(stats["score_moyen"]) / len(stats["score_moyen"])
        print(f"\nScore moyen : {round(moyenne, 1)}/100")
    print("="*55)


def mettre_a_jour_capacite(hopital_id):
    """Ancienne logique de mise à jour de capacité conservée pour compatibilité."""
    print(f"Capacite non modifiee par le consumer pour : {hopital_id}")


def traiter_evenement(evenement):
    """Traite un événement reçu depuis Kafka"""
    stats["total_recommandations"] += 1
    stats["par_hopital"][evenement["hopital_nom"]] += 1
    stats["par_type_cas"][evenement["type_cas"]] += 1
    stats["par_niveau_urgence"][evenement["niveau_urgence"]] += 1
    stats["par_ville"][evenement["ville"]] += 1
    stats["score_moyen"].append(evenement["score"])

    # Afficher les stats toutes les 5 recommandations
    if stats["total_recommandations"] % 5 == 0:
        afficher_stats()


# ── LANCEMENT ─────────────────────────────────────────────
if __name__ == "__main__":
    print("Consumer Kafka démarré — en attente d'événements...")
    print("Appuie sur CTRL+C pour arrêter\n")

    try:
        for message in consumer:
            evenement = message.value
            print(f"Recu : {evenement['patient_nom']} → {evenement['hopital_nom']} (score: {evenement['score']})")
            traiter_evenement(evenement)
    except KeyboardInterrupt:
        print("\nConsumer arrêté")
        afficher_stats()