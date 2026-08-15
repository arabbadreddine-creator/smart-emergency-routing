"""
Script à lancer UNE SEULE FOIS avant la soutenance,
pour pré-entraîner les modèles NLP (scikit-learn) et éviter tout entraînement en direct.
"""
from nlp_interpreter import (
    _obtenir_modele_sk,
    CHEMIN_MODELE_SK_CAS,
    CHEMIN_MODELE_SK_URGENCE,
    TYPES_CAS_CLES,
    URGENCE_CLES,
)

print("Entrainement du modele 'type de cas'...")
modele_cas = _obtenir_modele_sk("type_cas", CHEMIN_MODELE_SK_CAS, TYPES_CAS_CLES)
print(f"  -> {'OK' if modele_cas else 'ECHEC'}")

print("\nEntrainement du modele 'urgence'...")
modele_urgence = _obtenir_modele_sk("urgence", CHEMIN_MODELE_SK_URGENCE, URGENCE_CLES)
print(f"  -> {'OK' if modele_urgence else 'ECHEC'}")

print("\nPre-entrainement termine ! Les fichiers .pkl sont prets pour la demo.")