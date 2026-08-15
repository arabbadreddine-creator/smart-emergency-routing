import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pickle
from config import recommandations, hopitaux

# ── Encodeurs pour convertir le texte en nombres ──────────
enc_cas     = LabelEncoder()
enc_urgence = LabelEncoder()
enc_hopital = LabelEncoder()


def charger_donnees():
    """Charge l'historique des recommandations depuis MongoDB"""
    data = list(recommandations.find())

    if len(data) < 50:
        print(f"Pas assez de données : {len(data)} recommandations")
        print("On génère des données d'entraînement...")
        return generer_donnees_synthetiques()

    df = pd.DataFrame(data)
    # Si le jeu de données MongoDB n'a pas les colonnes attendues, utiliser des données synthétiques
    colonnes_attendues = ["age", "militaire", "conjoint", "en_zone",
                          "type_cas", "niveau_urgence", "hopital_id"]
    if not all(c in df.columns for c in colonnes_attendues):
        print("Données MongoDB incomplètes (colonnes manquantes). Génération de données synthétiques...")
        return generer_donnees_synthetiques()
    return df


def generer_donnees_synthetiques():
    """Génère des données d'entraînement basées sur la logique métier"""
    donnees = []

    cas_hopitaux = {
        "accident_Rabat"    : ("h01", "Hopital Moulay Youssef"),
        "accident_Sale"     : ("h01", "Hopital Moulay Youssef"),
        "accident_Temara"   : ("h01", "Hopital Moulay Youssef"),
        "accident_autre"    : ("h02", "Hopital Avicenne"),
        "agression_Rabat"   : ("h01", "Hopital Moulay Youssef"),
        "agression_autre"   : ("h02", "Hopital Avicenne"),
        "mineur"            : ("h03", "Hopital d'Enfants"),
        "militaire"         : ("h04", "Hopital Militaire Mohammed V"),
        "blessure_tete"     : ("h05", "Hopital des Specialites"),
        "accouchement"      : ("h06", "Maternite Souissi"),
        "brulure"           : ("h07", "Hopital Mohammed VI"),
        "crise_cardiaque"   : ("h07", "Hopital Mohammed VI"),
        "diabete"           : ("h07", "Hopital Mohammed VI"),
        "epilepsie"         : ("h07", "Hopital Mohammed VI"),
        "malaise"           : ("h07", "Hopital Mohammed VI"),
    }

    villes_zone = ["Rabat", "Sale", "Temara"]
    types_cas   = ["accident", "agression", "blessure_tete",
                   "accouchement", "brulure", "crise_cardiaque",
                   "diabete", "epilepsie", "malaise"]
    urgences    = ["faible", "moyen", "eleve", "critique"]

    np.random.seed(42)

    for _ in range(500):
        age            = np.random.randint(1, 90)
        militaire      = np.random.choice([True, False], p=[0.1, 0.9])
        conjoint       = np.random.choice([True, False], p=[0.05, 0.95])
        ville          = np.random.choice(villes_zone + ["Khemisset", "Kenitra", "Casablanca"])
        type_cas       = np.random.choice(types_cas)
        niveau_urgence = np.random.choice(urgences)

        # Appliquer la logique métier pour déterminer l'hôpital
        if militaire or conjoint:
            hopital_id, hopital_nom = "h04", "Hopital Militaire Mohammed V"
        elif age < 18:
            hopital_id, hopital_nom = "h03", "Hopital d'Enfants"
        elif type_cas == "blessure_tete":
            hopital_id, hopital_nom = "h05", "Hopital des Specialites"
        elif type_cas == "accouchement":
            hopital_id, hopital_nom = "h06", "Maternite Souissi"
        elif type_cas in ["accident", "agression"]:
            if ville in villes_zone:
                hopital_id, hopital_nom = "h01", "Hopital Moulay Youssef"
            else:
                hopital_id, hopital_nom = "h02", "Hopital Avicenne"
        else:
            hopital_id, hopital_nom = "h07", "Hopital Mohammed VI"

        donnees.append({
            "age"            : age,
            "militaire"      : int(militaire),
            "conjoint"       : int(conjoint),
            "en_zone"        : int(ville in villes_zone),
            "type_cas"       : type_cas,
            "niveau_urgence" : niveau_urgence,
            "hopital_id"     : hopital_id,
            "hopital_nom"    : hopital_nom
        })

    df = pd.DataFrame(donnees)
    print(f"{len(df)} données synthétiques générées")
    return df


def entrainer_modele():
    """Entraîne le modèle Random Forest"""
    print("\nChargement des données...")
    df = charger_donnees()

    # DEBUG: afficher la structure des données reçues
    try:
        print("Colonnes trouvées dans df:", df.columns.tolist())
        print("Exemple d'enregistrements:", df.head(3).to_dict(orient='records'))
    except Exception:
        print("Impossible d'afficher les colonnes/échantillons (df peut ne pas être un DataFrame)")

    # Encoder les colonnes texte en nombres
    df["type_cas_enc"]       = enc_cas.fit_transform(df["type_cas"])
    df["urgence_enc"]        = enc_urgence.fit_transform(df["niveau_urgence"])
    df["hopital_enc"]        = enc_hopital.fit_transform(df["hopital_id"])

    # Variables d'entrée (X) et sortie (y)
    X = df[["age", "militaire", "conjoint", "en_zone",
            "type_cas_enc", "urgence_enc"]]
    y = df["hopital_enc"]

    # Diviser en données d'entraînement et de test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Entraîner le modèle Random Forest
    print("Entraînement du modèle Random Forest...")
    modele = RandomForestClassifier(n_estimators=100, random_state=42)
    modele.fit(X_train, y_train)

    # Évaluer la précision
    y_pred   = modele.predict(X_test)
    precision = accuracy_score(y_test, y_pred)
    print(f"Précision du modèle : {round(precision * 100, 2)}%")

    # Sauvegarder le modèle
    with open("modele_ml.pkl", "wb") as f:
        pickle.dump({
            "modele"     : modele,
            "enc_cas"    : enc_cas,
            "enc_urgence": enc_urgence,
            "enc_hopital": enc_hopital
        }, f)
    print("Modèle sauvegardé : modele_ml.pkl")

    return modele, precision


def predire_hopital(patient):
    """Prédit le meilleur hôpital pour un patient"""
    try:
        with open("modele_ml.pkl", "rb") as f:
            data = pickle.load(f)

        modele      = data["modele"]
        enc_cas     = data["enc_cas"]
        enc_urgence = data["enc_urgence"]
        enc_hopital = data["enc_hopital"]

        ville    = patient.get("adresse_patient", {}).get("ville", "").strip().capitalize()
        en_zone  = int(ville in ["Rabat", "Sale", "Temara"])
        militaire = int(patient.get("militaire", False))
        conjoint  = int(patient.get("conjoint_defense", False))
        age       = patient.get("age", 30)

        type_cas_enc  = enc_cas.transform([patient.get("type_cas", "malaise")])[0]
        urgence_enc   = enc_urgence.transform([patient.get("niveau_urgence", "moyen")])[0]

        X = [[age, militaire, conjoint, en_zone, type_cas_enc, urgence_enc]]

        hopital_enc  = modele.predict(X)[0]
        probabilites = modele.predict_proba(X)[0]
        score_ml     = round(max(probabilites) * 100, 1)

        hopital_id   = enc_hopital.inverse_transform([hopital_enc])[0]

        return hopital_id, score_ml

    except Exception as e:
        print(f"Erreur ML : {e}")
        return None, 0


# ── TEST DIRECT ────────────────────────────────────────────
if __name__ == "__main__":
    modele, precision = entrainer_modele()

    # Test avec quelques patients
    patients_test = [
        {"age": 35, "militaire": False, "conjoint_defense": False,
         "adresse_patient": {"ville": "Khemisset"},
         "type_cas": "accident", "niveau_urgence": "eleve"},
        {"age": 12, "militaire": False, "conjoint_defense": False,
         "adresse_patient": {"ville": "Rabat"},
         "type_cas": "accident", "niveau_urgence": "moyen"},
        {"age": 45, "militaire": False, "conjoint_defense": False,
         "adresse_patient": {"ville": "Rabat"},
         "type_cas": "crise_cardiaque", "niveau_urgence": "critique"},
    ]

    print("\n── Prédictions ML ──")
    for p in patients_test:
        hopital_id, score = predire_hopital(p)
        print(f"Age: {p['age']}, Cas: {p['type_cas']}, "
              f"Ville: {p['adresse_patient']['ville']} "
              f"→ Hôpital: {hopital_id} (score ML: {score}%)")