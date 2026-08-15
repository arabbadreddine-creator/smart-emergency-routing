from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from moteur_decision import recommander
from config import hopitaux, patients, recommandations
import shutil
import os

app = FastAPI(title="Système Orientation Patients", version="1.0")


# ── Modèle patient envoyé manuellement ────────────────────
class PatientInput(BaseModel):
    id: str
    nom: str
    prenom: str
    age: int
    ville: str
    type_cas: str
    niveau_urgence: str
    militaire: bool
    conjoint_defense: bool


# ══════════════════════════════════════════════════════════
# ROUTE 1 — Accueil
# ══════════════════════════════════════════════════════════
@app.get("/")
def accueil():
    return {
        "message": "Système intelligent d'orientation des patients",
        "region" : "Rabat-Salé-Témara",
        "version": "1.0"
    }


# ══════════════════════════════════════════════════════════
# ROUTE 2 — Liste des hôpitaux
# ══════════════════════════════════════════════════════════
@app.get("/hopitaux")
def get_hopitaux():
    liste = list(hopitaux.find(
        {},
        {"_id": 1, "nom": 1, "ville": 1,
         "telephone": 1, "capacite_disponible": 1,
         "capacite_totale": 1, "specialites": 1}
    ))
    return {"total": len(liste), "hopitaux": liste}


# ══════════════════════════════════════════════════════════
# ROUTE 3 — Liste des patients
# ══════════════════════════════════════════════════════════
@app.get("/patients")
def get_patients():
    liste = list(patients.find())
    return {"total": len(liste), "patients": liste}


# ══════════════════════════════════════════════════════════
# ROUTE 4 — Recommandation manuelle
# ══════════════════════════════════════════════════════════
@app.post("/recommander")
def recommander_hopital(patient_input: PatientInput):
    patient = {
        "_id"             : patient_input.id,
        "nom"             : patient_input.nom,
        "prenom"          : patient_input.prenom,
        "age"             : patient_input.age,
        "adresse_patient" : {"ville": patient_input.ville},
        "type_cas"        : patient_input.type_cas,
        "niveau_urgence"  : patient_input.niveau_urgence,
        "militaire"       : patient_input.militaire,
        "conjoint_defense": patient_input.conjoint_defense
    }

    resultat = recommander(patient)

    return {
        "patient"  : f"{patient_input.nom} {patient_input.prenom}",
        "age"      : patient_input.age,
        "ville"    : patient_input.ville,
        "cas"      : patient_input.type_cas,
        "hopital"  : resultat["hopital_nom"],
        "score"    : resultat["score"],
        "raisons"  : resultat["raison_recommandation"],
        "statut"   : resultat["statut"]
    }


# ══════════════════════════════════════════════════════════
# ROUTE 5 — Identification par photo (caméra ambulance)
# ══════════════════════════════════════════════════════════
@app.post("/identifier")
def identifier_patient(file: UploadFile = File(...)):
    # Étape 1 — Sauvegarder la photo reçue
    dossier_temp = "photos_temp"
    os.makedirs(dossier_temp, exist_ok=True)
    chemin_photo = f"{dossier_temp}/{file.filename}"

    with open(chemin_photo, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Étape 2 — Reconnaissance faciale (sera ajoutée à l'étape 4)
    # Pour l'instant on retourne un message de confirmation
    return {
        "message"       : "Photo reçue avec succès",
        "fichier"       : file.filename,
        "statut"        : "en attente reconnaissance faciale",
        "prochaine_etape": "Module reconnaissance faciale — étape 4"
    }


# ══════════════════════════════════════════════════════════
# ROUTE 6 — Historique des recommandations
# ══════════════════════════════════════════════════════════
@app.get("/recommandations")
def get_recommandations():
    liste = list(
        recommandations.find(
            {},
            {"_id": 0}
        )
        .sort("date_recommandation", -1)
        .limit(20)
    )
    return {"total": len(liste), "recommandations": liste}


# ══════════════════════════════════════════════════════════
# LANCEMENT
# ══════════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)