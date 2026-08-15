from config import hopitaux, patients, recommandations
from datetime import datetime
from kafka_producer import publier_evenement


def calculer_score(hopital, type_cas):
    score = 0
    raisons = []

    # Facteur 1 : règle métier (50 pts)
    if type_cas in hopital.get("types_cas", []):
        score += 50
        raisons.append(f"hopital specialise pour cas '{type_cas}'")

    # Facteur 2 : capacité disponible (30 pts)
    capacite_totale     = hopital.get("capacite_totale", 1)
    capacite_disponible = hopital.get("capacite_disponible", 0)
    score_capacite      = (capacite_disponible / capacite_totale) * 30
    score              += score_capacite
    raisons.append(f"capacite disponible : {capacite_disponible}/{capacite_totale} lits")

    # Facteur 3 : urgence (20 pts)
    if hopital.get("niveau_urgence"):
        score += 20
        raisons.append("hopital equipe pour les urgences")

    return round(score, 1), raisons


def hopital_disponible(hopital):
    return bool(hopital) and hopital.get("capacite_disponible", 0) > 0


def est_specialise_pour_cas(hopital, type_cas):
    return bool(hopital) and type_cas in hopital.get("types_cas", [])


def score_repli(hopital, type_cas):
    score, raisons = calculer_score(hopital, type_cas)

    if est_specialise_pour_cas(hopital, type_cas):
        score += 100
        raisons = ["specialite correspondante"] + raisons
    elif hopital.get("_id") == "h07":
        score -= 15
        raisons.append("repli general")

    return round(score, 1), raisons


def est_hopital_general(hopital):
    return bool(hopital) and hopital.get("_id") == "h07"


def choisir_hopital(patient):
    age              = patient.get("age", 0)
    type_cas         = patient.get("type_cas", "")
    militaire        = patient.get("militaire", False)
    conjoint_defense = patient.get("conjoint_defense", False)
    ville            = patient.get("adresse_patient", {}).get("ville", "").strip().capitalize()

    # Priorité 1 : Militaire ou conjoint
    if militaire or conjoint_defense:
        hopital = hopitaux.find_one({"_id": "h04"})
        raisons = ["patient militaire ou conjoint — priorite hopital militaire"]

    # Priorité 2 : Mineur
    elif age < 18:
        hopital = hopitaux.find_one({"_id": "h03"})
        raisons = [f"patient mineur ({age} ans)", "specialite pediatrique requise"]

    # Priorité 3 : Blessure tête
    elif type_cas == "blessure_tete":
        hopital = hopitaux.find_one({"_id": "h05"})
        raisons = ["blessure a la tete", "neurochirurgie requise"]

    # Priorité 4 : Accouchement
    elif type_cas == "accouchement":
        hopital = hopitaux.find_one({"_id": "h06"})
        raisons = ["cas accouchement", "specialite obstetrique"]

    # Priorité 5 : Accident ou agression
    elif type_cas in ["accident", "agression"]:
        if ville in ["Rabat", "Sale", "Temara"]:
            hopital = hopitaux.find_one({"_id": "h01"})
            raisons = [f"accident/agression a {ville}", "zone couverte par Moulay Youssef"]
        else:
            hopital = hopitaux.find_one({"_id": "h02"})
            raisons = [f"accident/agression hors zone ({ville})", "orientation vers Avicenne"]

    # Priorité 6 : Autres cas
    else:
        hopital = hopitaux.find_one({"_id": "h07"})
        raisons = [f"cas '{type_cas}'", "prise en charge Mohammed VI"]

    return hopital, raisons


def trouver_hopital_de_repli(patient, type_cas, hopital_exclu_id=None):
    specialises = []
    generalistes = []

    for hopital in hopitaux.find():
        if hopital.get("capacite_disponible", 0) <= 0:
            continue
        if hopital_exclu_id and hopital.get("_id") == hopital_exclu_id:
            continue

        score, raisons_score = score_repli(hopital, type_cas)
        candidat = (score, hopital, raisons_score)

        if est_specialise_pour_cas(hopital, type_cas):
            specialises.append(candidat)
        elif est_hopital_general(hopital):
            generalistes.append(candidat)

    if specialises:
        score, hopital, raisons_score = max(specialises, key=lambda item: item[0])
        return hopital, raisons_score

    if generalistes:
        score, hopital, raisons_score = max(generalistes, key=lambda item: item[0])
        return hopital, raisons_score

    return None, []


def recommander(patient, type_cas, niveau_urgence, texte_intervention="", nlp_suggestion=None):
    """
    patient        : document MongoDB du patient (identité + profil sanitaire)
    type_cas       : saisi par l'ambulancier au moment de l'intervention
    niveau_urgence : saisi par l'ambulancier au moment de l'intervention
    texte_intervention : description libre de l'intervention, si disponible
    nlp_suggestion     : résultat brut de l'analyse NLP, si disponible
    """
    # On injecte les infos du jour dans une copie du patient
    # pour que choisir_hopital() fonctionne sans rien changer
    patient_du_jour = dict(patient)
    patient_du_jour["type_cas"]       = type_cas
    patient_du_jour["niveau_urgence"] = niveau_urgence

    suggestion_nlp = dict(nlp_suggestion or {})

    hopital, raisons_metier = choisir_hopital(patient_du_jour)

    if not hopital_disponible(hopital):
        hopital_repli, raisons_repli = trouver_hopital_de_repli(
            patient_du_jour,
            type_cas,
            hopital_exclu_id=hopital.get("_id") if hopital else None,
        )

        if hopital_repli:
            nom_prioritaire = hopital.get("nom", "hopital prioritaire") if hopital else "hopital prioritaire"
            raisons_metier.append(
                f"capacite indisponible pour {nom_prioritaire} - repli vers {hopital_repli['nom']}"
            )
            hopital = hopital_repli
            raisons_metier.extend(raisons_repli)
        else:
            recommandation = {
                "patient_id"            : patient["_id"],
                "hopital_id"            : "",
                "hopital_nom"           : "Aucun lit disponible",
                "type_cas"              : type_cas,
                "niveau_urgence"        : niveau_urgence,
                "raison_recommandation" : raisons_metier + ["aucun hopital disponible avec lit libre"],
                "score"                 : 0,
                "statut"                : "aucun_lit",
                "date_recommandation"   : datetime.now().isoformat(),
                "patient_nom"           : f"{patient.get('nom', '')} {patient.get('prenom', '')}",
                "patient_age"           : patient.get("age", ""),
                "texte_intervention"     : texte_intervention,
                "nlp_suggestion"        : suggestion_nlp
            }

            recommandations.insert_one(recommandation)
            return recommandation

    score, raisons_score    = calculer_score(hopital, type_cas)
    toutes_raisons          = raisons_metier + [r for r in raisons_score if r not in raisons_metier]

    # ── Alerte profil sanitaire (si pertinent) ─────────────
    profil = patient.get("profil_sanitaire", {})
    if profil.get("allergies"):
        toutes_raisons.append(f"⚠️ Allergies connues : {', '.join(profil['allergies'])}")
    if profil.get("maladies_chroniques"):
        toutes_raisons.append(f"⚠️ Antécédents : {', '.join(profil['maladies_chroniques'])}")

    recommandation = {
        "patient_id"            : patient["_id"],
        "hopital_id"            : hopital["_id"],
        "hopital_nom"           : hopital["nom"],
        "type_cas"              : type_cas,
        "niveau_urgence"        : niveau_urgence,
        "raison_recommandation" : toutes_raisons,
        "score"                 : score,
        "statut"                : "en_route",
        "date_recommandation"   : datetime.now().isoformat(),
        "patient_nom"           : f"{patient.get('nom', '')} {patient.get('prenom', '')}",
        "patient_age"           : patient.get("age", ""),
        "texte_intervention"     : texte_intervention,
        "nlp_suggestion"        : suggestion_nlp
    }

    recommandations.insert_one(recommandation)

    # ── Mise à jour synchrone de la capacité (fiable, immédiate) ──
    hopitaux.update_one(
        {"_id": hopital["_id"], "capacite_disponible": {"$gt": 0}},
        {"$inc": {"capacite_disponible": -1}},
    )
    try:
        publier_evenement(recommandation, patient_du_jour)
    except Exception as e:
        print(f"Kafka non disponible : {e}")

    return recommandation