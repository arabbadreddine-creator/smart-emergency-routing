# ── Listes fermées — utilisées partout dans le projet ──────

TYPES_CAS = [
    "accident",
    "agression",
    "blessure_tete",
    "accouchement",
    "brulure",
    "crise_cardiaque",
    "diabete",
    "epilepsie",
    "malaise",
    "intoxication",
    "fracture",
    "detresse_respiratoire"
]

NIVEAUX_URGENCE = [
    "critique",
    "eleve",
    "moyen",
    "faible"
]

# ── Libellés affichés à l'écran (plus lisibles que les codes) ──
LIBELLES_CAS = {
    "accident"              : "Accident",
    "agression"              : "Agression",
    "blessure_tete"          : "Blessure à la tête",
    "accouchement"            : "Accouchement",
    "brulure"                : "Brûlure",
    "crise_cardiaque"        : "Crise cardiaque",
    "diabete"                : "Diabète (crise)",
    "epilepsie"               : "Épilepsie (crise)",
    "malaise"                 : "Malaise",
    "intoxication"            : "Intoxication",
    "fracture"                : "Fracture",
    "detresse_respiratoire"   : "Détresse respiratoire"
}

LIBELLES_URGENCE = {
    "critique" : "🔴 Critique — pronostic vital engagé",
    "eleve"    : "🟠 Élevé — prise en charge rapide",
    "moyen"    : "🟡 Moyen — stable, soins nécessaires",
    "faible"   : "🟢 Faible — État clinique stable"
}