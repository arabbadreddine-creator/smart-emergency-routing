from nlp_interpreter import classer_texte

tests = [
    "patient kayssoufri men kechkousha w 3indo wje3",
    "patient a un thorax avec mal respire",
    "drba f ras w mghyeb",
    "katwled w 3indha wje3 dial lawlada"
]

for t in tests:
    r = classer_texte(t)
    print(f">>> {t}")
    print(f"    Type: {r['type_cas']} ({r['confiance_type']}%) | Urgence: {r['niveau_urgence']} ({r['confiance_urgence']}%)")
    print()