import cv2
import os
import numpy as np
from config import patients

DOSSIER_PHOTOS = "photos_patients"
reconnaisseur  = cv2.face.LBPHFaceRecognizer_create()
detecteur      = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


def preparer_donnees():
    visages      = []
    etiquettes   = []
    ids_patients = []

    liste_patients = list(patients.find())

    for i, patient in enumerate(liste_patients):
        patient_id = patient["_id"]

        # Charger toutes les photos du patient (p001.jpg, p001_1.jpg ...)
        toutes_photos = [
            f for f in os.listdir(DOSSIER_PHOTOS)
            if f.startswith(patient_id) and f.endswith(".jpg")
        ]

        if not toutes_photos:
            print(f"Aucune photo pour : {patient_id}")
            continue

        for nom_photo in toutes_photos:
            chemin = os.path.join(DOSSIER_PHOTOS, nom_photo)
            image  = cv2.imread(chemin)

            if image is None:
                continue

            gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            # Si c'est une photo capturée (déjà recadrée 200x200)
            if "_" in nom_photo:
                visage = cv2.resize(gris, (200, 200))
                visages.append(visage)
                etiquettes.append(i)
                ids_patients.append(patient_id)
            else:
                # Photo originale — détecter le visage
                visages_detectes = detecteur.detectMultiScale(gris, 1.3, 5)
                for (x, y, w, h) in visages_detectes:
                    visage = gris[y:y+h, x:x+w]
                    visage = cv2.resize(visage, (200, 200))
                    visages.append(visage)
                    etiquettes.append(i)
                    ids_patients.append(patient_id)

        print(f"{patient['nom']} : {len(toutes_photos)} photo(s) chargée(s)")

    return visages, etiquettes, ids_patients, liste_patients


def entrainer_modele():
    print("\nChargement des photos...")
    visages, etiquettes, ids_patients, liste_patients = preparer_donnees()

    if len(visages) == 0:
        print("Aucun visage detecte !")
        return None, None

    print(f"\nEntrainement sur {len(visages)} visages...")
    reconnaisseur.train(visages, np.array(etiquettes))
    reconnaisseur.save("modele_visages.yml")
    print("Modele sauvegarde !")

    return liste_patients, ids_patients


def identifier_par_camera(liste_patients, ids_patients):
    from moteur_decision import recommander

    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Erreur camera !")
        return

    print("\nCamera lancee — appuie sur Q pour quitter")
    derniere_identification = None

    while True:
        ret, frame = camera.read()
        if not ret:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        visages_detectes = detecteur.detectMultiScale(gris, 1.3, 5)

        for (x, y, w, h) in visages_detectes:
            visage        = gris[y:y+h, x:x+w]
            visage        = cv2.resize(visage, (200, 200))
            etiquette, confiance = reconnaisseur.predict(visage)
            confiance_pct = round(100 - confiance, 1)

            if confiance_pct > 50:
                patient     = liste_patients[etiquette]
                nom_complet = f"{patient['nom']} {patient.get('prenom', '')}"
                texte       = f"{nom_complet} ({confiance_pct}%)"
                couleur     = (0, 255, 0)

                # Afficher recommandation une seule fois
                if derniere_identification != patient["_id"]:
                    derniere_identification = patient["_id"]
                    resultat = recommander(patient)

                    print("\n" + "="*50)
                    print(f"PATIENT IDENTIFIE !")
                    print(f"Nom      : {nom_complet}")
                    print(f"Age      : {patient['age']} ans")
                    print(f"Cas      : {patient['type_cas']}")
                    print(f"Militaire: {'Oui' if patient.get('militaire') else 'Non'}")
                    print(f"Hopital  : {resultat['hopital_nom']}")
                    print(f"Score    : {resultat['score']}/100")
                    print(f"Raisons  :")
                    for r in resultat["raison_recommandation"]:
                        print(f"  OK {r}")
                    print("="*50)

            else:
                texte   = "Inconnu"
                couleur = (0, 0, 255)
                derniere_identification = None

            cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)
            cv2.putText(frame, texte, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)

        cv2.imshow("Identification Patient — Q pour quitter", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


# ── LANCEMENT ─────────────────────────────────────────────
if __name__ == "__main__":
    liste_patients, ids_patients = entrainer_modele()
    if liste_patients:
        identifier_par_camera(liste_patients, ids_patients)
        