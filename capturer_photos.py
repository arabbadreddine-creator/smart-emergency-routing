import cv2
import os

def capturer_photos(patient_id, nombre_photos=40):
    dossier = "photos_patients"
    os.makedirs(dossier, exist_ok=True)

    detecteur = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    camera = cv2.VideoCapture(0)
    compteur = 0

    print(f"Capture de {nombre_photos} photos pour {patient_id}")
    print("Regarde la caméra — les photos se prennent automatiquement")
    print("Appuie sur Q pour arrêter")

    while compteur < nombre_photos:
        ret, frame = camera.read()
        if not ret:
            break

        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        visages = detecteur.detectMultiScale(gris, 1.3, 5)

        for (x, y, w, h) in visages:
            # Sauvegarder la photo
            if compteur == 0:
                # La première photo remplace l'originale
                nom_fichier = f"{dossier}/{patient_id}.jpg"
            else:
                # Les autres photos sont numérotées
                nom_fichier = f"{dossier}/{patient_id}_{compteur}.jpg"

            visage = gris[y:y+h, x:x+w]
            visage = cv2.resize(visage, (200, 200))
            cv2.imwrite(nom_fichier, visage)
            compteur += 1

            # Dessiner rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Photo {compteur}/{nombre_photos}",
                       (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow(f"Capture photos {patient_id} — Q pour quitter", frame)

        if cv2.waitKey(100) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()
    print(f"\n{compteur} photos capturées avec succès !")


# Lance la capture pour p006
capturer_photos("p006", 40)