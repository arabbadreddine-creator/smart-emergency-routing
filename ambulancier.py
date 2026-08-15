import streamlit as st
import cv2
import numpy as np
import folium
from datetime import datetime, timedelta
from config import hopitaux, patients, recommandations
from moteur_decision import recommander
from constantes import TYPES_CAS, NIVEAUX_URGENCE, LIBELLES_CAS, LIBELLES_URGENCE
from nlp_interpreter import classer_texte
from utils import generer_id_patient
from streamlit_folium import st_folium

# ── Configuration page ─────────────────────────────────────
st.set_page_config(
    page_title="Interface Ambulancier",
    layout="wide",
    initial_sidebar_state="expanded"
)

NAVY    = "#1A477E"
BLUE    = "#2C6D9B"
RED     = "#C8102E"
GREEN   = "#1B8A5A"
AMBER   = "#D98E04"
GREY    = "#8B95A1"
BG      = "#8593A1"
CARD_BG = "#E9ECDE"

st.markdown(f"""
<style>
    .stApp {{
        background: linear-gradient(180deg, #F3F7FB 0%, #F8FAFC 40%, #FCFDFE 100%);
    }}
    [data-testid="stHeader"] {{ background-color: {BG}; }}
    .block-container {{
        max-width: 1500px;
        padding-top: 1rem;
        padding-bottom: 2rem;
    }}
    h1, h2, h3, h4 {{ color: {NAVY} !important; font-family: 'Helvetica Neue', Arial, sans-serif; }}
    p, span, label, .stMarkdown, .stCaption {{ color: {NAVY}; }}

    .eyebrow {{
        color: {GREY}; font-size: 12px; letter-spacing: 1.5px;
        text-transform: uppercase; font-weight: 700; margin-bottom: 0;
    }}

    .patient-info {{
        background: {CARD_BG}; border-radius: 12px; padding: 18px 22px;
        margin: 12px 0; border-left: 6px solid {BLUE};
        box-shadow: 0 1px 4px rgba(11,37,69,0.08); color: {NAVY};
        font-size: 15px; line-height: 1.8;
    }}

    .alerte-sanitaire {{
        background: #FCEFEF; border-left: 6px solid {RED};
        border-radius: 12px; padding: 14px 20px; margin: 12px 0;
        color: #7A1020; font-size: 14px; line-height: 1.9; font-weight: 500;
    }}

    .urgence-banner {{
        border-radius: 12px; padding: 16px 22px; margin: 14px 0;
        font-size: 18px; font-weight: 800; color: white;
        display: flex; align-items: center; gap: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.12);
    }}
    .urgence-critique {{ background: {RED}; }}
    .urgence-eleve    {{ background: {AMBER}; }}
    .urgence-moyen    {{ background: {BLUE}; }}
    .urgence-faible   {{ background: {GREEN}; }}

    .hopital-card {{
        background: linear-gradient(135deg, {NAVY}, {BLUE});
        border-radius: 16px; padding: 28px; text-align: center;
        color: white; margin: 14px 0;
        box-shadow: 0 4px 14px rgba(11,37,69,0.25);
    }}
    .hopital-nom {{ font-size: 26px; font-weight: 800; margin-bottom: 12px; }}
    .score-badge {{
        background: {GREEN}; border-radius: 20px; padding: 6px 18px;
        font-size: 18px; font-weight: 700; display: inline-block; margin: 6px 0;
    }}
    .score-badge-lg {{
        background: {GREEN}; border-radius: 18px; padding: 10px 18px;
        font-size: 20px; font-weight: 800; display: inline-block; margin: 6px 0;
        color: white;
    }}
    .summary-card {{
        background: {CARD_BG}; border-radius: 18px; padding: 16px 18px;
        box-shadow: 0 2px 10px rgba(11,37,69,0.06); border: 1px solid #E6ECF2;
        margin-bottom: 12px;
    }}
    .summary-kpi {{ font-size: 28px; font-weight: 800; color: {NAVY}; line-height: 1.1; }}
    .summary-label {{ color: {GREY}; font-size: 13px; font-weight: 700; margin-top: 2px; }}
    .badge {{
        display: inline-block; padding: 7px 12px; border-radius: 999px; color: white;
        font-weight: 800; font-size: 12px; letter-spacing: .2px;
    }}
    .badge-critique {{ background: {RED}; }}
    .badge-eleve {{ background: {AMBER}; }}
    .badge-moyen {{ background: {BLUE}; }}
    .badge-faible {{ background: {GREEN}; }}
    .nav-button button {{
        background: {GREEN} !important; color: white !important; border: none !important;
        border-radius: 14px !important; font-weight: 800 !important; padding: 0.9rem 1.2rem !important;
    }}
    .nav-button button:hover {{ filter: brightness(0.95); }}
    .hopital-meta {{ font-size: 14px; opacity: 0.95; margin-top: 10px; line-height: 1.8; }}

    .section-title {{ color: {NAVY}; font-size: 18px; font-weight: 700; margin: 4px 0 2px 0; }}
    .section-sub   {{ color: {GREY}; font-size: 13px; margin-bottom: 10px; }}

    .stButton button {{
        border-radius: 10px; font-weight: 600; padding: 10px 0;
    }}

    .stTabs [data-baseweb="tab-list"] {{ gap: .55rem; flex-wrap: wrap; }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 999px; padding: 0.55rem 1rem; font-weight: 700; }}
    .stTabs [aria-selected="true"] {{ background: #0671B2; color: white; font-weight: 800; }}

    @media (max-width: 900px) {{
        h1 {{ font-size: 24px !important; }}
        .hopital-nom {{ font-size: 22px; }}
        .summary-kpi {{ font-size: 24px; }}
    }}

    div[data-testid="stMetricValue"] {{ color: {NAVY}; font-weight: 800; }}
    hr {{ border-color: #E3E8EE; }}
</style>
""", unsafe_allow_html=True)

st.markdown("<div class='eyebrow'>Rabat · Salé · Témara — Service mobile d'urgence</div>", unsafe_allow_html=True)
st.markdown("# 🚑 Interface Ambulancier")
st.markdown("<p style='color:#8B95A1;margin-top:-8px'>Identification patient et orientation automatique</p>", unsafe_allow_html=True)
st.divider()

# ── Session state ───────────────────────────────────────────
for key, default in [
    ("mode", "accueil"),
    ("patient_identifie", None),
    ("recommandation", None),
    ("texte_intervention", ""),
    ("nlp_suggestion", None),
    ("type_cas_select", TYPES_CAS[0]),
    ("urgence_select", NIVEAUX_URGENCE[-1]),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def retour_accueil():
    st.session_state.mode = "accueil"
    st.session_state.patient_identifie = None
    st.session_state.recommandation = None
    st.session_state.texte_intervention = ""
    st.session_state.nlp_suggestion = None
    st.session_state.type_cas_select = TYPES_CAS[0]
    st.session_state.urgence_select = NIVEAUX_URGENCE[-1]


def bouton_retour(vers="accueil"):
    if st.button("← Retour", key=f"retour_{st.session_state.mode}"):
        st.session_state.mode = vers
        st.rerun()


def enregistrer_eta_recommandation(recommandation, route):
    duree_min = route.get("duree_min")
    if recommandation is None or duree_min is None:
        return None

    duree_arrondie = max(1, int(round(float(duree_min))))
    heure_arrivee = datetime.now() + timedelta(minutes=duree_arrondie)

    champs_eta = {
        "eta_min"           : duree_arrondie,
        "eta_arrivee"       : heure_arrivee.strftime("%H:%M"),
        "distance_km"       : route.get("distance_km"),
        "trajet_calcule"    : True,
        "notification_eta"  : f"Le patient arrivera dans {duree_arrondie} min vers {heure_arrivee.strftime('%H:%M')}",
    }

    recommandations.update_one(
        {
            "patient_id": recommandation.get("patient_id"),
            "date_recommandation": recommandation.get("date_recommandation"),
        },
        {"$set": champs_eta}
    )

    recommandation.update(champs_eta)
    return champs_eta


def badge_urgence(urgence):
    urgence_norm = str(urgence or "").strip().lower()
    labels = {
        "critique": ("🔴 Critique", "badge-critique"),
        "eleve": ("🟠 Élevé", "badge-eleve"),
        "moyen": ("🔵 Moyen", "badge-moyen"),
        "faible": ("🟢 Faible", "badge-faible"),
    }
    texte, classe = labels.get(urgence_norm, (urgence_norm.title() or "N/A", "badge-moyen"))
    return f"<span class='badge {classe}'>{texte}</span>"


# ══════════════════════════════════════════════════════════
# MODE ACCUEIL
# ══════════════════════════════════════════════════════════
if st.session_state.mode == "accueil":
    st.markdown("### Comment identifier le patient ?")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("📸 Reconnaissance\nFaciale", use_container_width=True, type="primary"):
            st.session_state.mode = "camera"
            st.rerun()
    with col2:
        if st.button("🖼️ Photo\nPatient", use_container_width=True):
            st.session_state.mode = "photo"
            st.rerun()
    with col3:
        if st.button("✏️ Saisie\nManuelle", use_container_width=True):
            st.session_state.mode = "manuel"
            st.rerun()

# ══════════════════════════════════════════════════════════
# MODE CAMERA
# ══════════════════════════════════════════════════════════
elif st.session_state.mode == "camera":
    st.markdown("### 📸 Reconnaissance faciale")
    bouton_retour()

    st.info("La caméra identifie automatiquement le patient dès qu'un visage connu est détecté. Appuyez sur **Q** uniquement pour annuler et fermer la caméra.")

    if st.button("🎥 Lancer la caméra", type="primary", use_container_width=True):
        try:
            reconnaisseur = cv2.face.LBPHFaceRecognizer_create()
            reconnaisseur.read("modele_visages.yml")
            detecteur = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )

            liste_patients = list(patients.find())
            camera = cv2.VideoCapture(0)
            patient_trouve = None

            SEUIL_CONFIANCE = 50
            FRAMES_CONFIRMATION = 30
            compteur_confirmation = 0
            derniere_etiquette = None

            nom_fenetre = "Identification Patient — Q pour annuler"

            while True:
                ret, frame = camera.read()
                if not ret:
                    break

                gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                visages = detecteur.detectMultiScale(gris, 1.3, 5)

                for (x, y, w, h) in visages:
                    visage = gris[y:y+h, x:x+w]
                    visage = cv2.resize(visage, (200, 200))
                    etiquette, confiance = reconnaisseur.predict(visage)
                    confiance_pct = round(100 - confiance, 1)

                    if confiance_pct > SEUIL_CONFIANCE:
                        couleur = (0, 255, 0)
                        texte   = f"{liste_patients[etiquette]['nom']} ({confiance_pct}%)"

                        if etiquette == derniere_etiquette:
                            compteur_confirmation += 1
                        else:
                            compteur_confirmation = 1
                            derniere_etiquette = etiquette

                        if compteur_confirmation >= FRAMES_CONFIRMATION:
                            patient_trouve = liste_patients[etiquette]
                    else:
                        couleur = (0, 0, 255)
                        texte   = "Inconnu"
                        compteur_confirmation = 0
                        derniere_etiquette = None

                    cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)
                    cv2.putText(frame, texte, (x, y-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, couleur, 2)

                cv2.imshow(nom_fenetre, frame)

                if patient_trouve:
                    break

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                try:
                    if cv2.getWindowProperty(nom_fenetre, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break

            camera.release()
            cv2.destroyAllWindows()

            if patient_trouve:
                st.session_state.patient_identifie = patient_trouve
                st.session_state.mode = "saisie_cas"
                st.rerun()
            else:
                st.warning("Identification annulée ou patient non reconnu — essayez la saisie manuelle")

        except Exception as e:
            st.error(f"Erreur : {e}")

# ══════════════════════════════════════════════════════════
# MODE PHOTO
# ══════════════════════════════════════════════════════════
elif st.session_state.mode == "photo":
    st.markdown("### 🖼️ Identification par photo")
    bouton_retour()

    st.info("Prenez une photo du patient ou uploadez une photo existante")

    photo = st.camera_input("📷 Prendre une photo du patient")
    if not photo:
        photo = st.file_uploader("Ou uploadez une photo", type=["jpg", "jpeg", "png"])

    if photo:
        st.image(photo, caption="Photo du patient", width=300)

        from PIL import Image
        image_pil = Image.open(photo).convert("RGB")
        image_np  = np.array(image_pil)
        image_cv  = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
        gris      = cv2.cvtColor(image_cv, cv2.COLOR_BGR2GRAY)

        detecteur = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        visages = detecteur.detectMultiScale(gris, 1.3, 5)

        if len(visages) == 0:
            st.warning("Aucun visage détecté dans la photo — essayez une autre photo")
        else:
            st.success(f"{len(visages)} visage(s) détecté(s)")
            try:
                reconnaisseur = cv2.face.LBPHFaceRecognizer_create()
                reconnaisseur.read("modele_visages.yml")
                liste_patients = list(patients.find())

                patient_trouve, meilleur_score = None, 0
                for (x, y, w, h) in visages:
                    visage = gris[y:y+h, x:x+w]
                    visage = cv2.resize(visage, (200, 200))
                    etiquette, confiance = reconnaisseur.predict(visage)
                    confiance_pct = round(100 - confiance, 1)

                    if confiance_pct > 30 and confiance_pct > meilleur_score:
                        meilleur_score = confiance_pct
                        patient_trouve = liste_patients[etiquette]

                if patient_trouve:
                    st.success(f"Patient identifié : {patient_trouve['nom']} {patient_trouve.get('prenom', '')} — Score : {meilleur_score}%")
                    if st.button("Continuer →", type="primary", use_container_width=True):
                        st.session_state.patient_identifie = patient_trouve
                        st.session_state.mode = "saisie_cas"
                        st.rerun()
                else:
                    st.error("Patient non reconnu (score trop faible)")
                    if st.button("✏️ Passer à la saisie manuelle", use_container_width=True):
                        st.session_state.mode = "manuel"
                        st.rerun()
            except Exception as e:
                st.error(f"Erreur reconnaissance : {e}")

# ══════════════════════════════════════════════════════════
# MODE SAISIE MANUELLE
# ══════════════════════════════════════════════════════════
elif st.session_state.mode == "manuel":
    st.markdown("### ✏️ Saisie manuelle du patient")
    bouton_retour()

    st.markdown("#### Rechercher un patient existant")
    liste_patients = list(patients.find())
    noms_patients  = [f"{p['nom']} {p.get('prenom', '')} ({p['_id']})" for p in liste_patients]
    noms_patients.insert(0, "-- Nouveau patient --")

    choix = st.selectbox("Sélectionner un patient", noms_patients)

    if choix != "-- Nouveau patient --":
        idx = noms_patients.index(choix) - 1
        patient_selectionne = liste_patients[idx]

        st.markdown("#### Identité du patient")
        col1, col2 = st.columns(2)
        with col1:
            st.text_input("Nom", value=patient_selectionne["nom"], disabled=True)
            st.text_input("Age", value=str(patient_selectionne["age"]), disabled=True)
        with col2:
            st.text_input("Ville", value=patient_selectionne.get("adresse_patient", {}).get("ville", ""), disabled=True)
            st.text_input("Militaire", value="Oui" if patient_selectionne.get("militaire") else "Non", disabled=True)

        if st.button("Continuer →", type="primary", use_container_width=True):
            st.session_state.patient_identifie = patient_selectionne
            st.session_state.mode = "saisie_cas"
            st.rerun()

    else:
        st.markdown("#### Nouveau patient")
        col1, col2 = st.columns(2)
        with col1:
            nom    = st.text_input("Nom")
            prenom = st.text_input("Prénom")
            age    = st.number_input("Age", min_value=0, max_value=120, value=30)
        with col2:
            ville             = st.text_input("Ville")
            militaire         = st.checkbox("Patient militaire")
            conjoint_defense  = st.checkbox("Conjoint de militaire")

        st.markdown("##### Profil sanitaire (optionnel)")
        col3, col4 = st.columns(2)
        with col3:
            groupe_sanguin = st.selectbox("Groupe sanguin", ["Inconnu", "O+", "O-", "A+", "A-", "B+", "B-", "AB+", "AB-"])
            allergies_txt  = st.text_input("Allergies (séparées par virgule)")
        with col4:
            maladies_txt   = st.text_input("Maladies chroniques (séparées par virgule)")

        if st.button("Continuer →", type="primary", use_container_width=True):
            if nom and ville:
                nouvel_id = generer_id_patient()
                nouveau_patient = {
                    "_id"             : nouvel_id,
                    "nom"             : nom,
                    "prenom"          : prenom,
                    "age"             : age,
                    "adresse_patient" : {"ville": ville},
                    "militaire"       : militaire,
                    "conjoint_defense": conjoint_defense,
                    "profil_sanitaire": {
                        "groupe_sanguin"      : groupe_sanguin if groupe_sanguin != "Inconnu" else "",
                        "allergies"            : [a.strip() for a in allergies_txt.split(",") if a.strip()],
                        "maladies_chroniques"  : [m.strip() for m in maladies_txt.split(",") if m.strip()],
                        "traitements_en_cours" : [],
                        "antecedents_chirurgicaux": [],
                        "handicap"             : "",
                        "grossesse"            : False
                    }
                }

                # ── C'EST ICI QUE ÇA MANQUAIT : insertion réelle dans MongoDB ──
                try:
                    patients.insert_one(nouveau_patient)
                    st.success(f"Nouveau patient enregistré sous l'identifiant {nouvel_id}")
                except Exception as e:
                    st.error(f"Erreur lors de l'enregistrement du patient : {e}")
                    st.stop()

                st.session_state.patient_identifie = nouveau_patient
                st.session_state.mode = "saisie_cas"
                st.rerun()
            else:
                st.warning("Veuillez remplir le nom et la ville")

# ══════════════════════════════════════════════════════════
# MODE SAISIE_CAS
# ══════════════════════════════════════════════════════════
elif st.session_state.mode == "saisie_cas":
    patient = st.session_state.patient_identifie

    st.markdown("### 👤 Patient identifié")
    bouton_retour()

    st.markdown(f"""
    <div class='patient-info'>
        <b>Nom :</b> {patient.get('nom', '')} {patient.get('prenom', '')}<br>
        <b>Age :</b> {patient.get('age', '')} ans<br>
        <b>Ville :</b> {patient.get('adresse_patient', {}).get('ville', '')}<br>
        <b>Militaire :</b> {'✅ Oui' if patient.get('militaire') else '❌ Non'}
    </div>
    """, unsafe_allow_html=True)

    profil = patient.get("profil_sanitaire", {})
    if profil:
        alertes = []
        if profil.get("allergies"):
            alertes.append(f"⚠️ Allergies : {', '.join(profil['allergies'])}")
        if profil.get("maladies_chroniques"):
            alertes.append(f"⚠️ Maladies chroniques : {', '.join(profil['maladies_chroniques'])}")
        if profil.get("traitements_en_cours"):
            alertes.append(f"💊 Traitements en cours : {', '.join(profil['traitements_en_cours'])}")
        if profil.get("grossesse"):
            alertes.append("🤰 Patiente enceinte")
        if profil.get("groupe_sanguin"):
            alertes.append(f"🩸 Groupe sanguin : {profil['groupe_sanguin']}")

        if alertes:
            st.markdown(f"""
            <div class='alerte-sanitaire'>
                {"<br>".join(alertes)}
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### 🚨 Détails de l'intervention — à saisir maintenant")
    st.caption("Ces informations décrivent ce qui arrive au patient aujourd'hui, pas son dossier médical permanent.")

    st.text_area(
        "Description libre de l'intervention",
        key="texte_intervention",
        placeholder="Exemple : accident de voiture avec douleur forte à la tête, patient inconscient et saignement important.",
        height=120,
    )

    if st.button("🔎 Analyser le texte", use_container_width=True):
        texte = st.session_state.get("texte_intervention", "")
        if texte.strip():
            st.session_state.nlp_suggestion = classer_texte(texte)
            suggestion = st.session_state.nlp_suggestion

            if suggestion.get("type_cas") in TYPES_CAS:
                st.session_state.type_cas_select = suggestion["type_cas"]
            if suggestion.get("niveau_urgence") in NIVEAUX_URGENCE:
                st.session_state.urgence_select = suggestion["niveau_urgence"]

        else:
            st.warning("Veuillez saisir une description avant l'analyse")

    suggestion = st.session_state.get("nlp_suggestion")
    if suggestion:
        st.info(
            f"Suggestion NLP: {LIBELLES_CAS.get(suggestion['type_cas'], suggestion['type_cas'])} | "
            f"{LIBELLES_URGENCE.get(suggestion['niveau_urgence'], suggestion['niveau_urgence'])} | "
            f"Confiance cas {suggestion['confiance_type']}% / urgence {suggestion['confiance_urgence']}%"
        )
        if suggestion.get("mots_detectes"):
            st.caption("Mots detectes: " + ", ".join(suggestion["mots_detectes"]))

    col1, col2 = st.columns(2)
    with col1:
        type_cas_choisi = st.selectbox(
            "Type de cas",
            TYPES_CAS,
            format_func=lambda x: LIBELLES_CAS.get(x, x)
            , key="type_cas_select"
        )
    with col2:
        urgence_choisie = st.selectbox(
            "Niveau d'urgence",
            NIVEAUX_URGENCE,
            format_func=lambda x: LIBELLES_URGENCE.get(x, x)
            , key="urgence_select"
        )

    if st.button("🏥 Calculer la recommandation", type="primary", use_container_width=True):
        st.session_state.recommandation = recommander(
            patient,
            type_cas_choisi,
            urgence_choisie,
            texte_intervention=st.session_state.get("texte_intervention", ""),
            nlp_suggestion=st.session_state.get("nlp_suggestion")
        )
        st.session_state.mode = "resultat"
        st.rerun()

# ══════════════════════════════════════════════════════════
# MODE RÉSULTAT
# ══════════════════════════════════════════════════════════
elif st.session_state.mode == "resultat":
    patient   = st.session_state.patient_identifie
    resultat  = st.session_state.recommandation

    bouton_retour()

    hopital_info = hopitaux.find_one({"_id": resultat["hopital_id"]})
    if hopital_info and "localisation" in hopital_info:
        coords_hop = hopital_info["localisation"]["coordinates"]
        lat_hop, lon_hop = coords_hop[1], coords_hop[0]
    else:
        lat_hop, lon_hop = None, None

    default_lat_amb = st.session_state.get("lat_ambulance", 34.0150)
    default_lon_amb = st.session_state.get("lon_ambulance", -6.8300)

    if "lat_ambulance" not in st.session_state:
        st.session_state.lat_ambulance = default_lat_amb
    if "lon_ambulance" not in st.session_state:
        st.session_state.lon_ambulance = default_lon_amb

    score_ia    = resultat.get("score_ia")
    ia_confirme = resultat.get("ia_confirme")
    badge_ia = ""
    if score_ia is not None:
        icone_ia = "✓" if ia_confirme else "≈"
        texte_ia = "confirme" if ia_confirme else "nuance"
        badge_ia = f"<div class='score-badge' style='background:{BLUE if ia_confirme else AMBER}'>{icone_ia} IA (Random Forest) {texte_ia} — {score_ia}%</div>"

    route = None
    champs_eta = None
    if lat_hop is not None:
        from itineraire import calculer_itineraire

        route = calculer_itineraire(st.session_state.lat_ambulance, st.session_state.lon_ambulance, lat_hop, lon_hop)
        if route.get("statut") == "ok":
            champs_eta = enregistrer_eta_recommandation(resultat, route)

    st.markdown("<div class='section-title'>Orientation rapide</div>", unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class='summary-card'>
            <div class='summary-label'>Patient</div>
            <div class='summary-kpi'>{patient.get('nom', '')} {patient.get('prenom', '')}</div>
            <div style='margin-top:10px;'>
                {badge_urgence(resultat.get('niveau_urgence', ''))}
                <span class='legend-pill' style='margin-left:8px;'>Hôpital recommandé</span>
            </div>
            <div style='margin-top:10px;font-size:18px;font-weight:800;color:{NAVY};'>{resultat['hopital_nom']}</div>
            <div style='margin-top:8px;color:{GREY};font-size:14px;'>Score recommandation: <b style='color:{NAVY};'>{resultat.get('score', 0)}/100</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.metric("Distance", f"{route['distance_km']} km" if route and route.get("statut") == "ok" else "En attente")
    with col_b:
        st.metric("Temps estimé", f"{route['duree_min']} min" if route and route.get("statut") == "ok" else "En attente")
    with col_c:
        st.metric("Position", "Détectée automatiquement")

    tabs = st.tabs(["Orientation", "Itinéraire", "Détails"])

    with tabs[0]:
        col_main, col_side = st.columns([1.7, 0.8], gap="large")

        with col_main:
            st.markdown("<div class='section-title'>🗺️ Carte d'itinéraire</div>", unsafe_allow_html=True)
            st.markdown("<div class='section-sub'>La carte occupe l'espace principal pour un usage en intervention.</div>", unsafe_allow_html=True)

            if route and route.get("statut") == "ok":
                lat_centre = (st.session_state.lat_ambulance + lat_hop) / 2
                lon_centre = (st.session_state.lon_ambulance + lon_hop) / 2
                carte = folium.Map(location=[lat_centre, lon_centre], zoom_start=13)

                folium.Marker(
                    location=[st.session_state.lat_ambulance, st.session_state.lon_ambulance],
                    popup="🚑 Position ambulance",
                    tooltip="Position ambulance",
                    icon=folium.Icon(color="red", icon="plus-sign"),
                ).add_to(carte)
                folium.Marker(
                    location=[lat_hop, lon_hop],
                    popup=f"🏥 {hopital_info['nom']}",
                    tooltip=hopital_info["nom"],
                    icon=folium.Icon(color="green", icon="plus-sign"),
                ).add_to(carte)
                folium.PolyLine(
                    route["coords_trajet"],
                    color="#1E5F8C",
                    weight=6,
                    opacity=0.85,
                    tooltip=f"Trajet : {route['distance_km']} km — {route['duree_min']} min",
                ).add_to(carte)

                st_folium(carte, width=None, height=640, returned_objects=[])
            else:
                st.warning(f"Erreur de trajet : {route.get('message', 'impossible')}" if route else "Itinéraire indisponible")

        with col_side:
            st.markdown("<div class='summary-card'>", unsafe_allow_html=True)
            st.markdown("<div class='section-title'>Actions</div>", unsafe_allow_html=True)
            if route and route.get("statut") == "ok":
                if champs_eta:
                    st.success(champs_eta["notification_eta"])
                st.markdown(
                    f"<div class='legend-pill' style='display:block;margin-bottom:10px;'>Distance: {route['distance_km']} km</div>",
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f"<div class='legend-pill' style='display:block;margin-bottom:10px;'>Temps: {route['duree_min']} min</div>",
                    unsafe_allow_html=True,
                )
                if st.button("▶ Démarrer la navigation", type="primary", use_container_width=True):
                    st.session_state.mode = "resultat"
                    st.rerun()
            else:
                st.info("Le trajet n'a pas encore pu être calculé.")
            st.markdown("</div>", unsafe_allow_html=True)

            with st.expander("Pourquoi cet hôpital ?", expanded=False):
                for raison in resultat.get("raison_recommandation", []):
                    st.markdown(f"- {raison}")

    with tabs[1]:
        st.markdown("<div class='section-title'>🧭 Itinéraire</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>Les coordonnées précises restent masquées pour alléger l'écran principal.</div>", unsafe_allow_html=True)

        with st.expander("Position détectée automatiquement", expanded=False):
            st.write("Position ambulance activée")
            col_lat, col_lon = st.columns(2)
            with col_lat:
                lat_amb = st.number_input("Latitude ambulance", value=float(st.session_state.lat_ambulance), format="%.4f")
            with col_lon:
                lon_amb = st.number_input("Longitude ambulance", value=float(st.session_state.lon_ambulance), format="%.4f")

            if st.button("Recalculer le trajet", use_container_width=True):
                st.session_state.lat_ambulance = lat_amb
                st.session_state.lon_ambulance = lon_amb
                if lat_hop is not None:
                    from itineraire import calculer_itineraire
                    route = calculer_itineraire(lat_amb, lon_amb, lat_hop, lon_hop)
                    if route.get("statut") == "ok":
                        enregistrer_eta_recommandation(resultat, route)
                        st.success("Trajet recalculé")
                        st.rerun()
                    else:
                        st.error(route.get("message", "Erreur de calcul"))

        if route and route.get("statut") == "ok":
            col_d, col_t = st.columns(2)
            with col_d:
                st.metric("Distance", f"{route['distance_km']} km")
            with col_t:
                st.metric("Temps estimé", f"{route['duree_min']} min")

    with tabs[2]:
        st.markdown("<div class='section-title'>📋 Détails</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>Informations techniques regroupées dans des panneaux repliables.</div>", unsafe_allow_html=True)

        with st.expander("Identité patient", expanded=False):
            st.markdown(
                f"""
                <div class='patient-info'>
                    <b>Nom :</b> {patient.get('nom', '')} {patient.get('prenom', '')}<br>
                    <b>Âge :</b> {patient.get('age', '')} ans<br>
                    <b>Cas :</b> {LIBELLES_CAS.get(resultat['type_cas'], resultat['type_cas'])}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Raisons du choix de l'hôpital", expanded=False):
            for raison in resultat.get("raison_recommandation", []):
                st.markdown(f"- {raison}")

        with st.expander("Informations hospitalières", expanded=False):
            st.markdown(
                f"""
                <div class='hopital-card'>
                    <div class='hopital-nom'>🏥 {resultat['hopital_nom']}</div>
                    <div class='score-badge-lg'>Score métier {resultat['score']}/100</div>
                    {badge_ia}
                    <div class='hopital-meta'>
                        📞 {hopital_info.get('telephone', '') if hopital_info else ''}<br>
                        📍 {hopital_info.get('adresse', '') if hopital_info else ''}<br>
                        🛏️ {hopital_info.get('capacite_disponible', '') if hopital_info else ''} lits disponibles sur {hopital_info.get('capacite_totale', '') if hopital_info else ''}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()
    if st.button("🔄 Nouveau patient", type="secondary", use_container_width=True):
        retour_accueil()
        st.rerun()