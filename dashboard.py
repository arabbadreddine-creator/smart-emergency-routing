import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import folium
from streamlit_folium import st_folium
from config import hopitaux, patients, recommandations
from constantes import LIBELLES_CAS, LIBELLES_URGENCE
from datetime import datetime

st.set_page_config(
    page_title="Système Orientation Patients — Rabat-Salé-Témara",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

NAVY = "#0B2545"
BLUE = "#1E5F8C"
RED = "#C8102E"
GREEN = "#1B8A5A"
AMBER = "#D98E04"
GREY = "#8B95A1"
BG = "#F7F9FB"
CARD_BG = "#FFFFFF"

st.markdown(
    f"""
<style>
    .stApp {{
        background: linear-gradient(180deg, #F3F7FB 0%, #F8FAFC 25%, #FBFCFD 100%);
    }}
    [data-testid="stHeader"] {{ background-color: {BG}; }}
    .block-container {{
        max-width: 1200px;
        padding-top: 1rem;
        padding-bottom: 2rem;
    }}
    h1, h2, h3 {{ color: {NAVY} !important; font-family: 'Helvetica Neue', Arial, sans-serif; }}
    p, span, label, .stMarkdown {{ color: {NAVY}; }}
    .eyebrow {{
        color: {GREY}; font-size: 13px; letter-spacing: 1.4px;
        text-transform: uppercase; font-weight: 700; margin-bottom: 2px;
    }}
    .kpi-card {{
        background: {CARD_BG}; border-radius: 16px; padding: 18px 20px;
        border-left: 5px solid {BLUE}; box-shadow: 0 2px 10px rgba(11,37,69,0.06);
    }}
    .kpi-card.alert {{ border-left-color: {RED}; }}
    .kpi-card.ok {{ border-left-color: {GREEN}; }}
    .kpi-card.warn {{ border-left-color: {AMBER}; }}
    .kpi-icon {{ font-size: 24px; margin-bottom: 6px; }}
    .kpi-number {{
        font-size: 34px; font-weight: 800; color: {NAVY}; line-height: 1.1;
        font-family: 'Helvetica Neue', Arial, sans-serif;
    }}
    .kpi-label {{ color: {GREY}; font-size: 13px; font-weight: 600; margin-top: 4px; }}
    .section-title {{ color: {NAVY}; font-size: 20px; font-weight: 800; margin: 6px 0 2px 0; }}
    .section-sub {{ color: {GREY}; font-size: 13px; margin-bottom: 14px; }}
    .resume-box {{
        background: {CARD_BG}; border-radius: 14px; padding: 16px 18px;
        border-left: 5px solid {NAVY}; margin-bottom: 16px;
        font-size: 14.5px; color: {NAVY}; line-height: 1.7;
        box-shadow: 0 1px 4px rgba(11,37,69,0.06);
    }}
    .panel-card {{
        background: {CARD_BG}; border-radius: 16px; padding: 16px 18px;
        box-shadow: 0 1px 4px rgba(11,37,69,0.06); border: 1px solid #E6ECF2;
        margin-bottom: 12px;
    }}
    .legend-pill {{
        display: inline-block; padding: 6px 10px; border-radius: 999px;
        font-size: 12px; font-weight: 700; margin: 4px 6px 4px 0;
        background: #EEF3F8; color: {NAVY};
    }}
    .status-dot {{ display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:8px; }}
    .ai-card {{
        background: linear-gradient(135deg, {NAVY}, {BLUE}); color: white;
        border-radius: 18px; padding: 16px 18px; box-shadow: 0 4px 14px rgba(11,37,69,0.15);
    }}
    .ai-score {{ font-size: 34px; font-weight: 800; line-height: 1; }}
    .ai-meta {{ opacity: 0.95; line-height: 1.7; font-size: 14px; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: .55rem; flex-wrap: wrap; }}
    .stTabs [data-baseweb="tab"] {{ border-radius: 999px; padding: 0.55rem 1rem; font-weight: 700; }}
    .stTabs [aria-selected="true"] {{ background: #0671B2; color: white; }}
    @media (max-width: 900px) {{
        h1 {{ font-size: 24px !important; }}
        .kpi-number {{ font-size: 28px; }}
        .section-title {{ font-size: 17px; }}
    }}
    hr {{ border-color: #E3E8EE; }}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown("<div class='eyebrow'>Région Rabat · Salé · Témara</div>", unsafe_allow_html=True)
st.markdown("<h1 style='margin-top:0;font-size:30px;'>🏥 Centre de pilotage — Orientation des patients</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#8B95A1;margin-top:-8px'>Vue claire, carte centrale et décisions prioritaires</p>", unsafe_allow_html=True)
st.divider()


@st.cache_data(ttl=10)
def charger_donnees():
    liste_hopitaux = list(hopitaux.find())
    liste_patients = list(patients.find())
    liste_recommandations = list(
        recommandations.find({}, {"_id": 0}).sort("date_recommandation", -1).limit(100)
    )
    return liste_hopitaux, liste_patients, liste_recommandations


liste_hopitaux, liste_patients, liste_recommandations = charger_donnees()
df_hopitaux = pd.DataFrame(liste_hopitaux)
df_reco = pd.DataFrame(liste_recommandations) if liste_recommandations else pd.DataFrame()

taux_dispo_global = 0
hopitaux_critiques = []
if not df_hopitaux.empty:
    total_dispo = df_hopitaux["capacite_disponible"].sum()
    total_cap = df_hopitaux["capacite_totale"].sum()
    taux_dispo_global = round(total_dispo / max(total_cap, 1) * 100, 1)
    for h in liste_hopitaux:
        taux = h.get("capacite_disponible", 0) / max(h.get("capacite_totale", 1), 1) * 100
        if taux < 15:
            hopitaux_critiques.append(h["nom"])

patients_en_route = list(recommandations.find({"statut": "en_route"}).sort("date_recommandation", -1))


def normaliser_urgence(val):
    if not isinstance(val, str):
        return val
    v = val.strip().lower().replace("é", "e").replace("è", "e")
    return LIBELLES_URGENCE.get(v, val).split("—")[0].strip()


def formater_notification_eta(reco):
    eta_min = reco.get("eta_min")
    eta_arrivee = reco.get("eta_arrivee")

    if eta_min is None and eta_arrivee is None:
        return "Notification ETA en attente de calcul du trajet"
    if eta_min is not None and eta_arrivee is not None:
        return f"Le patient arrivera dans {eta_min} min vers {eta_arrivee}"
    if eta_min is not None:
        return f"Le patient arrivera dans {eta_min} min"
    return f"Arrivée estimée vers {eta_arrivee}"


score_moyen = round(df_reco["score"].mean(), 1) if not df_reco.empty and "score" in df_reco.columns else 0
nb_critiques = len(df_reco[df_reco["niveau_urgence"] == "critique"]) if not df_reco.empty and "niveau_urgence" in df_reco.columns else 0
cas_frequent = df_reco["type_cas"].value_counts().index[0] if not df_reco.empty and "type_cas" in df_reco.columns else "N/A"
cas_frequent_libelle = LIBELLES_CAS.get(cas_frequent, cas_frequent)
hopital_top = df_reco["hopital_nom"].value_counts().index[0] if not df_reco.empty and "hopital_nom" in df_reco.columns else "N/A"

st.markdown(
    f"""
    <div class='resume-box'>
        📊 <b>Résumé du jour</b> — {len(liste_recommandations)} recommandations émises, capacité disponible globale de <b>{taux_dispo_global}%</b>.
        L'hôpital le plus sollicité est <b>{hopital_top}</b>, le type de cas le plus fréquent est <b>{cas_frequent_libelle}</b>.
        {f"{nb_critiques} cas critiques recensés." if nb_critiques else "Aucun cas critique recensé."}
    </div>
    """,
    unsafe_allow_html=True,
)

if patients_en_route:
    patients_avec_eta = [r for r in patients_en_route if r.get("eta_min") is not None]
    if patients_avec_eta:
        prochain = min(patients_avec_eta, key=lambda r: r.get("eta_min", 999999))
        st.info(
            f"⏳ Prochaine arrivée estimée: {prochain.get('patient_nom', prochain.get('patient_id', 'Patient'))} dans {prochain.get('eta_min')} min vers {prochain.get('eta_arrivee', '')}"
        )

tabs = st.tabs(["Vue générale", "Capacités", "Statistiques", "Historique"])

with tabs[0]:
    col_carte, col_info = st.columns([1.85, 0.95], gap="large")

    with col_carte:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>📍 Carte des hôpitaux</div>", unsafe_allow_html=True)
        st.markdown("<div class='section-sub'>État du réseau: disponible, en surveillance, saturé</div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <span class='legend-pill'><span class='status-dot' style='background:{GREEN}'></span>Disponible</span>
            <span class='legend-pill'><span class='status-dot' style='background:{AMBER}'></span>En surveillance</span>
            <span class='legend-pill'><span class='status-dot' style='background:{RED}'></span>Saturé</span>
            """,
            unsafe_allow_html=True,
        )

        carte = folium.Map(location=[34.020, -6.840], zoom_start=11, tiles="CartoDB positron")
        for h in liste_hopitaux:
            if "localisation" in h and h["localisation"]:
                coords = h["localisation"]["coordinates"]
                lat, lon = coords[1], coords[0]
                taux = h.get("capacite_disponible", 0) / max(h.get("capacite_totale", 1), 1) * 100
                couleur = RED if taux < 15 else (AMBER if taux < 35 else GREEN)
                folium.CircleMarker(
                    location=[lat, lon],
                    radius=10 + (h.get("capacite_disponible", 0) / 30),
                    popup=folium.Popup(
                        f"<b>{h['nom']}</b><br>Disponible : {h.get('capacite_disponible', 0)}/{h.get('capacite_totale', 0)} lits<br>{h.get('telephone', '')}",
                        max_width=240,
                    ),
                    tooltip=h["nom"],
                    color=couleur,
                    fill=True,
                    fill_color=couleur,
                    fill_opacity=0.65,
                    weight=2,
                ).add_to(carte)

        st_folium(carte, width=None, height=580, returned_objects=[])
        st.markdown("</div>", unsafe_allow_html=True)

    with col_info:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🧠 Décision de l'IA</div>", unsafe_allow_html=True)
        if not df_reco.empty:
            derniere = df_reco.iloc[0]
            score_ia    = derniere.get("score_ia")
            ia_confirme = derniere.get("ia_confirme")

            score_ia    = derniere.get("score_ia")
            ia_confirme = derniere.get("ia_confirme")

            badge_ia_html = ""
            if score_ia is not None:
                couleur_ia = "#1B8A5A" if ia_confirme else "#D98E04"
                icone_ia   = "✓ confirme" if ia_confirme else "≈ nuance"
                badge_ia_html = f"<div style='margin-top:10px;background:{couleur_ia};border-radius:12px;padding:6px 14px;display:inline-block;font-size:13px;font-weight:700;color:white;'>IA Random Forest {icone_ia} — {score_ia}%</div>"

            raisons = derniere.get("raison_recommandation", [])
            raisons_txt = ", ".join(raisons[:2]) if isinstance(raisons, list) else "N/A"
            cas_txt     = LIBELLES_CAS.get(derniere.get("type_cas", ""), derniere.get("type_cas", ""))
            urgence_txt = normaliser_urgence(derniere.get("niveau_urgence", ""))

            html_panel = (
                "<div class='ai-card'>"
                "<div style='font-size:13px;opacity:.9;margin-bottom:6px;'>Dernière recommandation</div>"
                f"<div style='font-size:20px;font-weight:800;margin-bottom:8px;'>{derniere.get('hopital_nom', 'N/A')}</div>"
                f"<div class='ai-score'>{derniere.get('score', 0)}/100</div>"
                f"{badge_ia_html}"
                "<div style='margin-top:10px;opacity:.95;line-height:1.7;font-size:14px;'>"
                f"Cas: {cas_txt}<br>"
                f"Urgence: {urgence_txt}<br>"
                f"Règle: {raisons_txt}"
                "</div>"
                "</div>"
            )

            st.markdown(html_panel, unsafe_allow_html=True)
        else:
            st.info("Aucune recommandation disponible")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🚨 Alertes</div>", unsafe_allow_html=True)
        if hopitaux_critiques:
            for nom in hopitaux_critiques[:5]:
                st.markdown(f"⚠️ {nom}")
        else:
            st.success("Aucune alerte de capacité")

        st.markdown("<hr>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>📌 KPI clés</div>", unsafe_allow_html=True)
        st.metric("Recommandations", len(liste_recommandations))
        st.metric("Capacité globale", f"{taux_dispo_global}%")
        st.metric("Score moyen", f"{score_moyen}/100")
        st.metric("Patients en route", len(patients_en_route))
        st.markdown("</div>", unsafe_allow_html=True)

    if patients_en_route:
        with st.expander(f"🚑 Patients en route ({len(patients_en_route)})", expanded=False):
            for reco in patients_en_route:
                col_info, col_action = st.columns([4, 1])
                with col_info:
                    urgence_aff = normaliser_urgence(reco.get("niveau_urgence", ""))
                    cas_aff = LIBELLES_CAS.get(reco.get("type_cas", ""), reco.get("type_cas", ""))
                    st.markdown(
                        f"""
                        <div style='background:{CARD_BG};border-radius:12px;padding:12px 16px;border-left:5px solid {AMBER};margin-bottom:8px;box-shadow:0 1px 3px rgba(11,37,69,0.06);'>
                            <b>{reco.get('patient_nom', reco.get('patient_id', ''))}</b> ({reco.get('patient_age', '?')} ans) — {cas_aff}
                            &nbsp;·&nbsp; Urgence : <b>{urgence_aff}</b>
                            &nbsp;·&nbsp; → <b>{reco.get('hopital_nom', '')}</b>
                            &nbsp;·&nbsp; Score {reco.get('score', '')}/100
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    st.caption(formater_notification_eta(reco))
                with col_action:
                    if st.button("✅ Confirmer", key=f"confirm_{reco.get('patient_id')}_{reco.get('date_recommandation')}"):
                        recommandations.update_one(
                            {"patient_id": reco["patient_id"], "date_recommandation": reco["date_recommandation"]},
                            {"$set": {"statut": "arrive"}},
                        )
                        st.success(f"Patient {reco.get('patient_nom', '')} confirmé arrivé")
                        st.cache_data.clear()
                        st.rerun()

with tabs[1]:
    st.markdown("<div class='section-title'>🛏️ Capacités</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Barres horizontales simples pour lire rapidement les capacités disponibles</div>", unsafe_allow_html=True)

    cap_data = []
    for h in liste_hopitaux:
        cap_data.append(
            {
                "Hôpital": h["nom"],
                "Disponible": h.get("capacite_disponible", 0),
                "Occupée": h.get("capacite_totale", 0) - h.get("capacite_disponible", 0),
            }
        )
    df_cap = pd.DataFrame(cap_data)

    fig4 = go.Figure()
    fig4.add_trace(go.Bar(name="Disponible", x=df_cap["Hôpital"], y=df_cap["Disponible"], marker_color=GREEN))
    fig4.add_trace(go.Bar(name="Occupée", x=df_cap["Hôpital"], y=df_cap["Occupée"], marker_color="#E3E8EE"))
    fig4.update_layout(
        barmode="stack",
        height=430,
        plot_bgcolor=CARD_BG,
        paper_bgcolor=CARD_BG,
        font_color=NAVY,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis_tickangle=-20,
    )
    st.plotly_chart(fig4, use_container_width=True)

with tabs[2]:
    st.markdown("<div class='section-title'>📊 Statistiques</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Volumes et répartitions des recommandations</div>", unsafe_allow_html=True)

    col_cas, col_urgence = st.columns(2)
    with col_cas:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🩺 Types de cas</div>", unsafe_allow_html=True)
        if not df_reco.empty and "type_cas" in df_reco.columns:
            cas_count = df_reco["type_cas"].value_counts().reset_index()
            cas_count.columns = ["Type de cas", "Total"]
            cas_count["Type de cas"] = cas_count["Type de cas"].map(lambda x: LIBELLES_CAS.get(x, x))
            cas_count = cas_count.sort_values("Total", ascending=True)
            fig2 = px.bar(cas_count, x="Total", y="Type de cas", orientation="h", color_discrete_sequence=[NAVY])
            fig2.update_layout(height=360, showlegend=False, plot_bgcolor=CARD_BG, paper_bgcolor=CARD_BG, font_color=NAVY, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None, yaxis_title=None)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Aucune donnée disponible")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_urgence:
        st.markdown("<div class='panel-card'>", unsafe_allow_html=True)
        st.markdown("<div class='section-title'>🚨 Niveaux d'urgence</div>", unsafe_allow_html=True)
        if not df_reco.empty and "niveau_urgence" in df_reco.columns:
            urgence_count = df_reco["niveau_urgence"].value_counts().reset_index()
            urgence_count.columns = ["Niveau", "Total"]
            couleurs_urgence = {"critique": RED, "eleve": AMBER, "moyen": BLUE, "faible": GREEN}
            urgence_count["Libellé"] = urgence_count["Niveau"].map(normaliser_urgence)
            fig3 = px.bar(urgence_count, x="Libellé", y="Total", color="Niveau", color_discrete_map=couleurs_urgence)
            fig3.update_layout(height=360, showlegend=False, plot_bgcolor=CARD_BG, paper_bgcolor=CARD_BG, font_color=NAVY, margin=dict(l=0, r=0, t=10, b=0), xaxis_title=None)
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Aucune donnée disponible")
        st.markdown("</div>", unsafe_allow_html=True)

with tabs[3]:
    st.markdown("<div class='section-title'>📋 Historique</div>", unsafe_allow_html=True)
    st.markdown("<div class='section-sub'>Recherche et filtres pour trier les recommandations</div>", unsafe_allow_html=True)

    if not df_reco.empty:
        df_affiche = df_reco.copy()
        if "type_cas" in df_affiche.columns:
            df_affiche["type_cas"] = df_affiche["type_cas"].map(lambda x: LIBELLES_CAS.get(x, x))
        if "niveau_urgence" in df_affiche.columns:
            df_affiche["niveau_urgence"] = df_affiche["niveau_urgence"].map(normaliser_urgence)
        if "date_recommandation" in df_affiche.columns:
            df_affiche["date_recommandation"] = pd.to_datetime(df_affiche["date_recommandation"], errors="coerce").dt.strftime("%d/%m %H:%M")

        cols = st.columns([1.5, 1, 1])
        with cols[0]:
            recherche = st.text_input("Rechercher un patient ou un hôpital")
        with cols[1]:
            filtre_urgence = st.selectbox("Filtrer par urgence", ["Toutes"] + sorted(df_affiche["niveau_urgence"].dropna().unique().tolist()) if "niveau_urgence" in df_affiche.columns else ["Toutes"])
        with cols[2]:
            filtre_hopital = st.selectbox("Filtrer par hôpital", ["Tous"] + sorted(df_affiche["hopital_nom"].dropna().unique().tolist()) if "hopital_nom" in df_affiche.columns else ["Tous"])

        if recherche:
            mask = pd.Series(False, index=df_affiche.index)
            for colonne in [c for c in ["patient_id", "hopital_nom", "type_cas", "niveau_urgence", "statut"] if c in df_affiche.columns]:
                mask = mask | df_affiche[colonne].astype(str).str.contains(recherche, case=False, na=False)
            df_affiche = df_affiche[mask]

        if filtre_urgence != "Toutes" and "niveau_urgence" in df_affiche.columns:
            df_affiche = df_affiche[df_affiche["niveau_urgence"] == filtre_urgence]
        if filtre_hopital != "Tous" and "hopital_nom" in df_affiche.columns:
            df_affiche = df_affiche[df_affiche["hopital_nom"] == filtre_hopital]

        colonnes_renommees = {
            "patient_id": "Patient",
            "hopital_nom": "Hôpital",
            "type_cas": "Type de cas",
            "niveau_urgence": "Urgence",
            "score": "Score",
            "statut": "Statut",
            "date_recommandation": "Date",
        }
        colonnes_dispo = [c for c in colonnes_renommees if c in df_affiche.columns]
        df_affiche = df_affiche[colonnes_dispo].rename(columns=colonnes_renommees)

        st.dataframe(
            df_affiche.head(20),
            use_container_width=True,
            height=420,
            column_config={
                "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.0f")
            },
        )
    else:
        st.info("Aucune recommandation dans la base de données")

st.markdown(
    f"<div style='text-align:center;color:{GREY};font-size:12px;margin-top:24px'>Système Intelligent d'Orientation des Patients — Rabat-Salé-Témara</div>",
    unsafe_allow_html=True,
)