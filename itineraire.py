import requests
import polyline

ORS_API_KEY = "eyJvcmciOiI1YjNjZTM1OTc4NTExMTAwMDFjZjYyNDgiLCJpZCI6ImM2OWU2NTBjMjdiZjQ5YzRiZjQyOTZkOTM1NDAzMjViIiwiaCI6Im11cm11cjY0In0="

def calculer_itineraire(lat_depart, lon_depart, lat_arrivee, lon_arrivee):
    """Calcule l'itinéraire entre ambulance et hôpital"""

    url = "https://api.openrouteservice.org/v2/directions/driving-car"

    headers = {
        "Authorization": ORS_API_KEY,
        "Content-Type" : "application/json"
    }

    body = {
        "coordinates": [
            [lon_depart,  lat_depart],
            [lon_arrivee, lat_arrivee]
        ]
    }

    try:
        response = requests.post(url, json=body, headers=headers, timeout=10)
        data     = response.json()

        if "routes" in data:
            route     = data["routes"][0]
            distance  = round(route["summary"]["distance"] / 1000, 1)
            duree     = round(route["summary"]["duration"] / 60, 1)
            geometrie = route["geometry"]

            # Décoder le trajet en liste de coordonnées
            coords_trajet = polyline.decode(geometrie)

            return {
                "statut"      : "ok",
                "distance_km" : distance,
                "duree_min"   : duree,
                "coords_trajet": coords_trajet
            }
        else:
            return {"statut": "erreur", "message": str(data)}

    except Exception as e:
        return {"statut": "erreur", "message": str(e)}