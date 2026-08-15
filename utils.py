from config import patients

def generer_id_patient():
    """Génère le prochain ID patient disponible : p001, p002, p003..."""
    tous_ids = patients.distinct("_id")
    numeros = []
    for pid in tous_ids:
        if isinstance(pid, str) and pid.startswith("p") and pid[1:].isdigit():
            numeros.append(int(pid[1:]))
    prochain = max(numeros) + 1 if numeros else 1
    return f"p{prochain:03d}"