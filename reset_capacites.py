from config import hopitaux

capacites_origine = {
    "h01": 75,
    "h02": 60,
    "h03": 45,
    "h04": 120,
    "h05": 5,
    "h06": 40,
    "h07": 150
}

for hopital_id, capacite in capacites_origine.items():
    result = hopitaux.update_one(
        {"_id": hopital_id},
        {"$set": {"capacite_disponible": capacite}}
    )
    print(f"{hopital_id} -> {capacite} (modifie: {result.modified_count})")

print("\nReinitialisation terminee !")