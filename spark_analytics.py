import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, max, min, round as spark_round
import json
from py4j.protocol import Py4JJavaError
import pymongo

# Utiliser le même interpréteur Python pour PySpark (utile sans rouvrir le terminal)
os.environ.setdefault('PYSPARK_PYTHON', sys.executable)
os.environ.setdefault('PYSPARK_DRIVER_PYTHON', sys.executable)


# ── Initialiser Spark ──────────────────────────────────────
spark = SparkSession.builder \
    .appName("PFE_Orientation_Patients") \
    .config("spark.mongodb.input.uri", "mongodb://localhost:27017/EmergencyDB.recommandation") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")
print("Spark Session démarrée !")
try:
  scala_version = spark.sparkContext._jvm.scala.util.Properties.versionString()
except Exception:
  scala_version = "inconnue"
print(f"Spark version: {spark.version} | Scala version: {scala_version}")


def analyser_recommandations():
    """Analyse complète des recommandations depuis MongoDB"""

    # ── Charger les données depuis MongoDB (avec fallback pymongo)
    try:
      df = spark.read \
        .format("mongo") \
        .load()
    except Exception as e:
      print("Chargement via connecteur MongoDB échoué:", repr(e))
      print("Tentative de fallback via pymongo (chargement en mémoire)...")
      client = pymongo.MongoClient("mongodb://localhost:27017")
      db = client["EmergencyDB"]
      coll = db["recommandation"]
      docs = list(coll.find())
      # Convertir ObjectId en str pour éviter les problèmes de sérialisation
      for d in docs:
        if "_id" in d:
          d["_id"] = str(d["_id"])
        # Normaliser les nombres: convertir les int en float pour éviter
        # les conflits de types lors de l'inférence de schéma Spark
        for k, v in list(d.items()):
          if isinstance(v, int):
            d[k] = float(v)
      if len(docs) == 0:
        # Créer un DataFrame vide avec aucune ligne mais lancer la suite
        df = spark.createDataFrame([], schema=None)
      else:
        df = spark.createDataFrame(docs)

    print(f"\nTotal recommandations chargées : {df.count()}")
    print("\nSchéma des données :")
    df.printSchema()

    # ── Analyse 1 : recommandations par hôpital ────────────
    print("\n── Recommandations par hôpital ──")
    df.groupBy("hopital_nom") \
      .agg(count("*").alias("total"),
           spark_round(avg("score"), 1).alias("score_moyen")) \
      .orderBy(col("total").desc()) \
      .show(truncate=False)

    # ── Analyse 2 : recommandations par type de cas ────────
    print("\n── Recommandations par type de cas ──")
    df.groupBy("type_cas") \
      .agg(count("*").alias("total")) \
      .orderBy(col("total").desc()) \
      .show(truncate=False)

    # ── Analyse 3 : recommandations par niveau urgence ─────
    print("\n── Recommandations par niveau d'urgence ──")
    df.groupBy("niveau_urgence") \
      .agg(count("*").alias("total"),
           spark_round(avg("score"), 1).alias("score_moyen")) \
      .orderBy(col("total").desc()) \
      .show(truncate=False)

    # ── Analyse 4 : score min, max, moyen global ───────────
    print("\n── Statistiques globales des scores ──")
    df.agg(
        spark_round(avg("score"), 1).alias("score_moyen"),
        spark_round(max("score"), 1).alias("score_max"),
        spark_round(min("score"), 1).alias("score_min")
    ).show()

    return df


# ── LANCEMENT ─────────────────────────────────────────────
if __name__ == "__main__":
    df = analyser_recommandations()
    spark.stop()
    print("\nAnalyse Spark terminée !")