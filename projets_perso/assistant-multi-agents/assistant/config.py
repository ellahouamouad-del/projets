"""Tous les réglages du projet au même endroit (modifiables par variables d'environnement)."""
import os
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_DOCS = RACINE / "donnees"
DOSSIER_RESULTATS = RACINE / "resultats"

# Modèles (Ollama)
MODELE_CHAT = os.getenv("MODELE_CHAT", "llama3.2")
MODELE_EMBEDDINGS = os.getenv("MODELE_EMBEDDINGS", "nomic-embed-text")

# Mode "faux" : pas d'Ollama (tests, CI). Embeddings jouets + modèles factices.
MODE_FAUX = os.getenv("MODE_FAUX") == "1"

# Recherche
K = int(os.getenv("K", "2"))
SEUIL = float(os.getenv("SEUIL", "0.0"))   # score minimum ; 0 = désactivé (à calibrer)

# Superviseur
MAX_ETAPES = int(os.getenv("MAX_ETAPES", "4"))

MAX_PAS_AGENT = int(os.getenv("MAX_PAS_AGENT", "6"))
