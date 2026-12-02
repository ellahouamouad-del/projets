"""Étape 5 : évaluer le système et ENREGISTRER le résultat (LLMOps).
Lancement : python -m evaluation.evaluer   (MODELE_CHAT=llama3.2:1b pour un autre modèle)"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

from assistant import config
from assistant.agents import PROMPT_SUPERVISEUR, CONSIGNE_DOCUMENTS, construire_graphe, poser
from assistant.outils import creer_outils_calcul, creer_outils_documents

JEU_TEST = Path(__file__).parent / "jeu_test.json"


def evaluer(graphe, jeu: list[dict]) -> dict:
    lignes = []
    for i, cas in enumerate(jeu):
        debut = time.perf_counter()
        r = poser(graphe, cas["question"], f"eval-{i}")
        duree = time.perf_counter() - debut
        if cas["mots"] is None:
            juste = True
        else:
            juste = any(mot in r["reponse"].lower() for mot in cas["mots"])
        lignes.append({**cas, "obtenu": r["agents"], "reponse": r["reponse"], "duree_s": duree,
                       "bon_chemin": r["agents"] == cas["agents"], "juste": juste})

    avec_mots = [l for l in lignes if l["mots"] is not None]
    hors_sujet = [l for l in lignes if l["agents"] == ["hors_sujet"]]
    return {
        "bon_chemin": sum(l["bon_chemin"] for l in lignes) / len(lignes),
        "reponses_justes": sum(l["juste"] for l in avec_mots) / max(len(avec_mots), 1),
        "refus_corrects": sum(l["bon_chemin"] for l in hors_sujet) / max(len(hors_sujet), 1),
        "duree_moyenne_s": round(sum(l["duree_s"] for l in lignes) / len(lignes), 2),
        "details": lignes,
    }


def version_prompts() -> str:
    """Une empreinte courte des prompts : si on les modifie, l'empreinte change (versionnage)."""
    texte = PROMPT_SUPERVISEUR.messages[0].prompt.template + CONSIGNE_DOCUMENTS
    return hashlib.sha1(texte.encode()).hexdigest()[:8]


def main():
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model=config.MODELE_CHAT, temperature=0)
    graphe = construire_graphe(llm, llm, creer_outils_documents(), creer_outils_calcul())
    res = evaluer(graphe, json.loads(JEU_TEST.read_text(encoding="utf-8")))

    print(f"Modèle {config.MODELE_CHAT} | prompts {version_prompts()}")
    print(f"  bon chemin      : {res['bon_chemin']:.0%}")
    print(f"  réponses justes : {res['reponses_justes']:.0%}")
    print(f"  refus corrects  : {res['refus_corrects']:.0%}")
    print(f"  durée moyenne   : {res['duree_moyenne_s']} s")
    for l in res["details"]:
        if not (l["bon_chemin"] and l["juste"]):
            print(f"  ✗ {l['question']} → {l['obtenu']} | {l['reponse'][:70]}")

    config.DOSSIER_RESULTATS.mkdir(exist_ok=True)
    nom = f"{datetime.now():%Y%m%d-%H%M}_{config.MODELE_CHAT.replace(':', '-')}.json"
    (config.DOSSIER_RESULTATS / nom).write_text(json.dumps(
        {"modele": config.MODELE_CHAT, "prompts": version_prompts(), "k": config.K, "seuil": config.SEUIL, **res},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Résultats enregistrés dans resultats/{nom}")


if __name__ == "__main__":
    main()
