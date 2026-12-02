"""Bout en bout en MODE_FAUX : API -> superviseur -> agent documents -> vraie recherche ; et l'évaluation."""
import os

os.environ["MODE_FAUX"] = "1"
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

from assistant.agents import construire_graphe  # noqa: E402
from assistant.index import chercher, construire_index  # noqa: E402
from assistant.outils import calculer  # noqa: E402
from evaluation.evaluer import evaluer  # noqa: E402
from tests.faux import FauxModele, chercher_documents, demande_outil, faux_superviseur  # noqa: E402


def test_recherche_dans_les_vrais_documents():
    base = construire_index()
    resultat = chercher(base, "congés payés par an")
    assert resultat.startswith("[conges.txt]")
    assert chercher(base, "congés", seuil=2.0) == "AUCUN DOCUMENT PERTINENT"


def test_api_bout_en_bout():
    from app.main import app
    with TestClient(app) as client:                      # "with" : lance le lifespan (construit le graphe)
        r = client.post("/ask", json={"question": "Combien de jours de congés ?", "thread_id": "x"})
        assert r.status_code == 200
        assert r.json()["agents"] == ["documents"]
        assert client.post("/ask", json={"question": ""}).status_code == 422   # validation Pydantic


def test_evaluation_compte_les_erreurs():
    jeu = [{"question": "Congés ?", "agents": ["documents"], "mots": ["25"]},
           {"question": "Match ?", "agents": ["hors_sujet"], "mots": None}]
    # 2e question : le superviseur envoie à tort vers "documents" -> une erreur de chemin attendue
    llm = FauxModele(messages=iter([
        demande_outil("chercher_documents", {"question": "congés"}, "a"), AIMessage(content="25 jours [conges.txt]."),
        demande_outil("chercher_documents", {"question": "match"}, "b"), AIMessage(content="Rien trouvé."),
    ]))
    g = construire_graphe(faux_superviseur("documents", "fin", "documents", "fin"), llm,
                          [chercher_documents], [calculer])
    res = evaluer(g, jeu)
    assert res["bon_chemin"] == 0.5
    assert res["reponses_justes"] == 1.0
    assert res["refus_corrects"] == 0.0
