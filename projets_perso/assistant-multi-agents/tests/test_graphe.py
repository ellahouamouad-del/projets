"""Tests de la mécanique du système multi-agents (sans Ollama)."""
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from assistant.agents import construire_graphe, nettoyer_choix, poser
from assistant.outils import calculer
from tests.faux import FauxModele, chercher_documents, demande_outil, faux_superviseur

OUTILS_DOC = [chercher_documents]
OUTILS_CALCUL = [calculer]


def llm_documents(n=1):
    """Pour chaque question : demande l'outil de recherche, puis répond avec la source."""
    reponses = []
    for i in range(n):
        reponses += [demande_outil("chercher_documents", {"question": "congés"}, f"d{i}"),
                     AIMessage(content="Vous avez 25 jours de congés par an [conges.txt].")]
    return reponses


def test_calculer_est_securise():
    assert calculer.invoke({"expression": "25 - 7"}) == "18"
    assert "refusée" in calculer.invoke({"expression": "__import__('os').system('ls')"})


def test_nettoyer_choix():
    assert nettoyer_choix(" Documents\n") == "documents"
    assert nettoyer_choix("Réponse : calcul.") == "calcul"
    assert nettoyer_choix("je ne sais pas") == "fin"


def test_question_documents():
    g = construire_graphe(faux_superviseur("documents", "fin"), FauxModele(messages=iter(llm_documents())),
                          OUTILS_DOC, OUTILS_CALCUL)
    r = poser(g, "Combien de jours de congés ?", "t")
    assert r["agents"] == ["documents"]
    assert "[conges.txt]" in r["reponse"]


def test_documents_puis_calcul():
    reponses = llm_documents() + [demande_outil("calculer", {"expression": "25 - 7"}, "c1"),
                                  AIMessage(content="Il vous reste 18 jours.")]
    g = construire_graphe(faux_superviseur("documents", "calcul", "fin"), FauxModele(messages=iter(reponses)),
                          OUTILS_DOC, OUTILS_CALCUL)
    r = poser(g, "J'ai pris 7 jours, combien m'en reste-t-il ?", "t")
    assert r["agents"] == ["documents", "calcul"]
    assert "18" in r["reponse"]


def test_hors_sujet():
    g = construire_graphe(faux_superviseur("hors_sujet"), FauxModele(messages=iter([])), OUTILS_DOC, OUTILS_CALCUL)
    r = poser(g, "Qui a gagné le match ?", "t")
    assert r["agents"] == ["hors_sujet"]


def test_garde_fou_max_etapes():
    g = construire_graphe(faux_superviseur("documents"), FauxModele(messages=iter(llm_documents(10))),
                          OUTILS_DOC, OUTILS_CALCUL)
    r = poser(g, "Combien de jours de congés ?", "t")
    assert len(r["agents"]) == 4          # MAX_ETAPES : il s'arrête même si le superviseur boucle


def test_memoire_par_thread():
    g = construire_graphe(faux_superviseur("documents", "fin", "fin"), FauxModele(messages=iter(llm_documents())),
                          OUTILS_DOC, OUTILS_CALCUL, checkpointer=InMemorySaver())
    poser(g, "Combien de jours de congés ?", "mouad")
    r = poser(g, "Merci !", "mouad")
    etat = g.get_state({"configurable": {"thread_id": "mouad"}})
    assert len(etat.values["messages"]) == 3   # question, réponse, « Merci ! » (le superviseur a dit fin)
    assert r["agents"] == []
