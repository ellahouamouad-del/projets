"""Étape 4 : l'API. Lancement : uvicorn app.main:app --reload"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, Field

from assistant import config
from assistant.agents import construire_graphe, poser
from assistant.outils import creer_outils_calcul, creer_outils_documents

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("assistant")


def modeles():
    if config.MODE_FAUX:
        from langchain_core.messages import AIMessage
        from tests.faux import FauxModele, faux_superviseur
        return faux_superviseur("documents", "fin"), FauxModele(messages=iter([AIMessage(content="(mode faux)")] * 100))
    from langchain_ollama import ChatOllama
    llm = ChatOllama(model=config.MODELE_CHAT, temperature=0)
    return llm, llm


@asynccontextmanager
async def lifespan(app: FastAPI):
    llm_sup, llm_agents = modeles()
    app.state.graphe = construire_graphe(llm_sup, llm_agents, creer_outils_documents(), creer_outils_calcul(), checkpointer=InMemorySaver())
    log.info("Assistant prêt : modèle=%s", config.MODELE_CHAT)
    yield


app = FastAPI(title="Assistant multi-agents Altiva", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    thread_id: str = Field(default="defaut", max_length=100)


class Reponse(BaseModel):
    reponse: str
    agents: list[str]
    duree_s: float


@app.post("/ask", response_model=Reponse)
def ask(q: Question):
    duration = time.perf_counter()
    r = poser(app.state.graphe, q.question, q.thread_id)
    duration = time.perf_counter() - duration
    log.info(f"{q.thread_id} {r['agents']} {duration:.2f} s")
    return {"reponse": r["reponse"], "agents": r["agents"], "duree_s": duration}


@app.get("/sante")
def sante():
    return {"statut": "ok", "modele": config.MODELE_CHAT}
