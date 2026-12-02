"""Étape 1 : charger les documents, les indexer, chercher."""
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore

from assistant import config


def charger_documents(dossier: Path = config.DOSSIER_DOCS) -> list[Document]:
    """Un Document par fichier .txt du dossier, avec metadata={"source": nom_du_fichier}."""
    l = [Document(page_content=doc.read_text(encoding="utf-8"), metadata={"source": doc.name}) for doc in sorted(Path(dossier).glob("*.txt")) if doc.read_text(encoding="utf-8").strip() != ""]
    return l


def creer_embeddings():
    """Embeddings jouets en MODE_FAUX (tests), sinon les vrais embeddings d'Ollama."""
    if config.MODE_FAUX:
        from assistant.jouet import EmbeddingsJouet
        return EmbeddingsJouet()
    from langchain_ollama import OllamaEmbeddings
    return OllamaEmbeddings(model=config.MODELE_EMBEDDINGS)


def construire_index(docs=None, embeddings=None) -> InMemoryVectorStore:
    """Indexe docs (par défaut : charger_documents()) avec embeddings (par défaut : creer_embeddings())."""
    index = InMemoryVectorStore.from_documents(docs or charger_documents(), embeddings or creer_embeddings())
    return index


def chercher(base: InMemoryVectorStore, question: str, k: int = config.K, seuil: float = config.SEUIL) -> str:
    """Les k passages les plus proches dont le score >= seuil, formatés "[source] texte" (un par ligne).
    Si aucun : renvoyer exactement "AUCUN DOCUMENT PERTINENT"."""
    contex = base.similarity_search_with_score(question, k=k)
    result = []
    i = 0
    for doc, score in contex:
        if score >= seuil and i <= k:
            result.append(f"[{doc.metadata['source']}] {doc.page_content.strip()}")
            i += 1
    result = "\n".join(result)
    if result == "":
        return "AUCUN DOCUMENT PERTINENT"
    return result
