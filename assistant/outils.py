"""Étape 2 : les outils des deux agents."""
import re

from langchain_core.tools import tool

from assistant.index import chercher, construire_index


def creer_outils_documents(base=None) -> list:
    """Les outils de l'agent documents. La base est construite une seule fois."""
    base = base if base is not None else construire_index()

    @tool
    def chercher_documents(question: str) -> str:
        """Cherche les passages les plus proches de la question dans les documents indexés."""
        return chercher(base, question)
    return [chercher_documents]


@tool
def calculer(expression: str) -> str:
    """Calcule une expression arithmétique simple, par exemple '25 - 7' ou '9 * 20'."""
    if not re.fullmatch(r"[\d\s+\-*/().,]+", expression):
        return "refusée"
    return str(round(eval(expression.replace(",", ".")), 2))


def creer_outils_calcul() -> list:
    return [calculer]
