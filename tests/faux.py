"""Modèles et outils factices : pour tester la MÉCANIQUE sans Ollama."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel, GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool


class FauxModele(GenericFakeChatModel):
    """Un LLM factice qui lit ses réponses dans une liste, et accepte bind_tools."""
    def bind_tools(self, tools, **kwargs):
        return self


def demande_outil(nom: str, args: dict, id_: str) -> AIMessage:
    """Le message qu'un LLM renvoie quand il veut appeler un outil."""
    return AIMessage(content="", tool_calls=[{"name": nom, "args": args, "id": id_}])


@tool
def chercher_documents(question: str) -> str:
    """Cherche dans le guide interne (version factice)."""
    return "[conges.txt] Les salariés d'Altiva ont 25 jours de congés payés par an."


def faux_superviseur(*choix: str) -> FakeListChatModel:
    """Un superviseur qui répond les choix donnés, dans l'ordre."""
    return FakeListChatModel(responses=list(choix))
