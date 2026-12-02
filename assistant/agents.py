"""Étape 3 : le système multi-agents (un superviseur + un agent documents + un agent calcul)."""
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph

from assistant import config

CHOIX = ("documents", "calcul", "hors_sujet", "fin")

PROMPT_SUPERVISEUR = ChatPromptTemplate.from_messages([
    ("system",
     "Tu diriges l'assistant RH d'Altiva. Lis la conversation et choisis la prochaine étape.\n"
     "- documents : il faut une information du guide interne (télétravail, congés, repas, frais, matériel, stages, formation)\n"
     "- calcul : l'information est déjà trouvée et il reste un calcul à faire\n"
     "- hors_sujet : la question n'a rien à voir avec le travail chez Altiva (sport, cuisine, culture générale...)\n"
     "- fin : la dernière réponse répond complètement à la question\n"
     "Toute question sur les congés, le télétravail, les tickets restaurant, les repas, l'hôtel, les déplacements, "
     "les remboursements, le matériel ou la formation concerne Altiva : ce n'est PAS hors_sujet.\n"
     "En cas de doute, choisis documents.\n"
     "Règles : s'il n'y a encore AUCUNE réponse d'assistant, choisis documents (ou hors_sujet). "
     "Ne choisis calcul QUE si l'agent documents a déjà répondu et que la question demande un calcul "
     "(ce qui reste, un total sur plusieurs jours ou nuits) dont le résultat n'est pas encore donné.\n"
     "Réponds par UN SEUL mot parmi : documents, calcul, hors_sujet, fin."),
    MessagesPlaceholder("messages"),
])

CONSIGNE_DOCUMENTS = (
    "Tu es l'agent documentaire d'Altiva. Appelle chercher_documents pour trouver l'information, "
    "puis réponds en une ou deux phrases en citant la source entre crochets, par exemple [conges.txt]. "
    "Si l'outil renvoie AUCUN DOCUMENT PERTINENT, dis que l'information n'est pas dans le guide.")

CONSIGNE_CALCUL = (
    "Tu es l'agent de calcul. Extrais les nombres de la demande, appelle l'outil calculer, "
    "puis donne le résultat en une phrase.")


class Etat(MessagesState):
    suivant: str
    etapes: int
    agents: list          # la trajectoire : les agents appelés, dans l'ordre (pour l'évaluation)


def nettoyer_choix(texte: str) -> str:
    """Un petit modèle répond parfois « Réponse : documents. » : on retrouve le mot attendu."""
    texte = texte.strip().lower()
    for choix in CHOIX:
        if choix in texte:
            return choix
    return "fin"


def appeler_agent(agent, messages, secours: str) -> str:
    try:
        sortie = agent.invoke({"messages": messages}, {"recursion_limit": config.MAX_PAS_AGENT})
        return sortie["messages"][-1].content
    except GraphRecursionError:
        return secours


def construire_graphe(llm_superviseur, llm_agents, outils_documents, outils_calcul, checkpointer=None):
    """llm_* : les modèles (vrais ou factices) ; outils_* : les outils de chaque agent."""
    chaine_superviseur = PROMPT_SUPERVISEUR | llm_superviseur | StrOutputParser()
    agent_documents = create_agent(llm_agents, tools=outils_documents, system_prompt=CONSIGNE_DOCUMENTS)
    agent_calcul = create_agent(llm_agents, tools=outils_calcul, system_prompt=CONSIGNE_CALCUL)

    def superviseur(e: Etat):
        if e.get("etapes", 0) >= config.MAX_ETAPES:
            return {"suivant": "fin"}
        else:
            choix = nettoyer_choix(chaine_superviseur.invoke({"messages": e["messages"]}))
            if choix == "calcul" and e.get("etapes", 0) == 0:
                choix = "documents"
            return {"suivant": choix, "etapes": e.get("etapes", 0) + 1}

    def documents(e: Etat):
        texte = appeler_agent(agent_documents, e["messages"], "Je n'ai pas trouvé l'information dans le guide.")
        return {"messages": [AIMessage(content=texte, name="documents")],
                "agents": e.get("agents", []) + ["documents"]}

    def calcul(e: Etat):
        question = next((msg.content for msg in reversed(e["messages"]) if isinstance(msg, HumanMessage)), "")
        derniers_ai = [msg.content for msg in e["messages"] if isinstance(msg, AIMessage)][-2:]
        infos_trouvees = "\n".join(derniers_ai)
        demande = f"Question : {question}\nInformations déjà trouvées : {infos_trouvees}"
        texte = appeler_agent(agent_calcul, [("user", demande)], "Je n'ai pas réussi à faire le calcul.")
        return {"messages": [AIMessage(content=texte, name="calcul")],
                "agents": e.get("agents", []) + ["calcul"]}

    def hors_sujet(e: Etat):
        return {"messages": [AIMessage(content="Je ne réponds qu'aux questions sur Altiva.", name="refus")],
                "agents": e.get("agents", []) + ["hors_sujet"]}

    g = StateGraph(Etat)
    g.add_node("superviseur", superviseur)
    g.add_node("documents", documents)
    g.add_node("calcul", calcul)
    g.add_node("hors_sujet", hors_sujet)
    g.add_edge(START, "superviseur")
    g.add_conditional_edges(
        "superviseur",
        lambda e: e["suivant"],
        {"documents": "documents", "calcul": "calcul", "hors_sujet": "hors_sujet", "fin": END},
    )
    g.add_edge("documents", "superviseur")
    g.add_edge("calcul", "superviseur")
    g.add_edge("hors_sujet", END)

    return g.compile(checkpointer=checkpointer)


def poser(graphe, question: str, thread_id: str) -> dict:
    """Pose une question ; renvoie la réponse et les agents appelés pendant CE tour."""
    config_run = {"configurable": {"thread_id": thread_id}, "recursion_limit": 20}
    avant = graphe.get_state(config_run).values.get("agents", []) if graphe.checkpointer else []
    etat = graphe.invoke({"messages": [("user", question)], "etapes": 0}, config_run)
    return {"reponse": etat["messages"][-1].content, "agents": etat.get("agents", [])[len(avant):]}
