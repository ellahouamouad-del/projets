# Assistant multi-agents Altiva

Un assistant RH multi-agents qui tourne **entièrement en local** avec un petit modèle (Llama 3.2 via Ollama).
Altiva est une entreprise **fictive** ; ses documents sont dans `donnees/`.

## Architecture

```
POST /ask (FastAPI)
   └── superviseur (LangGraph) ── choisit : documents | calcul | hors_sujet | fin
          ├── agent documents (create_agent + outil chercher_documents) ──► recherche dans le guide
          ├── agent calcul    (create_agent + outil calculer)
          └── refus (hors sujet)
   après chaque agent, on revient au superviseur (ex. : documents puis calcul)
```

- **Multi-agents** : un superviseur qui enchaîne des agents spécialisés, avec un garde-fou contre les boucles.
- **RAG** : recherche dans le guide interne, avec citation de la source et refus sous un seuil.
- **Mémoire** : un checkpointer et un `thread_id` par conversation.
- **LLMOps** : tests avec modèles factices, CI GitHub, évaluation sur un jeu de test, résultats enregistrés avec la version du modèle et des prompts, traces dans les logs.

## Lancer

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2 && ollama pull llama3.2:1b && ollama pull nomic-embed-text

uvicorn app.main:app --reload
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "J ai pris 7 jours de congés, combien m en reste-t-il ?", "thread_id": "mouad"}'
```

## Tester et évaluer

```bash
MODE_FAUX=1 pytest -q                                  # la mécanique, sans Ollama (c'est aussi ce que fait la CI)
python -m evaluation.evaluer                           # la qualité, avec le vrai modèle
MODELE_CHAT=llama3.2:1b python -m evaluation.evaluer   # le même jeu de test avec le 1B
```

## Résultats

| Modèle | Bon chemin | Réponses justes | Refus corrects | Durée moyenne |
|---|---|---|---|---|
| llama3.2 (3B) | 73 % | 67 % | 100 % | 11,1 s |
| llama3.2:1b | 27 % | 11 % | 0 % | 12,4 s |
