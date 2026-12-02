# Image de l'API de l'assistant multi-agents
FROM python:3.12-slim

# Ne pas tourner en root (bonne pratique de sécurité)
RUN useradd --create-home appuser
WORKDIR /app

# 1. Les dépendances d'abord : cette couche reste en cache tant que requirements.txt ne change pas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2. Puis le code et les données
COPY assistant/ assistant/
COPY app/ app/
COPY donnees/ donnees/

USER appuser

# Ollama tourne EN DEHORS du conteneur (sur ta machine) : on lui indique son adresse
ENV OLLAMA_HOST=http://host.docker.internal:11434
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]