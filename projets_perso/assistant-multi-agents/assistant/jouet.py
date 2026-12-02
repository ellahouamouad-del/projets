"""Embeddings jouets (sans Ollama) : un sac de mots haché. Sert UNIQUEMENT aux tests et à la CI."""
import re
import zlib

from langchain_core.embeddings import Embeddings

DIM = 256


class EmbeddingsJouet(Embeddings):
    def _vecteur(self, texte: str) -> list[float]:
        v = [0.0] * DIM
        for mot in re.findall(r"\w+", texte.lower()):
            if len(mot) > 2:                       # ignore "le", "de", "à"...
                v[zlib.crc32(mot.encode()) % DIM] += 1.0
        return v + [0.01]                          # jamais de vecteur nul

    def embed_documents(self, textes):
        return [self._vecteur(t) for t in textes]

    def embed_query(self, texte):
        return self._vecteur(texte)
