"""Utilidades compartidas: conexión a PostgreSQL, embeddings y generación con Gemini."""
import os
import random
import time
import unicodedata

import numpy as np
import psycopg
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pgvector.psycopg import register_vector

load_dotenv()

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEN_MODEL = os.getenv("GEMINI_GEN_MODEL", "gemini-2.5-flash")
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

_client = None


def client():
    global _client
    if _client is None:
        key = os.getenv("GEMINI_API_KEY")
        if not key or key.startswith("pon_aqui"):
            raise SystemExit("Falta GEMINI_API_KEY en el archivo .env")
        _client = genai.Client(api_key=key)
    return _client


def connect():
    conn = psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        port=os.getenv("POSTGRES_PORT", "5432"),
        user=os.getenv("POSTGRES_USER", "rag"),
        password=os.getenv("POSTGRES_PASSWORD", "rag"),
        dbname=os.getenv("POSTGRES_DB", "quijote"),
        autocommit=True,
    )
    register_vector(conn)  # permite enviar/recibir np.ndarray como tipo vector
    # Más candidatos explorados por el índice HNSW => mejor recall (default: 40)
    conn.execute("SET hnsw.ef_search = 100")
    return conn


def with_retry(fn, max_tries=6, base_wait=5):
    """Reintenta con espera exponencial ante 429 (cuota) y errores 5xx transitorios."""
    for i in range(max_tries):
        try:
            return fn()
        except genai_errors.APIError as e:
            code = getattr(e, "code", None)
            if code == 429 and "PerDay" in str(e):
                raise SystemExit("Cuota DIARIA agotada. El progreso ya está guardado; "
                                 "vuelve a ejecutar python ingest.py con otra clave o cuando se reinicie.")
            if code in (429, 500, 503) and i < max_tries - 1:
                wait = base_wait * 2 ** i + random.uniform(0, 1)
                print(f"  [Gemini {code}] reintento {i + 1}/{max_tries - 1} en {wait:.0f}s")
                time.sleep(wait)
            else:
                raise


def embed(texts, task_type):
    """Devuelve un array (n, EMBED_DIM) de vectores normalizados (norma 1).

    task_type: RETRIEVAL_DOCUMENT para fragmentos, RETRIEVAL_QUERY para preguntas.
    Con dimensiones reducidas (<3072) Gemini no garantiza vectores unitarios,
    por eso normalizamos aquí: así coseno == producto interno.
    """
    def call():
        r = client().models.embed_content(
            model=EMBED_MODEL,
            contents=texts,
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=EMBED_DIM),
        )
        return np.array([e.values for e in r.embeddings], dtype=np.float32)

    vecs = with_retry(call)
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def generate(prompt):
    def call():
        r = client().models.generate_content(
            model=GEN_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.2),
        )
        return r.text or ""

    return with_retry(call)


def strip_accents(s):
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn")
