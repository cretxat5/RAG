CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id      SERIAL PRIMARY KEY,
    titulo  TEXT NOT NULL,
    fuente  TEXT NOT NULL UNIQUE
);

-- La dimensión (768) debe coincidir con EMBED_DIM en .env
CREATE TABLE IF NOT EXISTS chunks (
    id           SERIAL PRIMARY KEY,
    document_id  INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parte        TEXT,
    capitulo     TEXT,
    chunk_index  INT NOT NULL,
    contenido    TEXT NOT NULL,
    n_chars      INT NOT NULL,
    embedding    vector(768) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- HNSW con distancia coseno (ver README para la justificación)
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
