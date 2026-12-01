"""Consulta el RAG:  python ask.py "¿Cómo se llama el caballo de don Quijote?" [-k 6] [--show-chunks]"""
import argparse
import os

from common import connect, embed, generate

TOP_K = int(os.getenv("TOP_K", "6"))
NO_ANSWER = "No encuentro la respuesta en los fragmentos recuperados."

SQL = """
SELECT c.id, d.titulo, c.parte, c.capitulo, c.chunk_index, c.contenido,
       1 - (c.embedding <=> %s) AS similitud          -- <=> = distancia coseno
FROM chunks c JOIN documents d ON d.id = c.document_id
ORDER BY c.embedding <=> %s                           -- usa el índice HNSW
LIMIT %s
"""


def retrieve(conn, question, k=TOP_K):
    qv = embed([question], "RETRIEVAL_QUERY")[0]
    cols = ["id", "documento", "parte", "capitulo", "chunk_index", "contenido", "similitud"]
    return [dict(zip(cols, r)) for r in conn.execute(SQL, (qv, qv, k)).fetchall()]


def build_prompt(question, chunks):
    ctx = "\n\n".join(
        f"[{i}] ({c['parte']} — {c['capitulo']})\n{c['contenido']}" for i, c in enumerate(chunks, 1)
    )
    return f"""Eres un asistente que responde preguntas sobre la novela "Don Quijote de la Mancha".
Responde usando EXCLUSIVAMENTE los fragmentos numerados del CONTEXTO. No uses conocimiento externo.

REGLAS:
1. Cada afirmación debe citar el fragmento que la respalda con su número, por ejemplo [2] o [1][4].
2. Si los fragmentos no contienen la información para responder, responde exactamente:
   "{NO_ANSWER}" y, si ayuda, indica en una frase qué tratan los fragmentos recuperados.
3. Si el contexto responde solo una parte de la pregunta, responde esa parte y di qué falta.
4. No inventes nombres, hechos ni citas textuales. Responde en español, de forma concisa.

CONTEXTO:
{ctx}

PREGUNTA: {question}

RESPUESTA:"""


def answer(conn, question, k=TOP_K):
    chunks = retrieve(conn, question, k)
    return generate(build_prompt(question, chunks)), chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pregunta")
    ap.add_argument("-k", type=int, default=TOP_K)
    ap.add_argument("--show-chunks", action="store_true")
    a = ap.parse_args()

    conn = connect()
    resp, chunks = answer(conn, a.pregunta, a.k)
    print("\n" + resp + "\n\nFuentes:")
    for i, c in enumerate(chunks, 1):
        print(f"  [{i}] {c['parte']} — {c['capitulo'][:70]} (sim={c['similitud']:.3f}, chunk {c['chunk_index']})")
        if a.show_chunks:
            print("      " + c["contenido"][:300].replace("\n", " ") + "...")


if __name__ == "__main__":
    main()
