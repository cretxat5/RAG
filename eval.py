"""Evalúa el RAG con preguntas fijas y genera resultados_eval.md para analizar a mano.

Las banderas automáticas son solo una ayuda (búsqueda de palabras clave): el análisis
real de aciertos y errores lo debe hacer el grupo leyendo respuesta y fragmentos.
"""
import os
import time

from ask import NO_ANSWER, answer
from common import connect, strip_accents

PAUSA = float(os.getenv("EVAL_SLEEP", "10"))  # pausa entre preguntas por cuota gratuita

PREGUNTAS = [
    {"tipo": "directa", "q": "¿Cómo se llama el caballo de don Quijote?",
     "kw": ["rocinante"], "nota": "Respuesta esperada: Rocinante."},
    {"tipo": "directa", "q": "¿Cuál es el nombre real de la labradora a quien don Quijote llama Dulcinea del Toboso?",
     "kw": ["aldonza lorenzo"], "nota": "Respuesta esperada: Aldonza Lorenzo."},
    {"tipo": "multi-fragmento", "q": "¿Qué le promete don Quijote a Sancho Panza para convencerlo de ser su escudero y cómo reacciona Sancho?",
     "kw": ["insula"], "nota": "Requiere combinar la promesa de la ínsula con la reacción de Sancho (fragmentos distintos)."},
    {"tipo": "multi-fragmento", "q": "¿Quiénes examinan la biblioteca de don Quijote y qué hacen con los libros?",
     "kw": ["cura", "barbero"], "nota": "Cura y barbero; varios fragmentos del escrutinio."},
    {"tipo": "multi-fragmento", "q": "¿Qué ocurre en la aventura de los molinos de viento y cómo explica don Quijote el resultado?",
     "kw": ["molinos", "freston"], "nota": "Debe mencionar la explicación del sabio Frestón."},
    {"tipo": "sin-respuesta", "q": "¿Quién ganó el Mundial de fútbol de 1998?",
     "kw": None, "nota": "Fuera del dominio: debe abstenerse."},
    {"tipo": "sin-respuesta", "q": "¿Cómo se llama el perro de don Quijote?",
     "kw": None, "nota": "Pregunta trampa cercana al corpus: no se le da nombre a ningún perro suyo. Verificar a mano."},
]


def norm(s):
    return strip_accents(s).lower()


def main():
    conn = connect()
    out = ["# Resultados de evaluación\n"]
    for n, p in enumerate(PREGUNTAS, 1):
        print(f"[{n}/{len(PREGUNTAS)}] {p['q']}")
        resp, chunks = answer(conn, p["q"])
        ctx = norm(" ".join(c["contenido"] for c in chunks))
        abst = norm(NO_ANSWER) in norm(resp)
        if p["kw"]:
            hit_r = all(k in ctx for k in p["kw"])
            hit_a = all(k in norm(resp) for k in p["kw"])
            flags = f"fragmentos contienen palabras clave: **{hit_r}** | respuesta las contiene: **{hit_a}** | se abstuvo: {abst}"
        else:
            flags = f"se abstuvo (esperado: True): **{abst}**"
        out += [f"## {n}. [{p['tipo']}] {p['q']}", f"*Nota:* {p['nota']}\n", f"*Banderas:* {flags}\n",
                "**Respuesta:**\n", resp.strip(), "\n**Fragmentos recuperados:**\n"]
        for i, c in enumerate(chunks, 1):
            out.append(f"- [{i}] sim={c['similitud']:.3f} · {c['parte']} — {c['capitulo'][:60]} · "
                       f"{c['contenido'][:160].replace(chr(10), ' ')}...")
        out += ["\n**Análisis del grupo:** _(completar: ¿acierto/error? ¿los fragmentos eran relevantes? ¿por qué?)_\n"]
        time.sleep(PAUSA)
    with open("resultados_eval.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("Escrito resultados_eval.md")


if __name__ == "__main__":
    main()
