"""Descarga, limpia, fragmenta y vectoriza Don Quijote; guarda todo en PostgreSQL.

Uso:
    python ingest.py --inspect   # solo muestra cómo se detectaron capítulos y chunks
    python ingest.py             # ingesta completa (reanudable si se corta por cuota)
"""
import argparse
import os
import re
import time
import urllib.request
from pathlib import Path

from common import connect, embed

URLS = [
    "https://www.gutenberg.org/ebooks/2000.txt.utf-8",
    "https://www.gutenberg.org/cache/epub/2000/pg2000.txt",
    "https://www.gutenberg.org/files/2000/2000-0.txt",
]
LOCAL = Path("data/quijote.txt")
TITULO = "El ingenioso hidalgo don Quijote de la Mancha"
FUENTE = "Proyecto Gutenberg #2000"

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
BATCH = int(os.getenv("EMBED_BATCH", "32"))
SLEEP = float(os.getenv("EMBED_SLEEP", "8"))
MIN_BODY = 300  # capítulos con menos texto son entradas del índice, no contenido


def read_local():
    """Lee data/quijote.txt probando varias codificaciones."""
    raw = LOCAL.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def download():
    if LOCAL.exists():
        return read_local()
    LOCAL.parent.mkdir(exist_ok=True)
    last = None
    for url in URLS:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rag-quijote/1.0"})
            LOCAL.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            return read_local()
        except Exception as e:  # noqa: BLE001
            last = e
    raise SystemExit(f"No se pudo descargar el texto: {last}")


def clean(raw):
    """Quita la licencia/encabezado y el pie de Gutenberg (formato antiguo y moderno)."""
    raw = raw.replace("\r\n", "\n")
    # Inicio: marcador moderno o fin de la "Small Print" del etext antiguo (#2000 de 1999)
    m = re.search(r"\*\*\* ?START OF [^\n]*\*\*\*", raw) or re.search(r"\*END\*THE SMALL PRINT[^\n]*\n", raw)
    if m:
        raw = raw[m.end():]
    # Fin: marcador moderno o "End of Project Gutenberg Etext"
    m = re.search(r"\*\*\* ?END OF [^\n]*\*\*\*", raw) or re.search(r"^End of (the )?Project Gutenberg", raw, re.M | re.I)
    if m:
        raw = raw[:m.start()]
    return raw.strip()


# "Cap tulo" (sin tilde) en el etext antiguo; "Capítulo" en versiones modernas. Cuerpo del libro: 52 + 74 capítulos.
RE_CAP = re.compile(r"^Cap.{0,2}tulo\s+([Pp]rimero|[IVXLC]+)\b")
RE_PARTE = re.compile(r"^(Primera|Segunda|Tercera|Cuarta) parte del ingenioso (hidalgo|caballero)\b", re.I)


def sections(text):
    """Divide en secciones (parte, capítulo, texto).

    OJO: la edición de 1605 se subdivide en 4 "partes" internas ("... del ingenioso hidalgo");
    todas pertenecen al Quijote de 1605 (Primera parte, caps. 1-52). La Segunda parte (1615)
    empieza en "Segunda parte del ingenioso CABALLERO".
    """
    paras = [re.sub(r"\s*\n\s*", " ", p).strip() for p in re.split(r"\n\s*\n", text)]
    paras = [p for p in paras if p]

    out, parte, cap, body, expect_title = [], "Preliminares", "Preliminares", [], False

    def flush():
        if body:
            out.append({"parte": parte, "capitulo": cap, "texto": "\n".join(body)})

    for p in paras:
        mp = RE_PARTE.match(p) if len(p) < 250 else None
        if mp:
            es_segunda = mp.group(2).lower() == "caballero"
            nueva = "Segunda parte" if es_segunda else "Primera parte"
            if nueva != parte:  # las subdivisiones internas de 1605 no cambian la parte
                flush(); body = []
                parte, cap = nueva, f"Preliminares ({nueva.lower()})"
            expect_title = False
        elif RE_CAP.match(p) and len(p) < 250:
            flush(); body = []
            cap = p[:200]
            expect_title = len(p) < 40  # encabezado sin título: el título viene en el párrafo siguiente
        elif expect_title and len(p) < 250:
            cap = f"{cap}. {p}"[:200]
            expect_title = False
        else:
            expect_title = False
            body.append(p)
    flush()
    return [s for s in out if len(s["texto"]) >= MIN_BODY]


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Fragmenta por oraciones hasta ~size caracteres, repitiendo ~overlap al inicio del siguiente."""
    units = [u for u in re.split(r"(?<=[\.\!\?»])\s+", text.replace("\n", " ")) if u]
    # Oraciones/versos larguísimos sin puntuación: se parten por palabras para no pasar de ~1.5*size
    split_units = []
    for u in units:
        while len(u) > size * 1.5:
            cut = u.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            split_units.append(u[:cut])
            u = u[cut:].lstrip()
        split_units.append(u)
    units = split_units
    chunks, cur, cur_len = [], [], 0
    for u in units:
        if cur and cur_len + len(u) + 1 > size:
            chunks.append(" ".join(cur))
            tail, l = [], 0
            for s in reversed(cur):
                if l + len(s) > overlap:
                    break
                tail.insert(0, s)
                l += len(s) + 1
            cur, cur_len = tail, l
        cur.append(u)
        cur_len += len(u) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks():
    secs = sections(clean(download()))
    rows, idx = [], 0
    for s in secs:
        for c in chunk_text(s["texto"]):
            rows.append({"idx": idx, "parte": s["parte"], "capitulo": s["capitulo"], "texto": c})
            idx += 1
    return secs, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inspect", action="store_true")
    args = ap.parse_args()

    secs, rows = build_chunks()
    sizes = [len(r["texto"]) for r in rows]
    print(f"Secciones (capítulos) detectadas: {len(secs)}  (esperado ~126 + preliminares)")
    print(f"Chunks: {len(rows)} | tamaño medio {sum(sizes)//len(sizes)} | min {min(sizes)} | max {max(sizes)}")
    if args.inspect:
        for s in secs[:5] + secs[-3:]:
            print("-", s["parte"], "|", s["capitulo"][:90])
        print("\nEjemplo de chunk:\n", rows[len(rows)//2]["texto"][:600])
        return

    conn = connect()
    doc_id = conn.execute(
        """INSERT INTO documents (titulo, fuente) VALUES (%s, %s)
           ON CONFLICT (fuente) DO UPDATE SET titulo = EXCLUDED.titulo RETURNING id""",
        (TITULO, FUENTE),
    ).fetchone()[0]
    done = {r[0] for r in conn.execute("SELECT chunk_index FROM chunks WHERE document_id=%s", (doc_id,))}
    pending = [r for r in rows if r["idx"] not in done]
    print(f"Ya almacenados: {len(done)} | pendientes: {len(pending)}")

    for i in range(0, len(pending), BATCH):
        batch = pending[i:i + BATCH]
        vecs = embed([b["texto"] for b in batch], "RETRIEVAL_DOCUMENT")
        with conn.transaction():
            for b, v in zip(batch, vecs):
                conn.execute(
                    """INSERT INTO chunks (document_id, parte, capitulo, chunk_index, contenido, n_chars, embedding)
                       VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                    (doc_id, b["parte"], b["capitulo"], b["idx"], b["texto"], len(b["texto"]), v),
                )
        print(f"  {min(i + BATCH, len(pending))}/{len(pending)} chunks guardados")
        time.sleep(SLEEP)  # respeta la cuota por minuto de la capa gratuita

    conn.execute("ANALYZE chunks")
    print("Listo.")


if __name__ == "__main__":
    main()
