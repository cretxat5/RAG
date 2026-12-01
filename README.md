# RAG sobre *Don Quijote de la Mancha* (PostgreSQL + pgvector + Gemini)

## Arquitectura
```
Gutenberg .txt → limpieza → capítulos → chunks (1000 c / 150 solape)
   → Gemini embeddings (768 d, normalizados) → PostgreSQL (tabla chunks + metadatos, índice HNSW)
Pregunta → embedding (RETRIEVAL_QUERY) → top-k por distancia coseno → prompt con fragmentos → Gemini → respuesta con citas [n]
```

## Puesta en marcha
```bash
cp .env.example .env            # y pon tu GEMINI_API_KEY
docker compose up -d            # PostgreSQL + pgvector (init.sql crea tablas e índice)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python ingest.py --inspect      # verifica capítulos y chunks ANTES de gastar cuota
python ingest.py                # ingesta (reanudable si la cuota corta el proceso)
python ask.py "¿Cómo se llama el caballo de don Quijote?" --show-chunks
python eval.py                  # genera resultados_eval.md
```

## Decisiones de diseño (para sustentar)

**Limpieza.** Se elimina la licencia de Gutenberg (marcadores `*** START/END OF ***`), se unen las líneas partidas a 70 columnas dentro de cada párrafo y se descartan las "secciones" con menos de 300 caracteres (son entradas del índice, no contenido).

**Metadatos.** El libro no tiene artículos, así que el equivalente natural es *parte + capítulo*. Se detectan por encabezado y se guardan en cada chunk para poder citar.

**Chunking: 1000 caracteres (~250 tokens), solape 150 (15 %).**
- Narrativa: un episodio (p. ej. los molinos) cabe en 2–4 chunks; fragmentos pequeños dan embeddings más enfocados que uno de varias páginas, que "promedia" varios temas.
- Más pequeños (<400) pierden contexto (quién habla, a quién); más grandes (>2000) diluyen el vector y gastan contexto del LLM (k=6 → ~6000 caracteres).
- El corte es por oraciones, no por caracteres, para no partir frases; el solape evita perder información justo en la frontera entre dos chunks y conserva el hilo del diálogo.
- Ambos valores son variables de `.env`: se pueden comparar (p. ej. 600/100 vs 1000/150 vs 1600/250) con `eval.py`.

**Embeddings.** `gemini-embedding-001` a 768 dimensiones (reducción Matryoshka: menos almacenamiento e índice más rápido con poca pérdida). Documentos con `task_type=RETRIEVAL_DOCUMENT` y preguntas con `RETRIEVAL_QUERY`, porque el modelo está entrenado para esa asimetría. Al usar dimensiones reducidas los vectores no vienen normalizados, así que se normalizan en `common.embed`.

**Métrica: coseno.** Mide el ángulo entre vectores e ignora la magnitud, que es la comparación semántica habitual en texto. Como los vectores están normalizados, coseno e producto interno dan el mismo ranking; se usa el operador `<=>` por claridad (`similitud = 1 − distancia`). L2 también daría el mismo orden con vectores unitarios, pero coseno es más interpretable (valores 0–1).

**Índice: HNSW (`vector_cosine_ops`, m=16, ef_construction=64, `ef_search=100`).** Con ~3000 chunks una búsqueda exacta (sin índice) también sería instantánea y daría recall 100 %; se eligió HNSW porque (a) es el que escala si crece el corpus, (b) a diferencia de IVFFlat no necesita datos previos para entrenar centroides (se puede crear sobre tabla vacía y reanudar la ingesta) y (c) tiene mejor relación recall/velocidad. Coste: es aproximado; se compensa subiendo `ef_search`. Para verificar recall, comparar contra la consulta exacta con `SET enable_indexscan = off`.

**Prompt anti-alucinación.** Instrucciones explícitas: usar solo el contexto, citar `[n]` por afirmación, y responder con una frase fija (`No encuentro la respuesta en los fragmentos recuperados.`) si no hay evidencia; temperatura 0.2. Esa frase fija permite medir la abstención automáticamente en `eval.py`.

**Límites de la capa gratuita.** Embeddings por lotes (`EMBED_BATCH`) con pausa (`EMBED_SLEEP`), reintentos con espera exponencial ante 429/5xx (`common.with_retry`) y la ingesta es **reanudable** (omite los `chunk_index` ya guardados). Revisa en Google AI Studio las cuotas y los nombres de modelo vigentes y ajusta el `.env`.

**Seguridad y privacidad.** La API key vive solo en `.env` (ignorado por git; se entrega `.env.example`). En la capa gratuita de Gemini, Google puede usar los datos enviados para mejorar sus servicios (**verificar los términos vigentes**): por eso solo se envía un texto de dominio público.

## Evaluación
`eval.py` ejecuta 7 preguntas: 2 directas, 3 que combinan fragmentos y 2 sin respuesta en el corpus (una fuera de dominio y una "trampa" cercana). Genera `resultados_eval.md` con respuesta, fragmentos (similitud, capítulo) y banderas automáticas por palabras clave. **Las banderas son una ayuda, no la evaluación**: el grupo debe leer cada caso y completar el análisis. Puntos a revisar:
- ¿Los fragmentos recuperados contienen realmente la evidencia? (calidad de recuperación, separada de la calidad de la respuesta)
- En las multi-fragmento, ¿se recuperaron todas las piezas necesarias o solo una? ¿Ayudaría subir `TOP_K`?
- En las sin respuesta, ¿se abstuvo? ¿Qué similitud tenían los fragmentos "más parecidos"? (útil para proponer un umbral mínimo)
- Errores típicos esperables en novela: preguntas con pronombres/alias ("el Caballero de la Triste Figura"), episodios repartidos en muchos chunks, y el español del siglo XVII frente a preguntas en español moderno.
- Experimento sugerido: repetir con otro tamaño de chunk y comparar.

## Mejoras posibles
Umbral mínimo de similitud, búsqueda híbrida (BM25 + vectores), reranking, expansión de la pregunta con alias de personajes.
