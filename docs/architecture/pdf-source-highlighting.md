# PDF Source Highlighting — Architecture senior

> Document d'architecture pour une fonctionnalité « PDF Source Highlighting » de classe production
> (style NotebookLM / ChatPDF / Humata) à intégrer dans le pipeline RAG existant de SurfSense.
>
> **Statut** : Spécification d'architecture (non implémentée).
> **Public visé** : staff engineers / tech leads / SREs.
> **Stack cible** : Python 3.12 · FastAPI · PyMuPDF · PaddleOCR · Qdrant/pgvector · Celery/Redis ·
> Next.js 15 / React 19 · PDF.js · S3-compatible storage.

---

## Sommaire

1. [Objectif fonctionnel et UX cible](#1-objectif-fonctionnel-et-ux-cible)
2. [Vue d'ensemble de l'architecture](#2-vue-densemble-de-larchitecture)
3. [Modèle de données et metadata](#3-modèle-de-données-et-metadata)
4. [Pipeline d'ingestion détaillé](#4-pipeline-dingestion-détaillé)
5. [Extraction des coordonnées avec PyMuPDF](#5-extraction-des-coordonnées-avec-pymupdf)
6. [Chunking phrase-aware avec ancres positionnelles](#6-chunking-phrase-aware-avec-ancres-positionnelles)
7. [OCR fallback pour PDFs scannés](#7-ocr-fallback-pour-pdfs-scannés)
8. [Stockage vectoriel et indexation](#8-stockage-vectoriel-et-indexation)
9. [Pipeline de retrieval et reranking](#9-pipeline-de-retrieval-et-reranking)
10. [Phrase alignment & calcul des rectangles de highlight](#10-phrase-alignment--calcul-des-rectangles-de-highlight)
11. [Génération du PDF surligné (deux stratégies)](#11-génération-du-pdf-surligné-deux-stratégies)
12. [API FastAPI — contrats et exemples](#12-api-fastapi--contrats-et-exemples)
13. [Frontend Next.js / PDF.js — viewer et overlay](#13-frontend-nextjs--pdfjs--viewer-et-overlay)
14. [UX NotebookLM-style — interactions détaillées](#14-ux-notebooklm-style--interactions-détaillées)
15. [Architecture production scalable](#15-architecture-production-scalable)
16. [Performance & optimisations](#16-performance--optimisations)
17. [Sécurité, multi-tenant et conformité](#17-sécurité-multi-tenant-et-conformité)
18. [Comparaison technologique](#18-comparaison-technologique)
19. [Erreurs fréquentes à éviter](#19-erreurs-fréquentes-à-éviter)
20. [Roadmap d'implémentation dans SurfSense](#20-roadmap-dimplémentation-dans-surfsense)

---

## 1. Objectif fonctionnel et UX cible

### 1.1 Le problème actuel

Le pipeline RAG de SurfSense (cf. `surfsense_backend/app/etl_pipeline/` et
`surfsense_backend/app/indexing_pipeline/document_chunker.py`) transforme aujourd'hui un
PDF en **markdown texte** via Docling / Azure DI / LlamaCloud / Unstructured, puis le découpe en
chunks avec un chunker token-based. La citation renvoyée à l'utilisateur est un **fragment de
texte** déconnecté de sa page d'origine, de sa mise en page, de ses tableaux et de ses images.

### 1.2 Le contrat UX à atteindre

```
[Réponse IA dans le chat]
   "D'après le rapport annuel¹, le chiffre d'affaires a progressé de 23 %…"
                              ▲ click
                              │
                              ▼
[PDF Viewer panel s'ouvre à côté du chat]
   ┌─────────────────────────────────────────┐
   │  rapport-annuel-2024.pdf · page 47/183  │
   ├─────────────────────────────────────────┤
   │                                         │
   │   2.3 Performance financière            │
   │                                         │
   │   ┃ Le chiffre d'affaires consolidé a   │ ← rectangle jaune semi-transparent
   │   ┃ progressé de 23 % en 2024, porté    │   (highlight rendu en overlay)
   │   ┃ par la division Cloud.              │
   │                                         │
   │   ▼ citation 2/3                        │
   └─────────────────────────────────────────┘
```

Acceptance criteria, dérivés du brief :

| # | Critère | Mesurable |
|---|---|---|
| AC1 | PDF original reste intact (pas de réécriture côté serveur) | hash du fichier inchangé |
| AC2 | Auto-scroll vers la page de citation | < 200 ms après click |
| AC3 | Zoom automatique sur le rectangle de citation | bbox centrée, fitWidth ≤ 1.5× |
| AC4 | Highlight phrase-level (pas juste chunk-level) | rectangle = enveloppe des spans de la phrase |
| AC5 | Plusieurs citations sur une même page rendues simultanément | ≥ 5 rectangles concurrents |
| AC6 | Fonctionne sur PDFs scannés via OCR | recall ≥ 90 % vs PDF natif |
| AC7 | Latence P95 « click → highlight visible » | ≤ 1 s sur PDFs ≤ 300 pages |
| AC8 | Compatible PDFs ≥ 500 pages | chargement progressif par page |
| AC9 | Tableaux et images conservés | rendu natif PDF.js |
| AC10 | Multi-document / multi-search-space | isolation par `search_space_id` |

---

## 2. Vue d'ensemble de l'architecture

### 2.1 Diagramme général

```
                    ┌──────────────────────────────────────────────────┐
                    │                  CLIENT (Next.js)                │
                    │                                                  │
                    │  ┌──────────┐  click citation  ┌──────────────┐  │
                    │  │  Chat UI │ ───────────────▶ │ PDF Viewer   │  │
                    │  └──────────┘                  │  (PDF.js)    │  │
                    │       ▲                        │  + Overlay   │  │
                    │       │ stream                 │   Layer      │  │
                    │       │                        └──────┬───────┘  │
                    └───────┼───────────────────────────────┼──────────┘
                            │                               │
                  /chat (SSE/WS)                  /pdf/{id}/highlights
                            │                               │
                    ┌───────┴───────────────────────────────┴──────────┐
                    │                  FASTAPI GATEWAY                 │
                    │  ┌────────────┐  ┌────────────┐  ┌────────────┐  │
                    │  │ chat route │  │ pdf route  │  │ source     │  │
                    │  │ (RAG)      │  │ + range    │  │ resolver   │  │
                    │  └────┬───────┘  └─────┬──────┘  └──────┬─────┘  │
                    └───────┼────────────────┼────────────────┼────────┘
                            │                │                │
              ┌─────────────┼────────────────┼────────────────┘
              │             │                │
              ▼             ▼                ▼
       ┌──────────┐  ┌──────────────┐  ┌─────────────────────┐
       │ Vector   │  │ Object       │  │ Postgres            │
       │ DB       │  │ Storage (S3) │  │ documents/chunks    │
       │ (Qdrant  │  │ raw PDFs +   │  │ spans/pages         │
       │ /pgvec)  │  │ thumbnails   │  │ + metadata JSONB    │
       └──────────┘  └──────────────┘  └─────────────────────┘
                            ▲
                            │
                    ┌───────┴────────────────────┐
                    │     CELERY WORKERS         │
                    │  ┌──────────────────────┐  │
                    │  │ ingest_pdf_task      │  │
                    │  │  ├─ download         │  │
                    │  │  ├─ extract spans    │  │ ── PyMuPDF
                    │  │  ├─ OCR fallback     │  │ ── PaddleOCR
                    │  │  ├─ build chunks     │  │
                    │  │  ├─ embed            │  │
                    │  │  ├─ index            │  │
                    │  │  └─ render thumbs    │  │
                    │  └──────────────────────┘  │
                    └────────────────────────────┘
```

### 2.2 Décomposition logique en couches

| Couche | Responsabilité | Composant SurfSense actuel |
|---|---|---|
| **Storage** | Stocker PDF binaire + miniatures + index lateral | nouveau bucket S3 + `documents.original_file_url` |
| **Parsing** | Extraire texte + coordonnées + pages | nouveau `parsers/pymupdf_native.py` |
| **OCR** | Re-extraire les PDFs scannés | nouveau `parsers/ocr_paddle.py` |
| **Chunking** | Découpe phrase-aware avec ancres | enrichir `document_chunker.py` |
| **Embedding** | Vectorisation des chunks | existant (`document_embedder.py`) |
| **Indexing** | Persister `Chunk` + nouveau `Span` | étendre `document_persistence.py` |
| **Retrieval** | Hybrid search + reranking | étendre `retriever/chunks_hybrid_search.py` |
| **Citation resolver** | Mapper chunk → page → rectangles phrase | nouveau service `citation_resolver.py` |
| **PDF viewer** | Render PDF + overlay highlights | nouveau composant Next.js `<PdfHighlightViewer>` |

### 2.3 Principe clé : **« coordinates as first-class metadata »**

Toute la fonctionnalité repose sur l'idée que **les coordonnées géométriques d'un texte dans le
PDF original sont une propriété métier à conserver tout au long du pipeline**, pas une donnée
jetée après l'extraction. Concrètement :

- chaque mot extrait du PDF garde sa `bbox` et son `page_number`,
- chaque chunk RAG stocke un range d'offsets qui pointe vers les mots couverts,
- chaque réponse IA citée embarque dans son outil/payload un `chunk_id`,
- au moment du clic, on remonte `chunk_id → mots → bboxes → rectangles fusionnés → overlay`.

C'est ce qui distingue cette implémentation d'une approche naïve où l'on perd la géométrie dès
l'extraction markdown.

---

## 3. Modèle de données et metadata

### 3.1 Nouvelles tables (extension du schéma existant)

Le schéma actuel (cf. `surfsense_backend/app/db.py`) expose `documents` et `chunks` sans
informations de page ni de bbox. Nous proposons quatre extensions :

```sql
-- 1) Stockage du PDF natif sur S3
ALTER TABLE documents
  ADD COLUMN original_file_url      TEXT,
  ADD COLUMN original_file_sha256   CHAR(64),
  ADD COLUMN original_file_mime     TEXT,
  ADD COLUMN page_count             INTEGER,
  ADD COLUMN is_scanned             BOOLEAN DEFAULT FALSE,
  ADD COLUMN extractor              TEXT,           -- 'pymupdf' | 'paddle_ocr' | 'docling_v2'
  ADD COLUMN extractor_version      TEXT;

CREATE INDEX idx_documents_sha256 ON documents (original_file_sha256);

-- 2) Une ligne par page du PDF avec dimensions et thumbnail
CREATE TABLE document_pages (
  id              BIGSERIAL PRIMARY KEY,
  document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page_number     INTEGER NOT NULL,
  width_pt        DOUBLE PRECISION NOT NULL,     -- largeur en points PDF (1pt = 1/72")
  height_pt       DOUBLE PRECISION NOT NULL,
  rotation        INTEGER NOT NULL DEFAULT 0,    -- 0 / 90 / 180 / 270
  thumbnail_url   TEXT,
  ocr_applied     BOOLEAN NOT NULL DEFAULT FALSE,
  text_density    DOUBLE PRECISION,              -- mots/cm² (sert au gating OCR)
  UNIQUE (document_id, page_number)
);

-- 3) Spans : la plus petite unité géolocalisée. ≈ mot OCR ou word PyMuPDF.
CREATE TABLE document_spans (
  id              BIGSERIAL PRIMARY KEY,
  document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  page_number     INTEGER NOT NULL,
  word_index      INTEGER NOT NULL,              -- ordre de lecture sur la page
  text            TEXT NOT NULL,
  -- bbox normalisée [0,1] pour résister aux zooms / rotations de viewer
  bbox_x0         DOUBLE PRECISION NOT NULL,
  bbox_y0         DOUBLE PRECISION NOT NULL,
  bbox_x1         DOUBLE PRECISION NOT NULL,
  bbox_y1         DOUBLE PRECISION NOT NULL,
  line_id         INTEGER,                       -- regroupement ligne logique
  block_id        INTEGER,                       -- regroupement paragraphe
  confidence      REAL,                          -- 1.0 sur PyMuPDF natif, OCR score sinon
  -- offset global dans le markdown reconstitué (pour mapper vers chunks.text)
  doc_text_start  INTEGER NOT NULL,
  doc_text_end    INTEGER NOT NULL
);
CREATE INDEX idx_spans_doc_page ON document_spans (document_id, page_number);
CREATE INDEX idx_spans_doc_offset ON document_spans (document_id, doc_text_start, doc_text_end);

-- 4) Liaison chunk → spans (range d'offsets dans la table spans)
ALTER TABLE chunks
  ADD COLUMN doc_text_start INTEGER,             -- inclusif
  ADD COLUMN doc_text_end   INTEGER,             -- exclusif
  ADD COLUMN page_start     INTEGER,
  ADD COLUMN page_end       INTEGER,
  ADD COLUMN coverage_bbox  JSONB;               -- {page: bbox} pour pré-rendu rapide

CREATE INDEX idx_chunks_offset ON chunks (document_id, doc_text_start);
```

### 3.2 Structure JSON enrichie côté `Chunk.metadata`

```json
{
  "schema_version": "1",
  "document_id": 84211,
  "source_file": {
    "url": "s3://surfsense-prod/docs/84211/original.pdf",
    "sha256": "d41d8cd98f00b204e9800998ecf8427e...",
    "mime": "application/pdf",
    "page_count": 183
  },
  "chunk": {
    "id": 19342,
    "text": "Le chiffre d'affaires consolidé a progressé de 23 % en 2024…",
    "tokens": 184,
    "doc_text_start": 482301,
    "doc_text_end": 483022,
    "page_start": 47,
    "page_end": 47,
    "section_path": ["2 Résultats", "2.3 Performance financière"]
  },
  "anchors": {
    "page_47": {
      "phrases": [
        {
          "text": "progressé de 23 % en 2024",
          "span_ids": [201845, 201846, 201847, 201848, 201849, 201850],
          "merged_bbox": [0.108, 0.612, 0.704, 0.638]
        }
      ]
    }
  },
  "provenance": {
    "extractor": "pymupdf",
    "extractor_version": "1.24.10",
    "ocr_applied": false,
    "indexed_at": "2026-05-25T14:02:11Z"
  }
}
```

Toutes les bboxes sont **normalisées sur [0,1]** par division par `width_pt` / `height_pt` afin
de rester indépendantes du DPI utilisé côté viewer.

### 3.3 Pourquoi un span = un mot ?

Trois options ont été considérées :

| Granularité | Pour | Contre |
|---|---|---|
| Caractère | précision parfaite | volume 5–10× spans, coût stockage et requête |
| **Mot** (choisi) | aligne avec PyMuPDF `page.get_text("words")` ; pratique pour fuzzy match | il faut regrouper en lignes |
| Ligne | léger | impossible de surligner une partie de ligne |

Le mot est le meilleur compromis volume / précision. Sur un PDF de 200 pages denses on aboutit
typiquement à ~150 k spans, soit ~30 Mo en table — acceptable.

---

## 4. Pipeline d'ingestion détaillé

### 4.1 Diagramme de séquence

```
User                FastAPI            Celery worker          PyMuPDF        Postgres       S3       Vector DB
 │ upload pdf  ─▶    │
 │                   │  put_object ────────────────────────────────────────────────────▶
 │                   │  insert document(status=processing) ──▶
 │                   │  enqueue ingest_pdf(doc_id) ─▶
 │ 202 Accepted ◀──  │
 │                                       │
 │                                       │ fetch_pdf ◀──────────────────────────────────
 │                                       │ open(pdf)             ─▶
 │                                       │ for each page: extract words, lines, blocks ◀─
 │                                       │ text_density check
 │                                       │ if scanned: run PaddleOCR per page
 │                                       │ build_spans ─▶ insert document_spans ─▶
 │                                       │ build_pages ─▶ insert document_pages ─▶
 │                                       │ render thumbnails ───────────────────────────────▶
 │                                       │ phrase_aware_chunk + offsets → chunks
 │                                       │ embed(batch) → upsert vectors ────────────────────────────▶
 │                                       │ update document(status=ready)
 │ poll status ─▶    │
 │ 200 ready    ◀──  │
```

### 4.2 Pseudocode de la tâche Celery

```python
# surfsense_backend/app/tasks/ingest_pdf.py
from app.celery_app import celery
from app.services.pdf import PdfExtractor
from app.services.ocr import OcrService
from app.indexing_pipeline import (
    phrase_aware_chunk,
    embed_chunks,
    persist_document_artifacts,
)

@celery.task(
    bind=True,
    autoretry_for=(TransientError,),
    retry_kwargs={"max_retries": 5, "countdown": 30},
    acks_late=True,
)
def ingest_pdf_task(self, document_id: int):
    with session_scope() as db:
        doc = db.get(Document, document_id)
        pdf_bytes = s3.download(doc.original_file_url)

    # 1) Extraction native
    extractor = PdfExtractor(pdf_bytes)
    pages, spans = extractor.extract_words_and_layout()

    # 2) OCR gating
    needs_ocr = [p for p in pages if p.text_density < OCR_THRESHOLD]
    if needs_ocr:
        ocr = OcrService()
        for page in needs_ocr:
            ocr_spans = ocr.run(page=page, pdf_bytes=pdf_bytes)
            spans = merge_or_replace_spans_for_page(spans, ocr_spans, page.number)
            page.ocr_applied = True
        if len(needs_ocr) / len(pages) > 0.5:
            doc.is_scanned = True

    # 3) Build canonical markdown + offsets table
    rendered_md, span_offsets = render_markdown_with_offsets(pages, spans)

    # 4) Phrase-aware chunking
    chunks = phrase_aware_chunk(rendered_md, span_offsets)

    # 5) Embedding (batched)
    vectors = embed_chunks([c.text for c in chunks])

    # 6) Persist atomically
    persist_document_artifacts(
        document_id=document_id,
        pages=pages,
        spans=spans,
        chunks=chunks,
        vectors=vectors,
        content_markdown=rendered_md,
    )

    # 7) Thumbnails (cheap async fan-out)
    render_thumbnails_task.delay(document_id)
```

Caractéristiques production-grade :

- `autoretry_for=(TransientError,)` cible explicite, pas un blanket `Exception` qui masque les
  bugs ;
- `acks_late=True` + idempotency par `document_id` → si le worker meurt après l'embedding mais
  avant l'upsert vecteurs, on relance proprement (les chunks ont des UUID stables) ;
- les thumbnails partent en sous-tâche : la page reste prête en lecture, les vignettes arrivent
  ensuite ;
- l'écriture est **atomique** dans `persist_document_artifacts` (transaction Postgres + upsert
  vectoriel idempotent), pour ne jamais laisser un doc dans un état mi-indexé.

### 4.3 Idempotence

Clé d'idempotence = `(document_id, original_file_sha256, extractor_version)`. Si l'ingestion est
ré-exécutée avec la même clé, on no-op. Si un upgrade du parser change `extractor_version`, on
recalcule tout en gardant les chunks anciens en `version=N-1` jusqu'à la fin (zero-downtime).

---

## 5. Extraction des coordonnées avec PyMuPDF

### 5.1 Pourquoi PyMuPDF

| Critère | PyMuPDF | pdfplumber | pdfminer.six | PDF.js (server) |
|---|---|---|---|---|
| Vitesse (200p) | ~0.8 s | ~6 s | ~12 s | n/a |
| Coordonnées mot | ✅ natif | ✅ | ⚠️ via layout | ✅ |
| Tableaux | ✅ (find_tables) | ✅ (meilleur) | ❌ | ❌ |
| Images | ✅ | ⚠️ | ❌ | ❌ |
| Licence | AGPL/Commercial | MIT | MIT | Apache 2.0 |
| Maintenance | active | active | dormante | très active |

Le combo gagnant en pratique = **PyMuPDF pour la géométrie + Docling/Azure DI pour le markdown
final**. PyMuPDF reste la source de vérité géométrique ; on peut conserver les autres parsers
pour produire le markdown enrichi (titres hiérarchiques, listes propres). On garde les deux
plans synchronisés par offset.

> ⚠️ Note licence : PyMuPDF est AGPL-3. Pour un SaaS fermé, soit on conserve l'AGPL (le SaaS
> est rarement « distribué » au sens AGPL), soit on prend la licence commerciale Artifex. À
> trancher en revue juridique avant prod publique.

### 5.2 Extraction des mots avec bbox

```python
# surfsense_backend/app/services/pdf/extractor.py
import fitz  # PyMuPDF
from dataclasses import dataclass

@dataclass(slots=True, frozen=True)
class WordSpan:
    page_number: int
    word_index: int
    text: str
    bbox: tuple[float, float, float, float]  # normalisée [0,1]
    line_id: int
    block_id: int

@dataclass(slots=True)
class PageInfo:
    number: int
    width_pt: float
    height_pt: float
    rotation: int
    text_density: float
    ocr_applied: bool = False


class PdfExtractor:
    def __init__(self, pdf_bytes: bytes):
        self._doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    def extract_words_and_layout(self) -> tuple[list[PageInfo], list[WordSpan]]:
        pages: list[PageInfo] = []
        spans: list[WordSpan] = []
        for pno, page in enumerate(self._doc, start=1):
            w, h = page.rect.width, page.rect.height
            # page.get_text("words") -> list[(x0, y0, x1, y1, word, block, line, word_no)]
            raw = page.get_text("words", sort=True)
            for x0, y0, x1, y1, word, block_id, line_id, wno in raw:
                spans.append(WordSpan(
                    page_number=pno,
                    word_index=wno,
                    text=word,
                    bbox=(x0 / w, y0 / h, x1 / w, y1 / h),
                    line_id=line_id,
                    block_id=block_id,
                ))
            text_density = self._density(page, raw, w, h)
            pages.append(PageInfo(
                number=pno,
                width_pt=w,
                height_pt=h,
                rotation=page.rotation,
                text_density=text_density,
            ))
        return pages, spans

    @staticmethod
    def _density(page, words, w, h) -> float:
        area_cm2 = (w * h) * (2.54 / 72) ** 2
        return len(words) / area_cm2 if area_cm2 else 0.0
```

### 5.3 Reconstitution des lignes et paragraphes

PyMuPDF expose un découpage natif blocks → lines → spans via `page.get_text("dict")`. On utilise
ce découpage pour pré-calculer `line_id` et `block_id`. Le `line_id` sert au highlight (les
rectangles de phrase suivent les sauts de ligne) et le `block_id` sert au reranking visuel
(« si plusieurs chunks tombent dans le même paragraphe, fusionner »).

### 5.4 Tableaux et images

- **Tableaux** : `page.find_tables()` (PyMuPDF ≥ 1.23) retourne une liste de zones avec leurs
  cellules. Pour le RAG, on conserve le tableau comme un **chunk indivisible** (alignée sur la
  logique déjà existante de `_TABLE_BLOCK_RE` dans `document_chunker.py`). Pour le highlight, la
  bbox de la cellule citée suffit.
- **Images** : `page.get_images(full=True)` + `page.get_image_bbox(img)` donnent leur position.
  On les conserve dans `document_spans` avec `text=""` et un flag, ce qui permet de citer une
  image (« voir figure 2.3 ») et la surligner.

---

## 6. Chunking phrase-aware avec ancres positionnelles

### 6.1 Limites du chunker actuel

Le `document_chunker.py` actuel utilise un chunker token-based (chonkie ou équivalent). Il a
deux limites pour notre usage :

1. **Pas de respect des frontières phrastiques** : un chunk peut commencer au milieu d'une
   phrase, ce qui rend le highlight peu lisible.
2. **Pas d'offsets** : impossible de remonter du chunk vers les spans.

### 6.2 Stratégie cible

Pipeline en trois passes :

```
Raw markdown ──▶ Segmenter phrase (spaCy / pysbd) ──▶ Chunker glouton sous budget tokens
                                                       └─ respecte les frontières phrase
                                                       └─ overlap = N phrases (pas tokens)
                                                       └─ track (start, end) offsets
```

Chaque chunk porte :

- `text` (le contenu),
- `doc_text_start` / `doc_text_end` (offsets dans le markdown reconstitué),
- la liste des phrases avec leurs propres offsets (pour citation phrase-level).

### 6.3 Implémentation de référence

```python
# surfsense_backend/app/indexing_pipeline/phrase_chunker.py
import pysbd
from dataclasses import dataclass

SEG = pysbd.Segmenter(language="en", clean=False, char_span=True)

@dataclass(slots=True)
class Phrase:
    text: str
    start: int
    end: int

@dataclass(slots=True)
class PhraseChunk:
    text: str
    start: int
    end: int
    phrases: list[Phrase]


def phrase_aware_chunk(
    text: str,
    *,
    max_tokens: int = 380,
    overlap_phrases: int = 2,
    count_tokens,
) -> list[PhraseChunk]:
    phrases = [
        Phrase(text=s.sent, start=s.start, end=s.end)
        for s in SEG.segment(text)
    ]
    chunks: list[PhraseChunk] = []
    i = 0
    while i < len(phrases):
        buf: list[Phrase] = []
        tokens = 0
        j = i
        while j < len(phrases):
            ptoks = count_tokens(phrases[j].text)
            if tokens + ptoks > max_tokens and buf:
                break
            buf.append(phrases[j])
            tokens += ptoks
            j += 1
        chunks.append(PhraseChunk(
            text=text[buf[0].start : buf[-1].end],
            start=buf[0].start,
            end=buf[-1].end,
            phrases=list(buf),
        ))
        # Overlap par phrases (pas par tokens) → mieux pour le sens
        i = max(j - overlap_phrases, i + 1)
    return chunks
```

> Le choix de `pysbd` plutôt que spaCy est pragmatique : pysbd est ~30× plus rapide, sans
> dépendance lourde, et retourne des spans char-aware. spaCy reste utile si l'on veut faire en
> plus de la coréférence pour le reranking.

### 6.4 Mapping offsets ↔ spans

Lors de la reconstitution du markdown depuis PyMuPDF, on maintient en parallèle une **table de
correspondance** `offset → span_id`. Ainsi, pour n'importe quel range `[start, end]` du
markdown, on peut récupérer en O(log n) la liste exacte des spans (= mots) couverts par binary
search sur les bornes.

```python
# Reconstitution + index
def render_markdown_with_offsets(pages, spans):
    chunks: list[str] = []
    offset = 0
    span_offsets: list[tuple[int, int, int]] = []  # (start, end, span_id)
    for span in sorted(spans, key=lambda s: (s.page_number, s.word_index)):
        text_piece = span.text + " "
        span_offsets.append((offset, offset + len(span.text), span.id))
        chunks.append(text_piece)
        offset += len(text_piece)
    return "".join(chunks), span_offsets
```

---

## 7. OCR fallback pour PDFs scannés

### 7.1 Détection automatique

Un PDF est marqué comme scanné quand au moins une des conditions suivantes est vraie :

```python
def needs_ocr(page: PageInfo) -> bool:
    return (
        page.text_density < 0.5          # < 0.5 mot / cm²
        or len(page.words_native) == 0   # aucun mot extrait
    )
```

Le seuil 0.5 est empirique : une page de prose dense fait ~12 mots/cm², un scan typique ~0.
Entre les deux, on déclenche OCR par sécurité.

### 7.2 PaddleOCR vs Tesseract

| Critère | PaddleOCR | Tesseract |
|---|---|---|
| Précision (latin, doc bureau) | ~96 % | ~91 % |
| Précision multilingue (FR/DE/ZH) | excellent | bon avec data |
| GPU | ✅ massif speedup | ❌ |
| Empreinte mémoire | 600 Mo (GPU 4 Go) | 60 Mo |
| Détection layout | ✅ PP-Structure | ⚠️ via hocr |
| Maturité industrielle | ✅ | ✅ historique |

Recommandation : **PaddleOCR par défaut**, Tesseract en fallback pour clusters CPU-only. PP-OCRv4
+ PP-StructureV2 gèrent les tableaux et le multilingue out-of-the-box.

### 7.3 Intégration

```python
# surfsense_backend/app/services/ocr/paddle.py
from paddleocr import PaddleOCR
import fitz

class OcrService:
    def __init__(self, lang: str = "fr"):
        # initialisé une fois par worker, modèles chargés en mémoire
        self._ocr = PaddleOCR(
            use_angle_cls=True, lang=lang, use_gpu=True, show_log=False
        )

    def run(self, *, page: PageInfo, pdf_bytes: bytes) -> list[WordSpan]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pix = doc[page.number - 1].get_pixmap(dpi=300)
        img = pix.tobytes("png")
        result = self._ocr.ocr(img, cls=True)
        spans: list[WordSpan] = []
        for line_id, line in enumerate(result[0]):
            box, (text, conf) = line
            # box = [[x0,y0],[x1,y0],[x1,y1],[x0,y1]] en pixels
            x0 = min(p[0] for p in box) / pix.width
            y0 = min(p[1] for p in box) / pix.height
            x1 = max(p[0] for p in box) / pix.width
            y1 = max(p[1] for p in box) / pix.height
            for wi, w in enumerate(text.split()):
                spans.append(WordSpan(
                    page_number=page.number,
                    word_index=line_id * 1000 + wi,
                    text=w,
                    bbox=(x0, y0, x1, y1),  # approximation ligne
                    line_id=line_id,
                    block_id=line_id,
                ))
        return spans
```

Limitation honnête : PaddleOCR retourne des **bboxes par ligne**, pas par mot. Pour un highlight
phrase-level fin sur PDF scanné, on simule en sous-divisant la bbox de la ligne au prorata du
nombre de caractères de chaque mot. C'est suffisant dans 95 % des cas et invisible à l'œil.

### 7.4 Pipeline hybride natif + OCR

```
                                ┌────────────────────────┐
       page extraite           │   text_density(page)    │
       par PyMuPDF ───────────▶│   < 0.5 mot/cm² ?       │
                                └──────────┬─────────────┘
                                           │ yes
                                           ▼
                                ┌────────────────────────┐
                                │   PaddleOCR (300 dpi)  │
                                └──────────┬─────────────┘
                                           │
                                           ▼
                              spans natifs PyMuPDF  ⊕  spans OCR
                              (on garde les natifs s'ils existent,
                               sinon on remplace par OCR sur cette page)
```

---

## 8. Stockage vectoriel et indexation

### 8.1 Postgres + pgvector vs Qdrant

SurfSense utilise déjà **pgvector** (cf. `embedding = Column(Vector(...))` dans `db.py`). Pour
< 5 M chunks, pgvector + HNSW reste excellent et évite l'opex d'un service séparé. Au-delà
(multi-tenant SaaS avec millions de documents), Qdrant ou Pinecone deviennent intéressants
pour :

- sharding horizontal sans gymnastique SQL,
- filtrage sur métadonnées payload-level (page range, document_id) ultra-rapide,
- compression scalaire et binary quantization.

Reco SurfSense : **rester sur pgvector aujourd'hui**, prévoir une couche d'abstraction
`VectorStore` (déjà partiellement présente) pour migrer plus tard sans casser l'app.

### 8.2 Payload vectoriel

Pour chaque chunk, le record vectoriel contient :

```python
{
    "id": chunk_uuid,
    "vector": embedding,
    "payload": {
        "document_id": int,
        "search_space_id": int,
        "chunk_id": int,
        "page_start": int,
        "page_end": int,
        "doc_text_start": int,
        "doc_text_end": int,
        "section_path": [str, ...],
        "is_table": bool,
    }
}
```

Le payload est volontairement minimal — pas de texte. Le texte vient de Postgres au moment du
retrieval, ce qui évite la dérive de cohérence et économise la RAM côté vector DB.

### 8.3 Hybrid search

Le `chunks_hybrid_search.py` actuel combine BM25 (via tsvector Postgres) et cosine sur les
embeddings. On l'étend pour exposer les nouveaux champs (`page_start`, `section_path`) afin de
permettre des filtres comme :

- "uniquement les pages 1 à 50",
- "exclure les tableaux",
- "uniquement les sections « Méthode »".

```sql
-- Postgres pgvector hybrid query (extrait)
WITH
  semantic AS (
    SELECT id, 1 - (embedding <=> $1) AS sim
    FROM chunks
    WHERE document_id = ANY($2)
    ORDER BY embedding <=> $1
    LIMIT 80
  ),
  lexical AS (
    SELECT id, ts_rank_cd(tsv, plainto_tsquery('simple', $3)) AS rank
    FROM chunks
    WHERE document_id = ANY($2)
      AND tsv @@ plainto_tsquery('simple', $3)
    LIMIT 80
  )
SELECT c.*,
       COALESCE(s.sim, 0) * 0.7 + COALESCE(l.rank, 0) * 0.3 AS score
FROM chunks c
LEFT JOIN semantic s ON s.id = c.id
LEFT JOIN lexical  l ON l.id = c.id
WHERE s.id IS NOT NULL OR l.id IS NOT NULL
ORDER BY score DESC
LIMIT 20;
```

---

## 9. Pipeline de retrieval et reranking

### 9.1 Étapes

```
query ──▶ embed ──┐
                  ├─▶ hybrid search (top-K=80) ──▶ rerank cross-encoder (top-N=12)
query (lex) ──────┘                                        │
                                                           ▼
                                                  citation_resolver
                                                  (chunk → page+phrases+bbox)
                                                           │
                                                           ▼
                                               LLM avec outils
                                               de citation typés
```

### 9.2 Reranking

Cross-encoder léger (e.g. `BAAI/bge-reranker-v2-m3` ou `cohere-rerank-3`) appliqué au top-80
réduit le coût LLM et améliore la précision des citations. Important pour notre cas : le
reranker travaille sur le **texte du chunk** ; les coordonnées ne servent qu'après.

### 9.3 Outils de citation typés (LLM tool calling)

Plutôt que laisser le LLM bricoler des `[source: chunk_42]`, on lui expose un outil structuré :

```python
@tool
def cite(chunk_id: int, quoted_phrase: str) -> str:
    """
    Cite un passage exact d'un chunk. `quoted_phrase` doit être un substring
    littéral du chunk pour permettre le highlight phrase-level.
    """
    return resolver.create_citation(chunk_id, quoted_phrase)
```

Le LLM est forcé de fournir la **phrase littérale** qu'il cite. Cela permet un alignement exact
contre les spans (cf. §10). Si le LLM hallucine la phrase, la citation est rejetée à la
validation et l'outil retourne une erreur que le LLM peut corriger dans son tour suivant.

### 9.4 Réponse de chat enrichie

```jsonc
// payload renvoyé au frontend pour chaque message assistant
{
  "id": "msg_01HXXXX",
  "role": "assistant",
  "content": "D'après le rapport annuel, le chiffre d'affaires a progressé de 23 %.",
  "citations": [
    {
      "marker": "1",
      "document_id": 84211,
      "chunk_id": 19342,
      "page": 47,
      "quoted_phrase": "progressé de 23 % en 2024",
      "bbox": [0.108, 0.612, 0.704, 0.638]
    }
  ]
}
```

`bbox` est **précalculée serveur-side** par le `citation_resolver` pour éviter un aller-retour
supplémentaire côté client.

---

## 10. Phrase alignment & calcul des rectangles de highlight

### 10.1 Le problème

La phrase citée par le LLM (`quoted_phrase`) provient de son contexte (= le `chunk.text`). Mais
le `chunk.text` peut différer légèrement du texte natif extrait par PyMuPDF :

- ligatures (`ﬁ` → `fi`),
- césures (`organi-\nsation` → `organisation`),
- espaces insécables,
- ponctuation post-OCR.

Donc on ne peut pas comparer en `str.find()`. Il faut un **fuzzy phrase alignment**.

### 10.2 Algorithme retenu

```
1. Normaliser quoted_phrase et chunk.text (NFKC + lowercase + collapse spaces)
2. Localiser quoted_phrase dans le chunk via:
     a) str.find sur la version normalisée
     b) fallback rapidfuzz.find avec score_cutoff=85
3. Une fois (start, end) trouvés dans chunk.text, convertir en offsets globaux
   document via chunk.doc_text_start + start
4. Récupérer les spans dont [doc_text_start, doc_text_end] intersectent [start, end]
   (requête SQL avec index sur l'offset)
5. Regrouper les spans par (page_number, line_id) → produire un rectangle par ligne
6. Retourner la liste de rectangles
```

### 10.3 Implémentation

```python
# surfsense_backend/app/services/citation/resolver.py
import unicodedata
from rapidfuzz import fuzz, process
import re

WS = re.compile(r"\s+")

def normalize(s: str) -> str:
    return WS.sub(" ", unicodedata.normalize("NFKC", s).lower()).strip()

def locate_phrase(chunk_text: str, quoted: str) -> tuple[int, int] | None:
    n_chunk = normalize(chunk_text)
    n_q = normalize(quoted)
    idx = n_chunk.find(n_q)
    if idx >= 0:
        return _project_back(chunk_text, n_chunk, idx, idx + len(n_q))
    # Fuzzy fallback
    windows = _sliding_windows(n_chunk, len(n_q), step=max(1, len(n_q) // 8))
    best = process.extractOne(n_q, windows, scorer=fuzz.partial_ratio, score_cutoff=85)
    if not best:
        return None
    _, _, window_index = best
    start = window_index * (max(1, len(n_q) // 8))
    return _project_back(chunk_text, n_chunk, start, start + len(n_q))

def resolve_rectangles(db, document_id: int, doc_start: int, doc_end: int):
    spans = db.execute(
        text("""
          SELECT id, page_number, line_id, bbox_x0, bbox_y0, bbox_x1, bbox_y1
          FROM document_spans
          WHERE document_id = :doc
            AND doc_text_start < :e
            AND doc_text_end   > :s
          ORDER BY page_number, word_index
        """),
        {"doc": document_id, "s": doc_start, "e": doc_end},
    ).all()

    rects: dict[tuple[int, int], list[tuple[float, ...]]] = {}
    for sp in spans:
        rects.setdefault((sp.page_number, sp.line_id), []).append(
            (sp.bbox_x0, sp.bbox_y0, sp.bbox_x1, sp.bbox_y1)
        )

    out = []
    for (page, line), boxes in rects.items():
        x0 = min(b[0] for b in boxes)
        y0 = min(b[1] for b in boxes)
        x1 = max(b[2] for b in boxes)
        y1 = max(b[3] for b in boxes)
        out.append({"page": page, "bbox": [x0, y0, x1, y1]})
    return out
```

### 10.4 Cas limites traités

- **Phrase à cheval sur deux pages** : la SQL renvoie naturellement les spans des deux pages ;
  on retourne deux rectangles.
- **Phrase contenant une césure ligne** : le regroupement par `line_id` produit un rectangle
  par ligne (typiquement 2-3 lignes), pas un seul rectangle géant qui couvrirait la marge.
- **Phrase dans un tableau** : `line_id` est par cellule → on obtient une bbox propre par
  cellule.
- **OCR avec bboxes ligne-level** : seul un rectangle par ligne est possible — c'est cohérent
  avec la granularité disponible et reste lisible.

---

## 11. Génération du PDF surligné (deux stratégies)

Le brief demande de **« garder le PDF original intact »**. C'est une exigence forte qui pousse
vers une stratégie d'overlay côté client plutôt que de réécriture côté serveur.

### 11.1 Stratégie A — Overlay client (recommandée)

Le PDF original est servi tel quel (range requests). Le client (PDF.js) rend chaque page, et un
**canvas / div d'overlay** transparent positionné en absolu au-dessus de la page rend les
rectangles avec `background: rgba(255, 224, 0, 0.35)`. Avantages :

- Zero modification du binaire PDF (AC1 trivial).
- Cache HTTP propre : le PDF est immutable et infiniment cacheable.
- Highlight dynamique selon la conversation (différentes citations selon le tour de chat).
- Coût serveur quasi nul.

### 11.2 Stratégie B — PDF dérivé annoté (cas spéciaux)

Pour les exports / partages où l'on veut un fichier autoportant ("envoie-moi le PDF surligné
des citations de cette conversation"), PyMuPDF peut générer un PDF dérivé :

```python
def export_highlighted_pdf(document_id: int, citations: list[Citation]) -> bytes:
    src = fitz.open(stream=fetch_pdf(document_id), filetype="pdf")
    for c in citations:
        page = src[c.page - 1]
        w, h = page.rect.width, page.rect.height
        x0, y0, x1, y1 = c.bbox
        rect = fitz.Rect(x0 * w, y0 * h, x1 * w, y1 * h)
        annot = page.add_highlight_annot(rect)
        annot.set_info(title="SurfSense", content=c.quoted_phrase)
        annot.update()
    return src.tobytes(deflate=True, garbage=4)
```

Le fichier dérivé est stocké sur S3 avec TTL court et URL signée. Le PDF d'origine n'est jamais
touché.

### 11.3 Tableau de décision

| Cas | Stratégie |
|---|---|
| Affichage interactif dans l'app | A — overlay client |
| Export PDF, mail, partage hors app | B — PDF dérivé annoté |
| Impression dans le navigateur | A (PDF.js print preserve overlay via CSS print) |
| Mobile (PDF.js lourd) | A avec rendu image + overlay |

---

## 12. API FastAPI — contrats et exemples

### 12.1 Endpoints

```
POST   /api/v1/documents/upload                 Upload PDF (multipart), retourne doc_id
GET    /api/v1/documents/{doc_id}               Métadonnées + statut indexation
GET    /api/v1/documents/{doc_id}/raw           PDF binaire (range requests)
GET    /api/v1/documents/{doc_id}/pages         Liste pages (width, height, thumbnail_url)
GET    /api/v1/documents/{doc_id}/page/{n}/thumb Vignette d'une page

POST   /api/v1/chat                             RAG chat (stream)
GET    /api/v1/citations/{cit_id}               Détail citation (page, bbox, quoted_phrase)
POST   /api/v1/citations/resolve                Bulk resolve (chunk_id, quoted_phrase) → bboxes

POST   /api/v1/exports/highlighted-pdf          Génère PDF B (annoté), retourne signed URL
```

### 12.2 Schémas Pydantic

```python
# surfsense_backend/app/schemas/citation.py
from pydantic import BaseModel, Field

class Bbox(BaseModel):
    x0: float = Field(ge=0, le=1)
    y0: float = Field(ge=0, le=1)
    x1: float = Field(ge=0, le=1)
    y1: float = Field(ge=0, le=1)

class CitationRect(BaseModel):
    page: int = Field(ge=1)
    bbox: Bbox

class CitationResponse(BaseModel):
    id: str
    document_id: int
    chunk_id: int
    quoted_phrase: str
    rectangles: list[CitationRect]

class ResolveRequest(BaseModel):
    chunk_id: int
    quoted_phrase: str = Field(min_length=3, max_length=500)
```

### 12.3 Route de résolution batch

```python
# surfsense_backend/app/routes/citations.py
from fastapi import APIRouter, Depends
from app.services.citation.resolver import resolve_citation
from app.deps import current_user, db_session

router = APIRouter(prefix="/api/v1/citations", tags=["citations"])

@router.post("/resolve", response_model=list[CitationResponse])
async def resolve_bulk(
    requests: list[ResolveRequest],
    db = Depends(db_session),
    user = Depends(current_user),
):
    out: list[CitationResponse] = []
    for req in requests:
        chunk = await db.get(Chunk, req.chunk_id)
        if not chunk or not _is_authorized(user, chunk):
            continue  # silently drop, ne pas leaker l'existence
        resolved = await resolve_citation(db, chunk, req.quoted_phrase)
        out.append(resolved)
    return out
```

### 12.4 Streaming PDF avec range requests

```python
@router.get("/{doc_id}/raw")
async def stream_pdf(doc_id: int, request: Request, db = Depends(db_session)):
    doc = await _authorized_document(db, doc_id, request)
    rng = request.headers.get("range")
    return StreamingResponse(
        s3.iter_range(doc.original_file_url, rng),
        status_code=206 if rng else 200,
        media_type="application/pdf",
        headers={
            "Accept-Ranges": "bytes",
            "Content-Disposition": f'inline; filename="{doc.title}.pdf"',
            "Cache-Control": "private, max-age=3600, immutable",
            "ETag": doc.original_file_sha256,
        },
    )
```

Le support **range** est crucial pour PDF.js : il charge la fin du fichier (xref table) puis
des morceaux à la demande, ce qui permet d'ouvrir un PDF de 200 Mo en < 2 s sur connexion
correcte sans télécharger l'intégralité.

---

## 13. Frontend Next.js / PDF.js — viewer et overlay

### 13.1 Pourquoi pas une iframe `<embed>`

Le viewer natif du navigateur est rapide, mais ne permet pas :

- d'injecter un overlay positionné en absolu sur la page,
- de capter l'événement « page rendue »,
- de contrôler programmatiquement le scroll et le zoom.

→ **PDF.js + react-pdf** (ou `pdfjs-dist` + composant maison) est le choix standard.

### 13.2 Composant `<PdfHighlightViewer>`

```tsx
// surfsense_web/components/pdf-highlight/PdfHighlightViewer.tsx
"use client";
import { useEffect, useRef, useState } from "react";
import { Document, Page, pdfjs } from "react-pdf";
import "react-pdf/dist/Page/AnnotationLayer.css";
import "react-pdf/dist/Page/TextLayer.css";

pdfjs.GlobalWorkerOptions.workerSrc = "/pdf.worker.min.mjs";

export interface CitationRect {
  page: number;
  bbox: [number, number, number, number]; // normalisés
  id: string;
  active?: boolean;
}

interface Props {
  fileUrl: string;
  citations: CitationRect[];
  focusCitationId?: string;
  onCitationClick?: (id: string) => void;
}

export function PdfHighlightViewer({
  fileUrl,
  citations,
  focusCitationId,
  onCitationClick,
}: Props) {
  const [numPages, setNumPages] = useState(0);
  const pageRefs = useRef<Map<number, HTMLDivElement>>(new Map());

  useEffect(() => {
    if (!focusCitationId) return;
    const c = citations.find((c) => c.id === focusCitationId);
    if (!c) return;
    const node = pageRefs.current.get(c.page);
    if (!node) return;
    node.scrollIntoView({ behavior: "smooth", block: "center" });
  }, [focusCitationId, citations]);

  return (
    <Document
      file={fileUrl}
      onLoadSuccess={({ numPages }) => setNumPages(numPages)}
      loading={<PdfSkeleton />}
    >
      {Array.from({ length: numPages }, (_, i) => i + 1).map((pageNumber) => {
        const pageCitations = citations.filter((c) => c.page === pageNumber);
        return (
          <div
            key={pageNumber}
            ref={(n) => n && pageRefs.current.set(pageNumber, n)}
            className="relative mx-auto my-4 shadow"
          >
            <Page pageNumber={pageNumber} width={920} renderTextLayer />
            <HighlightOverlay
              citations={pageCitations}
              activeId={focusCitationId}
              onClick={onCitationClick}
            />
          </div>
        );
      })}
    </Document>
  );
}
```

### 13.3 Overlay

```tsx
function HighlightOverlay({
  citations,
  activeId,
  onClick,
}: {
  citations: CitationRect[];
  activeId?: string;
  onClick?: (id: string) => void;
}) {
  return (
    <div className="pointer-events-none absolute inset-0">
      {citations.map((c) => {
        const [x0, y0, x1, y1] = c.bbox;
        const isActive = c.id === activeId;
        return (
          <button
            key={c.id}
            type="button"
            onClick={() => onClick?.(c.id)}
            className={[
              "absolute pointer-events-auto rounded-[2px] transition-all",
              isActive
                ? "bg-yellow-400/55 ring-2 ring-yellow-500 animate-pulse-once"
                : "bg-yellow-300/35 hover:bg-yellow-300/55",
            ].join(" ")}
            style={{
              left: `${x0 * 100}%`,
              top: `${y0 * 100}%`,
              width: `${(x1 - x0) * 100}%`,
              height: `${(y1 - y0) * 100}%`,
            }}
            aria-label="Passage cité"
          />
        );
      })}
    </div>
  );
}
```

Clés de qualité :

- coordonnées en **pourcentages** → indépendant du zoom PDF.js (qui change la `width` du
  canvas, pas le ratio),
- `pointer-events-none` sur le container, `pointer-events-auto` sur les rectangles → on ne
  casse pas la sélection de texte native,
- l'animation `pulse-once` au focus attire l'œil sans saturer.

### 13.4 Virtualisation pour gros PDFs

Pour un PDF de 500 pages, monter 500 `<Page>` est trop coûteux. Solutions :

1. **Virtual scrolling** avec `react-window` ou `react-virtuoso` : on ne monte que les pages
   visibles + 2 de buffer.
2. **PDF.js `forceRendering=false`** + render on demand basé sur IntersectionObserver.
3. **Thumbnails server-side** (rendu par Celery au moment de l'ingestion) pour la rail latérale,
   pas de PDF.js sur ce panneau.

Reco SurfSense : commencer en **mode plein** (≤ 100 pages) et activer la virtualisation au-delà
via un seuil dynamique.

---

## 14. UX NotebookLM-style — interactions détaillées

### 14.1 Hooks UX

```tsx
// useFocusedCitation: source unique de vérité pour la sélection cross-component
const [focusedCitationId, setFocusedCitationId] = useState<string>();

// Synchro chat → viewer
function CitationChip({ citation }: { citation: Citation }) {
  return (
    <button
      className="inline-flex items-center gap-1 rounded bg-muted px-1.5 py-0.5 text-xs"
      onClick={() => setFocusedCitationId(citation.id)}
    >
      <FileText className="h-3 w-3" />
      <span>p.{citation.page}</span>
    </button>
  );
}

// Synchro viewer → chat (cas inverse: highlight cliqué dans le PDF)
<PdfHighlightViewer
  citations={citations}
  focusCitationId={focusedCitationId}
  onCitationClick={(id) => {
    setFocusedCitationId(id);
    scrollChatToCitation(id);
  }}
/>
```

### 14.2 Storyboard détaillé

```
Frame 1                  Frame 2                  Frame 3
┌────────┬─────┐          ┌────────┬─────┐          ┌────────┬─────────────┐
│ chat   │     │  click   │ chat   │ PDF │  open    │ chat   │   PDF       │
│        │     │  citation│        │ ⏳  │ panel    │        │ ┃highlight  │
│ msg ¹  │     │  ─────▶  │ msg ¹  │     │  ─────▶  │ msg ¹  │ ┃ jaune     │
│        │     │          │        │     │  scroll  │        │             │
└────────┴─────┘          └────────┴─────┘          └────────┴─────────────┘
```

Étapes critiques :

1. **Latence perçue** : afficher immédiatement le squelette de page (vignette servie depuis la
   ligne `document_pages.thumbnail_url`), puis substituer le rendu PDF.js quand prêt.
2. **Animation focus** : `scrollIntoView({ block: "center" })` + flash sur le rectangle (pulse
   x2 en 600 ms), puis état stable.
3. **Multi-citations** : si la réponse contient 3 citations, on rend les 3 rectangles ; au
   click sur "1", on focus 1 et atténue 2/3 (opacité 0.2 vs 0.55).
4. **Citation cards flottantes** : au hover sur un highlight, popover montrant la `quoted_phrase`
   + bouton « Aller au message ».
5. **Navigation clavier** : `n` / `p` pour next/previous citation, `Esc` pour fermer le panel.

### 14.3 Panel layout

```
┌────────────────────────────────────────────────────────────────────────────┐
│ App shell                                                                  │
├────────────┬─────────────────────────────────┬─────────────────────────────┤
│ Sidebar    │ Chat                            │ PDF Viewer                  │
│ (existant) │ ┌─────────────────────────────┐ │ ┌─────────────────────────┐ │
│            │ │ assistant message…          │ │ │ tabs: doc A · doc B     │ │
│            │ │ "… progressé de 23 %¹       │ │ ├─────────────────────────┤ │
│            │ │  porté par Cloud²"          │ │ │                         │ │
│            │ │ [1][2] chips                │ │ │   PDF page 47           │ │
│            │ └─────────────────────────────┘ │ │   ┃ highlight 1         │ │
│            │ ┌─────────────────────────────┐ │ │                         │ │
│            │ │ input…                      │ │ │   PDF page 48           │ │
│            │ └─────────────────────────────┘ │ │   ┃ highlight 2         │ │
│            │                                 │ │                         │ │
└────────────┴─────────────────────────────────┴─┴─────────────────────────────┘
```

Le panel PDF est **redimensionnable** (split-pane), persistant en `localStorage`, et peut
ouvrir plusieurs documents simultanément en onglets si la réponse cite plusieurs sources.

---

## 15. Architecture production scalable

### 15.1 Pile de référence

```
                    ┌────────────────────────────┐
                    │  Cloudfront / Cloudflare   │  CDN PDFs + thumbnails
                    └─────────────┬──────────────┘
                                  │
                    ┌─────────────┴──────────────┐
                    │       Ingress (ALB)        │
                    └─────────────┬──────────────┘
                                  │
                    ┌─────────────┴──────────────┐
                    │  FastAPI (8 répliques)     │  K8s Deployment, HPA on RPS
                    │  uvicorn 4 workers/pod     │
                    └─────────────┬──────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        ▼                         ▼                         ▼
 ┌────────────┐        ┌────────────────────┐      ┌─────────────────┐
 │ Postgres   │        │ Redis (broker      │      │ S3 / R2         │
 │ + pgvector │        │  + Celery results) │      │ original PDFs   │
 │ HA primary │        │                    │      │ thumbnails      │
 │ + replicas │        └──────────┬─────────┘      └─────────────────┘
 └────────────┘                   │
                         ┌────────┴────────┐
                         │ Celery workers  │  K8s Deployment, HPA on queue length
                         │  - cpu pool     │  · PyMuPDF
                         │  - gpu pool     │  · PaddleOCR (GPU)
                         └─────────────────┘
```

### 15.2 Files de tâches dédiées

- `ingest_pdf` (CPU, durée moyenne 5–30 s) → worker pool « cpu ».
- `ocr` (GPU, durée moyenne 10–120 s) → worker pool « gpu », autoscalé séparément.
- `embed` (CPU + réseau, batched) → worker pool dédié, concurrency élevée.
- `render_thumbnail` (CPU) → priorité basse, batch nightly possible.

### 15.3 Autoscaling

```yaml
# k8s/celery-cpu.yaml (extrait)
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: celery-cpu
spec:
  minReplicas: 2
  maxReplicas: 40
  metrics:
    - type: External
      external:
        metric:
          name: redis_queue_length
          selector:
            matchLabels:
              queue: ingest_pdf
        target:
          type: AverageValue
          averageValue: "10"
```

L'autoscaling sur la **longueur de file** (vs CPU) est crucial : les tâches PyMuPDF sont
courtes, le CPU instantané n'est pas représentatif de la pression réelle.

### 15.4 Cache

| Layer | Ce qu'on cache | TTL | Clé |
|---|---|---|---|
| CDN | PDF binaires + thumbnails | 7 j | sha256 |
| Redis | bbox résolues (`citation_resolver` output) | 24 h | `(chunk_id, normalize(phrase))` |
| Redis | results retrieval RAG | 60 s | hash(query, doc_ids) |
| Postgres | embeddings | ∞ | natif |

Le cache des bboxes résolues est particulièrement rentable : pour 100 utilisateurs qui posent
la même question, on n'exécute le phrase-alignment qu'une fois.

### 15.5 Storage tiers

- **Hot** : S3 standard, 30 j. PDFs récemment lus.
- **Warm** : S3 Infrequent Access (ou R2), au-delà.
- **Cold** : Glacier pour archives > 1 an, restauration sur demande utilisateur.

La table `documents` stocke uniquement l'URL canonique ; un job de lifecycle gère les
transitions.

### 15.6 Observabilité

```python
# instrumentation OpenTelemetry sur le pipeline
from opentelemetry import trace
tracer = trace.get_tracer("surfsense.pdf")

@tracer.start_as_current_span("ingest_pdf")
def ingest_pdf_task(...):
    with tracer.start_as_current_span("extract_words"):
        ...
    with tracer.start_as_current_span("ocr_fallback"):
        ...
```

Metrics critiques (Prometheus) :

- `pdf_ingest_duration_seconds{stage}` histogram (extract, ocr, chunk, embed, persist),
- `pdf_pages_total{is_scanned}` counter,
- `citation_resolve_duration_ms` histogram,
- `citation_resolve_miss_total` (cas où le fuzzy match échoue → signal qualité).

---

## 16. Performance & optimisations

### 16.1 Latence cible — budget par étape

Pour un click → highlight visible en ≤ 1 s :

| Étape | Budget | Stratégie |
|---|---|---|
| Click chip → API call | 50 ms | citation déjà résolue à la réponse chat |
| Resolve API (cache hit) | 20 ms | Redis lookup |
| Resolve API (cache miss) | 300 ms | SQL + fuzzy align |
| PDF page render (PDF.js) | 400 ms | render lazy, page courante prioritaire |
| Overlay paint | 16 ms | DOM léger, CSS pur |
| Total cache hit | **~86 ms** | |
| Total cache miss | **~366 ms** | |

### 16.2 Optimisations backend

1. **Prefetch des bboxes** au moment de la réponse chat : le LLM cite une phrase via l'outil
   `cite()` → le `citation_resolver` calcule la bbox **avant** de renvoyer la réponse. Le
   client reçoit la bbox déjà calculée, le click suivant est instantané.
2. **Index Postgres composite** sur `(document_id, doc_text_start, doc_text_end)` → range scan
   en O(log n + k).
3. **Batch embedding** par taille jusqu'à 256 chunks (OpenAI accepte ~8k tokens/req) → réduit la
   latence d'embedding par 10×.
4. **Connection pooling SQLAlchemy** dimensionné selon `workers × concurrency`.

### 16.3 Optimisations frontend

1. **PDF.js worker** servi via CDN avec `cache-control: immutable`.
2. **Range requests** côté serveur → PDF.js charge ~200 ko initialement, pas le fichier entier.
3. **Virtualisation** au-delà de 100 pages (cf. §13.4).
4. **Thumbnails** servies en webp 200 px côté rail latérale, JPEG progressif 800 px en preview.
5. **React Server Components** pour les métadonnées doc (titre, page count) → bundle JS réduit.

### 16.4 Optimisations algorithmiques

- **Bloom filter** sur les phrases déjà vues par chunk → fuzzy match sauté si la phrase est
  une copie exacte connue.
- **MinHash LSH** pour dédupliquer les chunks quasi-identiques (utile sur PDFs avec headers/
  footers répétés).
- **Quantization binaire** des embeddings (HNSW + binary codes) si l'on migre vers Qdrant —
  recall conservé à 98 % avec 32× moins de mémoire.

---

## 17. Sécurité, multi-tenant et conformité

### 17.1 Isolation

Tout est porté par `search_space_id` (existant) + `created_by_id` :

- chaque requête SQL contient un filtre `WHERE search_space_id = $current_user_search_space`,
- les URLs S3 sont **signées avec expiration courte** (5 min) et liées à l'utilisateur via une
  policy IAM,
- aucun ID séquentiel n'est exposé directement au client → mapping `int → ulid` via la couche
  API.

### 17.2 Antivirus / sandboxing

Avant ouverture par PyMuPDF :

- scan ClamAV (worker dédié) sur l'upload,
- exécution PyMuPDF dans un sous-processus avec `seccomp` + `--cap-drop=ALL` (PyMuPDF a un
  historique de CVE) — gVisor ou Firecracker pour les déploiements high-trust.

### 17.3 PII et conformité

- Détection PII pré-embedding via Presidio (option config par search-space) → masquage avant
  embedding pour ne pas exposer de PII dans le vector store.
- Audit log de tous les accès `GET /documents/{id}/raw` (qui, quand, IP).
- Suppression GDPR : `DELETE FROM documents WHERE id = X CASCADE` propage déjà aux chunks et
  aux spans ; ajout d'un purge S3 et d'une invalidation vector store dans la même transaction
  applicative (outbox pattern).

### 17.4 Watermarking optionnel

Pour les PDFs partagés, ajout d'un watermark dynamique avec l'email de l'utilisateur courant
(rendu côté PDF.js, ou serveur via PyMuPDF pour les exports B). Dissuasif contre les leaks.

---

## 18. Comparaison technologique

### 18.1 Parsing PDF + coordonnées

| Library | Vitesse | Coords mot | Tableaux | OCR intégré | Licence |
|---|---|---|---|---|---|
| **PyMuPDF** ★ | A+ | ✅ | ✅ | ❌ | AGPL/Comm. |
| pdfplumber | C | ✅ | ✅✅ | ❌ | MIT |
| pdfminer.six | D | partiel | ❌ | ❌ | MIT |
| Docling | B | ✅ via export | ✅✅ | ✅ | MIT |
| Azure Document Intelligence | A (cloud) | ✅ | ✅✅ | ✅ | SaaS payant |
| LlamaCloud Parse | A (cloud) | ✅ | ✅✅ | ✅ | SaaS payant |

★ Choix par défaut. Docling/Azure conservés pour la qualité du markdown ; les coordonnées
restent extraites par PyMuPDF en parallèle.

### 18.2 OCR

| Engine | Précision | Vitesse GPU | Multilingue | Layout |
|---|---|---|---|---|
| **PaddleOCR v4** ★ | ★★★★★ | A+ | 80+ langues | PP-Structure |
| Tesseract 5 | ★★★ | n/a | 100+ | hocr |
| AWS Textract | ★★★★★ | A (cloud) | limité | natif |
| Google Document AI | ★★★★★ | A (cloud) | très bon | natif |

### 18.3 Vector store

| Solution | < 1 M | 1–100 M | > 100 M | Coût |
|---|---|---|---|---|
| **pgvector** ★ | ★★★★★ | ★★★ | ★★ | inclus |
| Qdrant | ★★★★ | ★★★★★ | ★★★★ | $$ |
| Pinecone | ★★★★ | ★★★★★ | ★★★★★ | $$$ |
| Weaviate | ★★★★ | ★★★★ | ★★★ | $$ |

★ pgvector reste le bon défaut pour SurfSense, migration vers Qdrant si les volumes l'exigent.

### 18.4 Viewer PDF côté frontend

| Solution | Personnalisation overlay | Mobile | Bundle |
|---|---|---|---|
| **PDF.js (react-pdf)** ★ | totale | ok | ~500 kB worker |
| Mozilla viewer iframe | très limitée | ok | natif navigateur |
| PSPDFKit (Nutrient) | totale | excellent | commercial $$$ |
| react-pdf-viewer | bonne | ok | ~400 kB |

---

## 19. Erreurs fréquentes à éviter

1. **Stocker les bboxes en absolu (pixels)** au lieu de normalisé [0,1]. Casse au moindre
   changement de DPI viewer.
2. **Faire le highlight côté backend** en réécrivant le PDF à chaque requête. Inutile, lent,
   et empêche la mise en cache.
3. **Surligner le chunk entier** plutôt que la phrase. UX médiocre, l'utilisateur voit un pavé
   jaune de 8 lignes alors qu'une seule est pertinente.
4. **Ignorer l'OCR fallback**. Un PDF sur cinq dans un corpus métier est partiellement scanné.
5. **Embedder le markdown brut sans tracking d'offsets**. On perd à jamais le lien chunk ↔
   page.
6. **Citation par `chunk_id` seul** sans la phrase littérale. Le LLM ne sait plus quoi citer
   exactement → highlight aléatoire.
7. **Pas de range requests** sur le PDF binaire. Premier chargement de 30 s sur un PDF de 50 Mo.
8. **Confondre tableau et prose** dans le chunker. Le table_block_re actuel de SurfSense est
   un bon début à conserver.
9. **Indexer les span en table sans index sur `(document_id, doc_text_start)`**. Resolve en 5 s
   au lieu de 5 ms.
10. **PyMuPDF en thread Python sans GIL release**. À mettre dans un process worker (Celery
    avec `-P prefork`) ou utiliser asyncio + `run_in_executor`.
11. **Mauvaise gestion des PDFs protégés par mot de passe**. Doit échouer proprement à
    l'upload, pas au worker.
12. **Ne pas versionner le `extractor_version`**. Une montée de version PyMuPDF peut changer
    légèrement les offsets → impossible de remonter les anciens chunks.

---

## 20. Roadmap d'implémentation dans SurfSense

### 20.1 Phasage proposé

| Phase | Scope | Durée estimée | Risque |
|---|---|---|---|
| **P0 — Schema** | Migration Alembic : `document_pages`, `document_spans`, colonnes `chunks.*`. Stockage S3 du PDF original. | 1 semaine | faible |
| **P1 — Extraction native** | Ajouter `parsers/pymupdf_native.py`. Co-existe avec Docling. Calcule spans + pages, ne touche pas encore au chunker. | 2 semaines | moyen |
| **P2 — Chunker phrase-aware** | `phrase_chunker.py` avec offsets. Migration des chunks existants en re-ingestion lazy. | 2 semaines | moyen |
| **P3 — Citation resolver** | Service + API `/citations/resolve`. Cache Redis. Tests d'alignement sur corpus. | 2 semaines | élevé (cas limites OCR/césures) |
| **P4 — Frontend viewer** | `PdfHighlightViewer` + overlay + intégration chat. | 3 semaines | moyen |
| **P5 — OCR fallback** | Worker GPU PaddleOCR. Gating sur text_density. | 2 semaines | élevé (infra GPU) |
| **P6 — UX polish** | Animations, multi-citation, mobile, export PDF B. | 2 semaines | faible |
| **P7 — Production hardening** | Observabilité, autoscaling, watermarking, audit. | 2 semaines | moyen |

Total ~16 semaines, équipe 2 backend + 1 frontend + 1 SRE part-time.

### 20.2 Migrations Alembic — squelette

```python
# surfsense_backend/alembic/versions/XXX_pdf_highlighting.py
def upgrade():
    op.add_column("documents", sa.Column("original_file_url", sa.Text))
    op.add_column("documents", sa.Column("original_file_sha256", sa.String(64)))
    op.add_column("documents", sa.Column("page_count", sa.Integer))
    op.add_column("documents", sa.Column("is_scanned", sa.Boolean, server_default="false"))
    op.add_column("documents", sa.Column("extractor", sa.Text))
    op.add_column("documents", sa.Column("extractor_version", sa.Text))

    op.create_table(
        "document_pages",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("document_id", sa.BigInteger,
                  sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("page_number", sa.Integer, nullable=False),
        sa.Column("width_pt", sa.Float, nullable=False),
        sa.Column("height_pt", sa.Float, nullable=False),
        sa.Column("rotation", sa.Integer, server_default="0", nullable=False),
        sa.Column("thumbnail_url", sa.Text),
        sa.Column("ocr_applied", sa.Boolean, server_default="false", nullable=False),
        sa.Column("text_density", sa.Float),
        sa.UniqueConstraint("document_id", "page_number"),
    )

    op.create_table(
        "document_spans",
        sa.Column("id", sa.BigInteger, primary_key=True),
        sa.Column("document_id", sa.BigInteger,
                  sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("page_number", sa.Integer, nullable=False),
        sa.Column("word_index", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.Column("bbox_x0", sa.Float, nullable=False),
        sa.Column("bbox_y0", sa.Float, nullable=False),
        sa.Column("bbox_x1", sa.Float, nullable=False),
        sa.Column("bbox_y1", sa.Float, nullable=False),
        sa.Column("line_id", sa.Integer),
        sa.Column("block_id", sa.Integer),
        sa.Column("confidence", sa.Float),
        sa.Column("doc_text_start", sa.Integer, nullable=False),
        sa.Column("doc_text_end", sa.Integer, nullable=False),
    )
    op.create_index("idx_spans_doc_page", "document_spans", ["document_id", "page_number"])
    op.create_index("idx_spans_doc_offset", "document_spans",
                    ["document_id", "doc_text_start", "doc_text_end"])

    op.add_column("chunks", sa.Column("doc_text_start", sa.Integer))
    op.add_column("chunks", sa.Column("doc_text_end", sa.Integer))
    op.add_column("chunks", sa.Column("page_start", sa.Integer))
    op.add_column("chunks", sa.Column("page_end", sa.Integer))
    op.add_column("chunks", sa.Column("coverage_bbox", postgresql.JSONB))
    op.create_index("idx_chunks_offset", "chunks", ["document_id", "doc_text_start"])
```

### 20.3 Plan de tests

- **Unitaire** : `phrase_aware_chunk` (frontières, overlap), `locate_phrase` (fuzzy edge
  cases), `PdfExtractor` (PDF natif, PDF scanné, PDF mixte).
- **Intégration** : pipeline complet sur 20 PDFs golden (rapports annuels, articles
  scientifiques, contrats, slides exportées en PDF, formulaires scannés).
- **E2E (Playwright)** : click citation → highlight visible → vérification bbox via
  screenshot diff.
- **Charge** : k6 → 50 RPS sur `/citations/resolve`, P95 cible < 400 ms.
- **Régression** : corpus de 100 questions/réponses annotées, comparaison citation_accuracy
  avant/après chaque changement chunker ou extractor.

### 20.4 Feature flags

```python
# surfsense_backend/app/config/feature_flags.py
PDF_HIGHLIGHTING_INGEST    = "pdf_highlight.ingest_v1"     # toggle pipeline
PDF_HIGHLIGHTING_API       = "pdf_highlight.api_v1"        # expose /citations/resolve
PDF_HIGHLIGHTING_UI        = "pdf_highlight.viewer_v1"     # monte le viewer
PDF_HIGHLIGHTING_OCR       = "pdf_highlight.ocr_paddle"    # active OCR
```

Rollout progressif par search-space, monitoring de `citation_resolve_miss_total` avant
généralisation.

---

## Annexes

### A. Glossaire

- **Bbox** : bounding box, rectangle `(x0, y0, x1, y1)` en coordonnées normalisées [0,1].
- **Span** : ici, un mot extrait du PDF avec sa bbox.
- **Chunk** : unité d'indexation RAG (typiquement 200–500 tokens, plusieurs phrases).
- **Phrase alignment** : recherche fuzzy d'une phrase citée dans un chunk pour récupérer ses
  spans exacts.
- **Citation resolver** : service qui transforme `(chunk_id, quoted_phrase)` → liste de
  rectangles `(page, bbox)`.
- **OCR gating** : décision automatique d'appliquer ou non l'OCR sur une page donnée.

### B. Références

- PyMuPDF — Text extraction API : <https://pymupdf.readthedocs.io/en/latest/textpage.html>
- PaddleOCR PP-StructureV2 : <https://github.com/PaddlePaddle/PaddleOCR>
- PDF.js architecture : <https://mozilla.github.io/pdf.js/>
- pysbd sentence boundary : <https://github.com/nipunsadvilkar/pysbd>
- pgvector HNSW tuning : <https://github.com/pgvector/pgvector#hnsw>
- NotebookLM UX teardown (Mozilla AI blog) : article public 2024
- Humata AI feature page : <https://www.humata.ai/>

### C. Fichiers SurfSense impactés (résumé)

```
surfsense_backend/
├── alembic/versions/XXX_pdf_highlighting.py        [NEW]
├── app/
│   ├── db.py                                       [EDIT: colonnes documents/chunks, tables pages/spans]
│   ├── services/
│   │   ├── pdf/extractor.py                        [NEW]
│   │   ├── ocr/paddle.py                           [NEW]
│   │   └── citation/resolver.py                    [NEW]
│   ├── etl_pipeline/
│   │   ├── parsers/pymupdf_native.py               [NEW]
│   │   └── file_classifier.py                      [EDIT: route PDF vers le nouveau parser]
│   ├── indexing_pipeline/
│   │   ├── phrase_chunker.py                       [NEW]
│   │   ├── document_chunker.py                     [EDIT: branch vers phrase_chunker]
│   │   ├── document_persistence.py                 [EDIT: persist pages + spans]
│   │   └── document_embedder.py                    [no change]
│   ├── retriever/
│   │   └── chunks_hybrid_search.py                 [EDIT: expose page/section metadata]
│   ├── routes/
│   │   └── citations.py                            [NEW]
│   ├── schemas/citation.py                         [NEW]
│   └── tasks/ingest_pdf.py                         [NEW]
└── ...

surfsense_web/
├── components/
│   └── pdf-highlight/
│       ├── PdfHighlightViewer.tsx                  [NEW]
│       ├── HighlightOverlay.tsx                    [NEW]
│       ├── CitationChip.tsx                        [NEW]
│       └── usePdfHighlightStore.ts                 [NEW]
└── app/dashboard/[search_space_id]/new-chat/...    [EDIT: monter le panel viewer]
```

---

> **Fin du document.** Ce document est une spécification d'architecture. L'implémentation
> effective est suivie via la roadmap §20 et fait l'objet de PRs ciblées par phase.
