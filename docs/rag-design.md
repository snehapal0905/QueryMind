# RAG design — schema-aware retrieval

Generic RAG retrieves paragraphs of documents. QueryMind retrieves **knowledge about a
dataset** so the SQL generator uses the right table, columns and business definitions.

## 1. Ingestion
On upload (`services/datasets.py`) the file is profiled (`services/profiling.py`): semantic
type per column (`numeric`, `categorical`, `datetime`, `boolean`, `identifier`, `text`),
missing %, ranges, top values, correlations, and a plain-English description.

## 2. Chunking (`rag/chunking.py`)
| Chunk type | Example | Why |
|---|---|---|
| `table` | *Table retail_sales has 20000 rows … covers 2023-01-01 to 2024-12-30* | what the data is |
| `column` | *Column unit_price … numeric measure ranging from 3.18 to 1221.61* | one per column, includes type + range |
| `metric` | *Metric revenue: … SQL: SUM(quantity * unit_price * (1 - discount))* | **semantic layer** (Wren AI idea) — inferred from column roles |
| `example` | *Example question: … SQL: …* | every successful question→SQL pair (Vanna idea) |

Metric inference uses name patterns (`quantity`, `price`, `discount`, `amount`, `customer_id`,
`order_id`) and yes/no flags (e.g. `churn_rate = AVG(CASE WHEN churn='Yes' …)`).

## 3. Embedding (`rag/embeddings.py`)
`sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, L2-normalised so dot = cosine).
If the package is not installed, a deterministic hashing embedder (word + bigram +
character-trigram features into 384 buckets) is used, so the project still runs.

## 4. Storage (`rag/vector_store.py`)
Qdrant in embedded mode (`QdrantClient(path=…)`), collection `querymind_knowledge__<embedder>`.
Payload: `dataset_id`, `content_type`, `table_name`, `column_name`, `text`, metric SQL.
Point IDs are `uuid5(dataset_id:text)`, so re-indexing is idempotent and examples de-duplicate.
Set `QDRANT_URL` (and `QDRANT_API_KEY`) to use a Qdrant server instead, which several server processes can share. Searches
there use a payload index on `dataset_id`.

## 5. Retrieval (`rag/retrieval.py`)
1. **Dense**: cosine search in Qdrant, filtered by `dataset_id`.
2. **Sparse**: BM25 over the same chunks, with snake_case split (`unit_price` → `unit price`)
   and a small synonym expansion (`sales → revenue`, `leave → churn`).
3. **Reciprocal Rank Fusion**: `score(d) = Σ 1 / (60 + rank_i(d))`. RRF needs no score
   calibration between cosine similarities and BM25 scores.
4. **Schema links**: columns the question names in full, whose value it names, or that the metric it asks for uses, go first.
   On an 80-column table RRF alone preferred look-alikes such as `region_manager`.

## 6. Grounded generation (`sql/generator.py`)
The prompt contains the full compact schema, the retrieved metric definitions, the top
retrieved chunks and up to two similar past examples. The model must return JSON
`{"sql", "explanation"}`. The SQL is never trusted: it goes through the validator.

## Measured results
See [evaluation.md](evaluation.md) for the measurements, including the wide-table test.
