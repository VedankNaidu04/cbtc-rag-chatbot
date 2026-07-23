# CBTC Knowledge Assistant

An end-to-end, AI-powered **Retrieval-Augmented Generation (RAG)** system that
answers technical questions about **Communication-Based Train Control (CBTC)**
documentation. Every answer is grounded in retrieved text and cited by source
document and page number.

## Highlights

- Upload technical **PDFs** → text extracted, cleaned, chunked, embedded, indexed.
- Ask questions → semantic retrieval + **AWS Bedrock** LLM → grounded answer **with citations**.
- **Image-safe ingestion**: diagrams/pictures are ignored gracefully (text-only); image-only pages are skipped, never error.
- Classic **ML extension**: predictive-maintenance endpoint (scikit-learn).
- Clean, modular, testable FastAPI backend.

## Tech stack

| Layer          | Technology                                          |
|----------------|-----------------------------------------------------|
| Language       | Python 3.12                                         |
| API / server   | FastAPI + Uvicorn                                   |
| PDF processing | PyMuPDF                                             |
| Embeddings     | Sentence-Transformers (`all-MiniLM-L6-v2`)          |
| Vector DB      | FAISS                                               |
| LLM framework  | LangChain (`langchain-aws`)                         |
| LLM            | AWS Bedrock (Claude / Llama / Mistral)              |
| Storage        | Amazon S3 (boto3) — local fallback for offline dev  |
| Metadata DB    | SQLite                                              |
| ML             | scikit-learn, pandas, NumPy                         |
| Testing        | pytest                                              |

## Architecture

```
Upload PDF → S3 → PyMuPDF extract → clean → chunk (500/100 overlap)
   → embed (MiniLM) → FAISS (+ metadata) + SQLite

Question → embed query → FAISS similarity search → top-K chunks
   → prompt → AWS Bedrock → grounded answer + citations (doc + page)
```

## Project layout

```
app/
  main.py              FastAPI app
  config.py            env-driven settings
  core/logging.py      structured logging
  api/                 routes: upload, chat, documents, health, ml
  services/            pdf, chunk, embedding, vector_store, retrieval,
                       llm (Bedrock), storage (S3), rag orchestration
  db/                  SQLite database + models
  schemas/             Pydantic request/response models
ml/                    predictive-maintenance training + inference
tests/                 pytest suite
```

## Setup

```powershell
# 1. Create and activate a virtual environment (Python 3.12)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
Copy-Item .env.example .env
#   then edit .env with your AWS credentials, region, S3 bucket, and Bedrock model id
```

### Required AWS setup

- An **S3 bucket** (set `S3_BUCKET`) — or set `STORAGE_BACKEND=local` to store PDFs on disk.
- **Bedrock model access** enabled in your AWS account/region for the chosen `BEDROCK_MODEL_ID`.
- IAM permissions: `s3:PutObject/GetObject/DeleteObject` and `bedrock:InvokeModel`.

## Run

```powershell
uvicorn app.main:app --reload
```

Open the interactive API docs: <http://localhost:8000/docs>

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/upload` | Upload & ingest a PDF |
| POST | `/chat` | Ask a question (grounded answer + citations) |
| GET | `/documents` | List ingested documents |
| DELETE | `/documents/{id}` | Delete a document and its vectors |
| GET | `/health` | Service status, doc & vector counts |
| POST | `/predict-maintenance` | Predictive-maintenance ML endpoint |

### Example

```powershell
# Upload
curl.exe -F "file=@CBTC_Handbook.pdf" http://localhost:8000/upload

# Ask
curl.exe -X POST http://localhost:8000/chat `
  -H "Content-Type: application/json" `
  -d '{\"question\": \"What is Automatic Train Protection?\"}'
```

## Predictive-maintenance model

Train the model (uses the public **AI4I 2020** dataset if placed at
`ml/data/ai4i2020.csv`, otherwise a synthetic dataset for offline use):

```powershell
python -m ml.train_maintenance
```

Then call `POST /predict-maintenance`.

## Tests

```powershell
pytest
```

API and pipeline unit tests run **offline** (storage forced to local; embeddings
and Bedrock are mocked).

## Running on a different (home) device

The project is portable. On the target device:
1. Install Python 3.12 and `pip install -r requirements.txt`.
2. Create `.env` with your AWS credentials + Bedrock access.
3. Copy the `data/` folder to reuse an existing FAISS index and SQLite DB, **or**
   re-upload PDFs to rebuild them.

## Roadmap (later phases)

- Docker containerization and AWS EC2 deployment.
- OCR (Tesseract) for scanned PDFs.
- Hybrid search (BM25 + vectors), reranking, conversation memory.
- Authentication, rate limiting, CI/CD.
