# Chat with PDFs

A FastAPI application that uploads PDF documents, indexes their text with NumPy embeddings and BM25, retrieves evidence with hybrid reciprocal-rank fusion, generates answers with Gemini, and verifies claims against the retrieved sources.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Set `GEMINI_API_KEY` in `.env`. Without an API key, the application still works in retrieval mode and returns matching excerpts.
The optional `ABSTENTION_THRESHOLD` controls strict abstention; its default is `0.25`.

## Run

```bash
uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs` for the interactive API.

## Docker

1. Copy the environment template and set the API key:

```bash
copy .env.example .env
```

Edit `.env` and replace `GEMINI_API_KEY` with a valid key.

2. Build and start the container:

```bash
docker compose up --build
```

3. Open the frontend at `http://localhost:3000`.

   The API documentation is at `http://localhost:8000/docs`.

4. View logs:

```bash
docker compose logs -f api
```

5. Stop the container:

```bash
docker compose down
```

SQLite data, uploaded PDFs, vectors, and the Hugging Face model cache are stored in Docker named volumes. They remain available across container restarts.

## Main endpoints

- `POST /documents/upload` - upload a PDF
- `GET /documents` - list uploaded documents
- `GET /documents/{document_id}` - get document details
- `GET /documents/{document_id}/download` - download the original PDF
- `DELETE /documents/{document_id}` - delete a document and its index
- `POST /chat` - ask a question
- `GET /messages?document_id=...` - read chat history
- `GET /gaps?document_id=...` - read recorded knowledge gaps
- `GET /analytics` - read study and abstention analytics

## Automated tests

The API tests use an isolated temporary SQLite database and mock the retrieval model:

```bash
pytest -q
```

## React frontend

For local frontend development:

```bash
cd frontend
npm install
npm run dev
```

The Vite development server proxies `/api` requests to `http://localhost:8000`.

In Docker, the frontend is available at `http://localhost:3000` and proxies API requests to the `api` container.
