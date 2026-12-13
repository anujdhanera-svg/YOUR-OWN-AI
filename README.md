# VectorDB — Python Edition

A Python implementation of a small educational vector database. It includes:

- HNSW approximate nearest-neighbor search
- KD-Tree search
- Brute-force search
- Cosine, Euclidean, and Manhattan distances
- A browser-based visualization and benchmark UI
- Real document embeddings and RAG using Ollama
- The same REST API as the original C++ project

## Requirements

- Windows 10 or newer
- Python 3.10 or newer
- Ollama only when using document embeddings and RAG

No Python packages are required; the server uses the Python standard library.

## Quick Start

Open PowerShell in this folder and run:

```powershell
py app.py
```

Then open <http://localhost:8080>.

The server starts with 20 demo vectors in 16 dimensions. Ollama is optional
for demo search, insertion, benchmarks, and the 16D visualizer.

To stop the server, press `Ctrl+C`.

## Optional: Enable Document Search and RAG

1. Install Ollama from <https://ollama.com/>.
2. Start Ollama, then open a new PowerShell and download the models:

```powershell
ollama pull nomic-embed-text
ollama pull llama3.2
```

3. Verify it is running:

```powershell
ollama list
```

4. Start the Python server:

```powershell
py app.py
```

5. Open <http://localhost:8080>, switch to **Documents**, enter a title and
   document text, and select **EMBED & INSERT**.
6. Switch to **Ask AI** and enter a question.

To use a smaller, faster model:

```powershell
ollama pull llama3.2:1b
```

Set `GEN_MODEL = "llama3.2:1b"` near the top of `app.py`, then restart it.

## Using the Web UI

### Search

- Enter a concept such as `binary tree`, `pizza`, or `basketball`.
- Select HNSW, KD-Tree, or Brute Force.
- Select Cosine, Euclidean, or Manhattan.
- Use **COMPARE ALL ALGOS** to measure search time.

### Documents

Text is split into overlapping 250-word chunks. Each chunk is embedded with
`nomic-embed-text` and indexed for semantic retrieval.

### Ask AI

The server embeds the question, retrieves relevant chunks, adds them to a
prompt, and generates an answer with the configured Ollama language model.

## REST API

The server listens on `http://localhost:8080`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/items` | List demo vectors |
| `GET` | `/search?v=...&k=5&metric=cosine&algo=hnsw` | Search demo vectors |
| `POST` | `/insert` | Insert a 16D demo vector |
| `DELETE` | `/delete/:id` | Delete a demo vector |
| `GET` | `/benchmark?v=...&k=5&metric=cosine` | Compare algorithms |
| `GET` | `/hnsw-info` | Inspect the HNSW graph |
| `GET` | `/stats` | Get database statistics |
| `POST` | `/doc/insert` | Embed and insert document chunks |
| `GET` | `/doc/list` | List document chunks |
| `DELETE` | `/doc/delete/:id` | Delete a document chunk |
| `POST` | `/doc/search` | Retrieve relevant document chunks |
| `POST` | `/doc/ask` | Run the RAG pipeline |
| `GET` | `/status` | Check Ollama and database status |

### Search example

```powershell
curl "http://localhost:8080/search?v=0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1&k=3&metric=cosine&algo=hnsw"
```

### Insert example

```powershell
curl -X POST "http://localhost:8080/insert" `
  -H "Content-Type: application/json" `
  -d '{\"metadata\":\"Python programming\",\"category\":\"cs\",\"embedding\":[0.9,0.8,0.7,0.6,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]}'
```

### RAG example

```powershell
curl -X POST "http://localhost:8080/doc/ask" `
  -H "Content-Type: application/json" `
  -d '{\"question\":\"What is dynamic programming?\",\"k\":3}'
```

## Project Structure

```text
app.py       Python web server, vector indexes, REST API, and Ollama client
index.html   Browser UI
README.md    Setup and usage instructions
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `Port 8080 is already in use` | Stop the existing process or change `port = 8080` in `app.py` |
| Ollama status is offline | Start Ollama and run `ollama serve` |
| Document embedding fails | Run `ollama pull nomic-embed-text` |
| RAG answer generation fails | Run `ollama pull llama3.2` |
| Python is not found | Install Python 3.10+ and enable the Python launcher |
| Browser cannot reach the server | Confirm `py app.py` is running and open port 8080 |

## License

MIT — use this however you want.
