# Chatbot with Memory (Ollama + Python)

Local-first chatbot that remembers previous chats across sessions using:
- **Short-term memory** (recent chat window)
- **Long-term memory** (vector DB with embeddings via Ollama)

## Prereqs

1) Install **Ollama** from https://ollama.com/download and start it (it runs at `http://localhost:11434`).
2) Pull the models you want (defaults below):
```bash
ollama pull llama3:8b
ollama pull nomic-embed-text
```
3) Python 3.10+ recommended.

## Setup

```bash
# (Optional) create a venv
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# install deps
pip install -r requirements.txt

# (Optional) copy env and tweak
cp .env.example .env
```

## Run

```bash
python app.py
```

### CLI Options

```bash
python app.py --model llama3:8b --embed-model nomic-embed-text --persist-dir .memory_store --k 5 --window 8
```

- `--model` LLM name pulled in Ollama
- `--embed-model` embedding model pulled in Ollama
- `--persist-dir` on-disk directory for vector store
- `--k` number of memories to recall per turn
- `--window` number of recent messages kept in short-term memory

## How it works

1. Each message (user + assistant) is embedded with Ollama's embedding model
2. We store the text + metadata in a ChromaDB persistent collection
3. For every new user input, we retrieve the `k` most relevant past snippets
4. The chatbot receives:
   - a **system prompt** that includes relevant long-term memories
   - the **recent window** of messages as short-term context
5. The model replies; we print it with streaming and append the turn to memory

## Resetting Memory

Delete the `.memory_store` folder (or whatever you set as `--persist-dir`).

## Notes

- This project uses only **local** models via Ollama. No cloud calls.
- If you change models, just pull a compatible one in Ollama and point `--model` to it.
- You can run multiple conversations by passing a different `--session` name (see `app.py -h`).

Enjoy!
