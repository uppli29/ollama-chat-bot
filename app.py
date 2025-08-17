from __future__ import annotations

import os
import json
import time
import argparse
from datetime import datetime
from typing import List, Dict

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.markdown import Markdown

from ollama import Client as OllamaClient

from memory import MemoryStore

console = Console()

DEFAULT_SYSTEM = (
    "You are a helpful, local-first assistant. You have two kinds of memory: \n"
    "1) Short-term: a recent chat window. \n"
    "2) Long-term: retrieved snippets from prior conversations. \n"
    "Use the long-term snippets if they are relevant; otherwise ignore them. Keep answers concise.\n"
)

def load_env_defaults():
    load_dotenv()
    return {
        "model": os.getenv("MODEL", "llama3.2:latest"),
        "embed_model": os.getenv("EMBED_MODEL", "nomic-embed-text:v1.5"),
        "persist_dir": os.getenv("PERSIST_DIR", ".memory_store"),
        "top_k": int(os.getenv("TOP_K", "5")),
        "window": int(os.getenv("WINDOW", "8")),
    }

def build_parser():
    d = load_env_defaults()
    p = argparse.ArgumentParser(description="Local Chatbot with Memory (Ollama)\n")
    p.add_argument("--model", default=d["model"], help="Chat model in Ollama (ollama pull first)")
    p.add_argument("--embed-model", default=d["embed_model"], help="Embedding model in Ollama (ollama pull)")
    p.add_argument("--persist-dir", default=d["persist_dir"], help="Where to store ChromaDB data")
    p.add_argument("--k", type=int, default=d["top_k"], help="# of long-term memories to retrieve per turn")
    p.add_argument("--window", type=int, default=d["window"], help="short-term history window size")
    p.add_argument("--session", default="default", help="session name to separate histories")
    return p

def ensure_history_dir(session: str):
    os.makedirs(".history", exist_ok=True)
    return os.path.join(".history", f"{session}.jsonl")

def load_history(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def append_history(path: str, record: Dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def messages_from_history(history: List[Dict], window: int) -> List[Dict]:
    recent = history[-window:]
    msgs = []
    for r in recent:
        msgs.append({"role": r["role"], "content": r["content"]})
    return msgs

def render_memories(snippets: List[Dict]) -> str:
    if not snippets:
        return "(no long-term memories recalled this turn)"
    lines = []
    for i, s in enumerate(snippets, 1):
        meta = s.get("metadata", {})
        ts = meta.get("ts", "?")
        speaker = meta.get("speaker", "?")
        lines.append(f"[{i}] {speaker} @ {ts}: {s['text']}")
    return "\n".join(lines)

def build_system_prompt(long_term_snippets: List[Dict], base: str = DEFAULT_SYSTEM) -> str:
    mem_text = "\n\nLong-term memory snippets (top-k):\n" + render_memories(long_term_snippets)
    return base + mem_text

def main():
    args = build_parser().parse_args()

    # Clients
    ollama = OllamaClient(host="http://localhost:11434")
    memory = MemoryStore(
        persist_dir=args.persist_dir,
        embed_model=args.embed_model,
        host="http://localhost:11434",
    )

    history_path = ensure_history_dir(args.session)
    history = load_history(history_path)

    console.print(Panel.fit("[bold]Local Chatbot with Memory[/bold]\nType 'exit' or 'quit' to stop."))

    while True:
        user = Prompt.ask("[bold cyan]You[/bold cyan]")
        if user.strip().lower() in {"exit", "quit"}:
            console.print("👋 Bye!")
            break

        # Long-term recall
        recalled = memory.recall(query=user, k=args.k, where={"session": args.session})

        # Build messages
        sys_prompt = build_system_prompt(recalled)
        msgs = [{"role": "system", "content": sys_prompt}]
        msgs.extend(messages_from_history(history, window=args.window))
        msgs.append({"role": "user", "content": user})

        # Stream reply
        console.print(Panel.fit(Markdown("**Thinking…**")))
        stream = ollama.chat(model=args.model, messages=msgs, stream=True)
        answer_parts = []
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                answer_parts.append(token)
                console.print(token, end="", soft_wrap=True, highlight=False)
        console.print()  # newline at end
        answer = "".join(answer_parts)

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Persist history + long-term memory
        user_rec = {"role": "user", "content": user, "ts": ts, "session": args.session}
        asst_rec = {"role": "assistant", "content": answer, "ts": ts, "session": args.session}
        append_history(history_path, user_rec)
        append_history(history_path, asst_rec)
        history.extend([user_rec, asst_rec])

        # Add to vector store
        memory.add(text=user, metadata={"speaker": "user", "ts": ts, "session": args.session})
        memory.add(text=answer, metadata={"speaker": "assistant", "ts": ts, "session": args.session})

if __name__ == "__main__":
    main()
