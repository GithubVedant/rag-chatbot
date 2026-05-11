# rag.py — RAG chain: retrieve + Gemini AI answer
from google import genai
from google.genai import types
from vectorstore import VectorStore
import os
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

CHAT_SYSTEM = """You are a helpful RAG assistant. Answer questions from the provided document context.
Rules:
- Answer from the given context as much as possible.
- If the context is insufficient, say what you found and note limitations.
- Always cite the source and section number.
- Be concise, clear, and accurate."""

SUMMARY_SYSTEM = """You are a document summarization expert.
Summarize the provided content clearly with main topics, key points, and important details.
Format with clear sections."""

def ask(query: str, store: VectorStore, history: list) -> dict:
    # Always get top results — no score threshold
    results = store.search(query, top_k=5)

    if not results:
        return {
            "answer": "No documents loaded. Please upload documents and click Load Files first.",
            "sources": [], "context_used": ""
        }

    context = "\n\n---\n\n".join(
        f"[Source: {r['source']} | Section {r['page']}]\n{r['text']}"
        for r in results
    )

    # Only plain string user/model messages
    messages = []
    for m in history[-8:]:
        if m["role"] in ("user", "model") and isinstance(m["content"], str):
            messages.append(types.Content(
                role=m["role"],
                parts=[types.Part(text=m["content"])]
            ))

    messages.append(types.Content(
        role="user",
        parts=[types.Part(text=f"Context from documents:\n{context}\n\nQuestion: {query}")]
    ))

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=messages,
        config=types.GenerateContentConfig(
            system_instruction=CHAT_SYSTEM,
            temperature=0.3,
            max_output_tokens=1000
        )
    )
    return {
        "answer": response.text.strip(),
        "sources": results,
        "context_used": context
    }

def summarize(store: VectorStore) -> str:
    if not store.chunks:
        return "No documents loaded yet."
    # Use ALL chunks for summarization since we only have 5
    content = "\n\n".join(
        f"[{c['source']} | Section {c['page']}]\n{c['text']}"
        for c in store.chunks
    )
    sources = store.get_sources()
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=f"Summarize these documents: {', '.join(sources)}\n\nContent:\n{content}",
        config=types.GenerateContentConfig(
            system_instruction=SUMMARY_SYSTEM,
            temperature=0.2,
            max_output_tokens=1500
        )
    )
    return response.text.strip()
