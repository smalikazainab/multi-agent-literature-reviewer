"""Multi-agent literature reviewer, v1: retriever -> summarizer (LangGraph + Groq).

Usage:
    export GROQ_API_KEY="your_key"
    export GROQ_MODEL="openai/gpt-oss-20b"   # optional, this is the default
    python src/graph_v1.py "retrieval augmented generation"
"""

import os
import sys
import time
from typing import Dict, List, TypedDict

import arxiv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
MAX_PAPERS = 3

llm = ChatGroq(model=MODEL, temperature=0)


class ReviewState(TypedDict):
    query: str
    papers: List[Dict]
    summaries: List[Dict]


def retriever(state: ReviewState) -> dict:
    """Fetch the top papers from ArXiv for the query."""
    client = arxiv.Client()
    search = arxiv.Search(
        query=state["query"],
        max_results=MAX_PAPERS,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    papers = [
        {"id": r.entry_id, "title": r.title, "abstract": r.summary.replace("\n", " ")}
        for r in client.results(search)
    ]
    return {"papers": papers}


def summarizer(state: ReviewState) -> dict:
    """Summarize each abstract in two short sentences, using only the abstract."""
    summaries = []
    for p in state["papers"]:
        prompt = (
            "Summarize the following paper in exactly two short sentences "
            "(maximum 50 words in total). Use only the information in the abstract.\n\n"
            f"Title: {p['title']}\nAbstract: {p['abstract']}"
        )
        response = llm.invoke(prompt)
        summaries.append({"id": p["id"], "title": p["title"], "summary": response.content.strip()})
    return {"summaries": summaries}


def build_graph():
    graph = StateGraph(ReviewState)
    graph.add_node("retriever", retriever)
    graph.add_node("summarizer", summarizer)
    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "summarizer")
    graph.add_edge("summarizer", END)
    return graph.compile()


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "retrieval augmented generation"
    app = build_graph()

    start = time.time()
    result = app.invoke({"query": query, "papers": [], "summaries": []})
    latency = time.time() - start

    for s in result["summaries"]:
        print(f"- {s['title']}\n  {s['summary']}\n  {s['id']}\n")
    print(f"Model: {MODEL} | Latency: {latency:.1f}s")
