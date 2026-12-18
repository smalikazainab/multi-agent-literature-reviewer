"""Multi-agent literature reviewer, v2: retriever -> summarizer -> critic (LangGraph + Groq).

The critic checks every summary against its abstract and flags unsupported claims.

Usage:
    export GROQ_API_KEY="your_key"
    export GROQ_MODEL="openai/gpt-oss-20b"          # optional
    export GROQ_CRITIC_MODEL="openai/gpt-oss-120b"  # optional, defaults to GROQ_MODEL
    python src/graph_v2.py "retrieval augmented generation"
"""

import json
import os
import re
import sys
import time
from typing import Dict, List, TypedDict

import arxiv
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
CRITIC_MODEL = os.environ.get("GROQ_CRITIC_MODEL", MODEL)
MAX_PAPERS = 3

llm = ChatGroq(model=MODEL, temperature=0)
critic_llm = ChatGroq(model=CRITIC_MODEL, temperature=0)

SUMMARY_PROMPT = """Summarize the following paper in exactly two short sentences (maximum 50 words in total).
Use only the information in the abstract.

Title: <<TITLE>>
Abstract: <<ABSTRACT>>"""

CRITIC_PROMPT = """You are a strict fact-checker. Compare the SUMMARY with the ABSTRACT.
Mark the summary "supported" only if every claim in it is stated in the abstract.
Otherwise mark it "unsupported" and list the claims that are not in the abstract.
Reply with JSON only, in this format:
{"verdict": "supported", "unsupported_claims": []}

ABSTRACT: <<ABSTRACT>>

SUMMARY: <<SUMMARY>>"""


class ReviewState(TypedDict):
    query: str
    papers: List[Dict]
    summaries: List[Dict]
    verdicts: List[Dict]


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
    """Summarize each abstract in two short sentences."""
    summaries = []
    for p in state["papers"]:
        prompt = SUMMARY_PROMPT.replace("<<TITLE>>", p["title"]).replace("<<ABSTRACT>>", p["abstract"])
        response = llm.invoke(prompt)
        summaries.append({"id": p["id"], "title": p["title"], "summary": response.content.strip()})
    return {"summaries": summaries}


def parse_json(text: str):
    """Extract the first JSON object from the model output, or None."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def critic(state: ReviewState) -> dict:
    """Check every summary against its abstract."""
    abstracts = {p["id"]: p["abstract"] for p in state["papers"]}
    verdicts = []
    for s in state["summaries"]:
        prompt = CRITIC_PROMPT.replace("<<ABSTRACT>>", abstracts[s["id"]]).replace("<<SUMMARY>>", s["summary"])
        response = critic_llm.invoke(prompt)
        data = parse_json(response.content) or {}
        verdicts.append(
            {
                "id": s["id"],
                "verdict": data.get("verdict", "unparsed"),
                "unsupported_claims": data.get("unsupported_claims", []),
            }
        )
    return {"verdicts": verdicts}


def build_graph():
    graph = StateGraph(ReviewState)
    graph.add_node("retriever", retriever)
    graph.add_node("summarizer", summarizer)
    graph.add_node("critic", critic)
    graph.add_edge(START, "retriever")
    graph.add_edge("retriever", "summarizer")
    graph.add_edge("summarizer", "critic")
    graph.add_edge("critic", END)
    return graph.compile()


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "retrieval augmented generation"
    app = build_graph()

    start = time.time()
    result = app.invoke({"query": query, "papers": [], "summaries": [], "verdicts": []})
    latency = time.time() - start

    verdict_by_id = {v["id"]: v for v in result["verdicts"]}
    for s in result["summaries"]:
        v = verdict_by_id[s["id"]]
        print(f"- {s['title']}\n  Summary: {s['summary']}\n  Verdict: {v['verdict']}")
        if v["unsupported_claims"]:
            print(f"  Unsupported claims: {v['unsupported_claims']}")
        print()

    n = len(result["verdicts"])
    flagged = sum(v["verdict"] == "unsupported" for v in result["verdicts"])
    print(f"Flagged as unsupported: {flagged}/{n} | Model: {MODEL} | Critic: {CRITIC_MODEL} | Latency: {latency:.1f}s")
