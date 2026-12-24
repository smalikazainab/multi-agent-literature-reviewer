"""Measure latency and token usage: single agent vs multi-agent (with critic).

Single agent = retriever + summarizer. Multi-agent adds the critic.

Usage:
    export GROQ_API_KEY="your_key"
    python src/measure_latency.py
    python src/measure_latency.py --critic-models openai/gpt-oss-20b openai/gpt-oss-120b
"""

import argparse
import json
import os
import re
import time

import arxiv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from langchain_groq import ChatGroq  # noqa: E402

QUERIES = [
    "retrieval augmented generation",
    "multi-agent LLM systems",
    "LLM hallucination detection",
    "LoRA parameter-efficient fine-tuning",
    "LLM quantization",
    "scientific literature summarization",
    "tool use language models",
    "agent evaluation benchmark",
]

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

failed_calls = 0


def parse_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def timed_call(llm, prompt, retries=4):
    """Return (text, seconds, input_tokens, output_tokens) for one successful call."""
    global failed_calls
    for i in range(retries):
        try:
            start = time.time()
            msg = llm.invoke(prompt)
            elapsed = time.time() - start
            usage = getattr(msg, "usage_metadata", None) or {}
            return msg.content, elapsed, usage.get("input_tokens", 0), usage.get("output_tokens", 0)
        except Exception as e:
            print(f"  retry {i + 1}: {str(e)[:80]}")
            time.sleep(10 * (i + 1))
    failed_calls += 1
    return "", 0.0, 0, 0


def slug(model):
    return model.split("/")[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarizer-model", default="openai/gpt-oss-20b")
    parser.add_argument("--critic-models", nargs="+", default=["openai/gpt-oss-20b", "openai/gpt-oss-120b"])
    parser.add_argument("--papers-per-query", type=int, default=3)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    summarizer = ChatGroq(model=args.summarizer_model, temperature=0)
    critics = {m: ChatGroq(model=m, temperature=0) for m in args.critic_models}
    client = arxiv.Client(page_size=args.papers_per_query, delay_seconds=3, num_retries=3)

    rows = []
    for q in QUERIES:
        t0 = time.time()
        search = arxiv.Search(query=q, max_results=args.papers_per_query, sort_by=arxiv.SortCriterion.Relevance)
        papers = [{"title": r.title, "abstract": r.summary.replace("\n", " ")} for r in client.results(search)]
        retrieval_s = time.time() - t0
        if not papers:
            continue
        for p in papers:
            s_prompt = SUMMARY_PROMPT.replace("<<TITLE>>", p["title"]).replace("<<ABSTRACT>>", p["abstract"])
            summary, s_t, s_in, s_out = timed_call(summarizer, s_prompt)
            row = {
                "query": q,
                "title": p["title"],
                "retrieval_s": retrieval_s / len(papers),
                "summarize_s": s_t,
                "summarize_tokens": s_in + s_out,
            }
            c_prompt = CRITIC_PROMPT.replace("<<ABSTRACT>>", p["abstract"]).replace("<<SUMMARY>>", summary)
            for m, c in critics.items():
                text, c_t, c_in, c_out = timed_call(c, c_prompt)
                data = parse_json(text) or {}
                row[f"critic_{slug(m)}_s"] = c_t
                row[f"critic_{slug(m)}_tokens"] = c_in + c_out
                row[f"critic_{slug(m)}_verdict"] = data.get("verdict", "unparsed")
            rows.append(row)
            print(f"{len(rows)}: {p['title'][:60]}")
            time.sleep(1)

    df = pd.DataFrame(rows)
    df["single_s"] = df["retrieval_s"] + df["summarize_s"]
    df["single_tokens"] = df["summarize_tokens"]

    report = {"papers": len(df), "failed_calls": failed_calls, "summarizer_model": args.summarizer_model}
    report["single_agent"] = {
        "mean_latency_s": round(df["single_s"].mean(), 2),
        "median_latency_s": round(df["single_s"].median(), 2),
        "mean_tokens": round(df["single_tokens"].mean(), 1),
    }
    for m in args.critic_models:
        k = slug(m)
        multi_s = df["single_s"] + df[f"critic_{k}_s"]
        multi_tok = df["single_tokens"] + df[f"critic_{k}_tokens"]
        report[f"multi_agent_critic_{k}"] = {
            "mean_latency_s": round(multi_s.mean(), 2),
            "median_latency_s": round(multi_s.median(), 2),
            "mean_tokens": round(multi_tok.mean(), 1),
            "latency_overhead_pct": round(100 * (multi_s.mean() / df["single_s"].mean() - 1), 1),
            "token_overhead_pct": round(100 * (multi_tok.mean() / df["single_tokens"].mean() - 1), 1),
            "share_flagged_unsupported": round((df[f"critic_{k}_verdict"] == "unsupported").mean(), 3),
            "unparsed": int((df[f"critic_{k}_verdict"] == "unparsed").sum()),
        }
    print(json.dumps(report, indent=2))

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "latency_cost.json"), "w") as f:
        json.dump(report, f, indent=2)
    df.to_csv(os.path.join(args.out_dir, "latency_cost_per_paper.csv"), index=False)

    labels = ["Single agent"] + [f"Multi-agent\n(critic {slug(m)})" for m in args.critic_models]
    retr = [df["retrieval_s"].mean()] * len(labels)
    summ = [df["summarize_s"].mean()] * len(labels)
    crit = [0] + [df[f"critic_{slug(m)}_s"].mean() for m in args.critic_models]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, retr, label="Retrieval")
    ax.bar(labels, summ, bottom=retr, label="Summarizer")
    ax.bar(labels, crit, bottom=[a + b for a, b in zip(retr, summ)], label="Critic")
    ax.set_ylabel("Mean seconds per paper")
    ax.set_title("Latency per paper by pipeline")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, "latency_cost.png"), dpi=150)


if __name__ == "__main__":
    main()
