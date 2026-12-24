[README_project2.md](https://github.com/user-attachments/files/36809613/README_project2.md)
# Multi-Agent Literature Reviewer (LangGraph + Groq)

A small multi-agent pipeline that retrieves papers from ArXiv, summarizes each abstract, and uses a **critic agent** to check every summary against its abstract for unsupported claims. The focus of this repo is the **evaluation**: how well does the critic catch hallucinations, and what does it cost in latency and tokens?

## Architecture

```
query -> Retriever (ArXiv API) -> Summarizer (LLM) -> Critic (LLM) -> summaries + verdicts
```

- Built with LangGraph; models served through the Groq API.
- **Summarizer:** `openai/gpt-oss-20b`, two-sentence summary using only the abstract.
- **Critic:** returns JSON `{"verdict": "supported" | "unsupported", "unsupported_claims": [...]}`. Tested with `gpt-oss-20b` and `gpt-oss-120b`.

## Evaluation data

40 (abstract, summary) pairs from 40 ArXiv papers (10 topics), in two styles:

| Style | n | Prompt | Purpose |
|---|---|---|---|
| `strict` | 20 | "Two short sentences, use only the abstract" | Mirrors the real pipeline |
| `elaborate` | 20 | "Explain what it does, why it matters, what it could be used for" | Deliberately induces unsupported content |

**Labels.** Each summary is labeled `supported` (every claim is in the abstract) or `unsupported`. The gold labels are the **majority vote of three LLM annotators** (Claude, ChatGPT, OpenCode). Pairwise agreement was 85-92.5% and Fleiss' kappa was 0.77; 7 of 40 rows were split. **The labels were not independently verified by a human annotator.** Final labels: 21 unsupported, 19 supported (strict: 2 unsupported, 18 supported; elaborate: 19 unsupported, 1 supported).

## Results

### Critic quality (positive class = "unsupported", i.e. a hallucination)

| Critic | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| gpt-oss-20b | 0.875 | 0.944 | 0.810 | 0.872 |
| gpt-oss-120b | 0.900 | 0.905 | 0.905 | 0.905 |

By style:

| Critic | Style | TP | FP | FN | TN |
|---|---|---|---|---|---|
| 20b | strict | 0 | 1 | 2 | 17 |
| 20b | elaborate | 17 | 0 | 2 | 1 |
| 120b | strict | 1 | 1 | 1 | 17 |
| 120b | elaborate | 18 | 1 | 1 | 0 |

### Hallucination rate of returned summaries

Share of summaries that are `unsupported` before and after the critic removes the ones it flags:

| Set | No critic | 20b critic | 120b critic |
|---|---|---|---|
| strict (n=20) | 10.0% | 10.5% | 5.6% |
| all (n=40) | 52.5% | 18.2% | 10.5% |

The "all" row is dominated by the `elaborate` set, which was built to induce hallucinations, so the `strict` row is the realistic one. It rests on only **2 hallucinated summaries**, so treat it as an indication, not a conclusion.

![Critic comparison](results/critic_comparison.png)

### Latency and token cost (24 papers, 8 queries)

| Pipeline | Mean latency | Median latency | Mean tokens | Latency overhead | Token overhead |
|---|---|---|---|---|---|
| Single agent (retriever + summarizer) | 6.68 s | 7.33 s | 796 | | |
| + 20b critic | 12.26 s | 14.25 s | 1673 | +83.5% | +110% |
| + 120b critic | 7.51 s | 8.10 s | 1570 | +12.4% | +97% |

On these 24 papers the critics flagged 16.7% (20b) and 12.5% (120b) of strict summaries as unsupported. These are flags, not verified hallucinations.

![Latency](results/latency_cost.png)

## Findings

- Adding a critic roughly **doubles token usage**, because it re-reads the abstract and the summary.
- Both critics reliably catch **blatant additions**, such as a final sentence listing applications the abstract never mentions (17/19 and 18/19 on the `elaborate` set).
- On realistic `strict` summaries the critics are weak. The 20b critic caught 0 of 2 hallucinations; the 120b critic caught 1 of 2. Both missed the case where a summary dropped the hedge "or competitive" from "state-of-the-art or competitive performance".
- The larger critic was slightly better (accuracy 0.90 vs 0.875, recall 0.905 vs 0.810), but the difference is **one or two rows** on 40 examples and is not statistically meaningful.
- Most critic errors fall on rows where the annotators also disagreed, so part of the "error" reflects genuinely borderline cases.

## Limitations

- **Small test set.** 40 summaries, and only 2 real hallucinations among the 20 `strict` ones. Metrics for the `strict` set are very noisy.
- **Labels are LLM-annotated** (majority of three models) and were not verified by a human.
- **Same model family.** Summarizer and critic are both `gpt-oss` models, so the critic is not fully independent.
- **Latency is noisy.** In the first evaluation, the first ~10 calls took ~1 s and later ones ~7 s, which looks like API throttling. In the latency run, the 20b critic (same model as the summarizer) was slower than the 120b critic, possibly because of per-model rate limits. Do not read this as the 120b model being faster.
- **Retrieval quality was not evaluated.** In an early run, a query for "retrieval augmented generation" returned two off-topic papers out of three, because ArXiv search is keyword-based.
- **ROUGE-style metrics are not used here;** verdicts are binary and judged against the abstract only, not the full paper.

## Reproduce

```bash
pip install -r requirements.txt
export GROQ_API_KEY="your_key"

# 1. Run the pipeline on a query
python src/graph_v2.py "retrieval augmented generation"

# 2. Evaluate the critic against the gold labels (20b and 120b)
python src/evaluate_critic.py --data data/gold_labels.csv --critic-model openai/gpt-oss-20b
python src/evaluate_critic.py --data data/gold_labels.csv --critic-model openai/gpt-oss-120b

# 3. Measure latency and token cost
python src/measure_latency.py
```

Model names on Groq change over time; if a model is rejected, list the models available to your key and pass one with `--critic-model`.

## Repository structure

```
src/graph_v1.py            retriever -> summarizer
src/graph_v2.py            retriever -> summarizer -> critic
src/evaluate_critic.py     critic evaluation against gold labels
src/measure_latency.py     latency and token cost
data/gold_labels.csv       40 labeled summaries (label = majority of three LLM annotators)
results/                   metrics (JSON/CSV) and graphs
```

## Next steps

- Add a feedback loop: when the critic flags a summary, send the unsupported claims back to the summarizer and measure the change in hallucination rate.
- Evaluate on a larger set with more real hallucinations and human-verified labels.
- Use a critic from a different model family to reduce shared blind spots.
- Measure retrieval precision on the 10 queries.
