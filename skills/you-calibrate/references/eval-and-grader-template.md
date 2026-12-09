# Language-Agnostic Eval & Grader Template for `you-calibrate`

Use this schema and grader contract from **any language or agent framework** (Python, TypeScript, Go, Rust, Ruby) to produce clean, zero-leakage `rollouts[]` for `you-calibrate`.

---

## 1. Anti-Leakage Task Manifest (`tasks.jsonl`)

Assign each evaluation task a deterministic `split` (`"discovery"` vs. `"holdout"`) before running rollouts. **Never pass `"holdout"` rollouts to `you-calibrate`.**

```json
{"id":"task-001","split":"discovery","prompt":"What was NVIDIA's FY2025 Data Center revenue in USD billions per its 10-K?","grader":{"kind":"exact_fact","must_contain":["115.2"],"require_citation_domain":"sec.gov"}}
{"id":"task-002","split":"holdout","prompt":"List the primary endpoint result and NCT ID for trial NCT04368728.","grader":{"kind":"rubric","criteria":["States NCT04368728","Reports primary efficacy endpoint accurately","Cites clinicaltrials.gov or peer-reviewed publication"]}}
```

---

## 2. Rollout Trace Record (`rollout.json`)

Have your harness log one JSON object per completed Discovery task matching `you-calibrate`'s `rollouts[]` schema:

```json
{
  "task_id": "task-001",
  "task_passed": true,
  "turns_used": 5,
  "max_turns": 15,
  "cited_urls": [
    "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm"
  ],
  "tool_calls": [
    {
      "tool": "reflex-search",
      "arguments": {
        "intent": "Find NVIDIA FY2025 Form 10-K Data Center segment revenue",
        "round": 1,
        "sub_queries": [{ "query": "NVIDIA FY2025 10-K Data Center revenue site:sec.gov" }]
      },
      "result": {
        "evidence": [
          {
            "kind": "web_highlight",
            "url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm",
            "title": "NVIDIA FY2025 Form 10-K",
            "snippet": "Data Center revenue for fiscal 2025 was $115,186 million...",
            "worth_reading": true
          }
        ]
      }
    },
    {
      "tool": "reflex-extract",
      "arguments": {
        "round": 2,
        "requests": [
          {
            "url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm",
            "document_intent": "Extract exact FY2025 Data Center segment revenue table"
          }
        ]
      },
      "result": {
        "results": [
          {
            "url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm",
            "title": "NVIDIA FY2025 Form 10-K",
            "markdown": "| Segment | FY2025 ($M) |\n| Data Center | $115,186 |",
            "intent_match_score": 0.91,
            "meets_intent": true
          }
        ]
      }
    }
  ]
}
```

---

## 3. Minimal Grader Template (Deterministic + Blinded Rubric Judge)

Always prefer **deterministic grading** where exact entities/numbers exist, and **blinded rubric grading** (using a judge model distinct from the evaluated agent model, with tool traces stripped so the judge grades only final output quality + URL provenance) for open-ended synthesis:

```python
import json, re
from urllib.parse import urlparse

URL_RE = re.compile(r"https?://[^\s<>)\"'\]]+")

def extract_cited_urls(answer_text: str, retrieved_urls: set[str]) -> list[str]:
    """Keep only cited URLs that actually appeared in reflex-search / reflex-extract."""
    found = [u.rstrip(".,;:!?)") for u in URL_RE.findall(answer_text)]
    return [u for u in dict.fromkeys(found) if u in retrieved_urls]

def grade_rollout(task: dict, final_answer: str, retrieved_urls: set[str], judge_fn=None) -> tuple[bool, list[str]]:
    cited = extract_cited_urls(final_answer, retrieved_urls)
    spec = task["grader"]

    if spec["kind"] == "exact_fact":
        low = final_answer.lower()
        facts_ok = all(tok.lower() in low for tok in spec.get("must_contain", []))
        req_dom = spec.get("require_citation_domain")
        dom_ok = (not req_dom) or any(req_dom in urlparse(u).netloc.lower() for u in cited)
        return (facts_ok and dom_ok), cited

    if spec["kind"] == "rubric" and judge_fn is not None:
        # Blinded judge receives ONLY (task["prompt"], spec["criteria"], final_answer)
        passed = bool(judge_fn(task["prompt"], spec["criteria"], final_answer))
        return (passed and len(cited) > 0), cited

    return False, cited
```

---

## 4. Option (B): Pre-Labeled Structured `items[]` (Low-Level Escape Hatch)

If your evaluation pipeline already computes counterfactual or citation-verified labels per item, pass `items[]` directly (still formatted into canonical S1 states server-side—never hand-build raw `st.z` strings):

```json
{
  "base_adapter": "qwen4-max",
  "items": [
    {
      "kind": "search_hit",
      "intent": "Find NVIDIA FY2025 Form 10-K Data Center segment revenue",
      "sub_query": "NVIDIA FY2025 10-K Data Center revenue site:sec.gov",
      "url": "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm",
      "title": "NVIDIA FY2025 Form 10-K",
      "snippet": "Data Center revenue for fiscal 2025 was $115,186 million...",
      "native_rank": 1,
      "outcome": true
    }
  ]
}
```
