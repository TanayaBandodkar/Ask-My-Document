import json
import re
from src.rag_pipeline import _call_llm, answer_question, compare_papers
from src.retriever import get_retriever

BENCHMARK_CASES = [
    {
        "id": "ckd_splits",
        "mode": "ask",
        "query": "How many training, validation, and testing records are in the CKD dataset?",
        "expected_sources": ["438 Submission.pdf"],
        "must_contain_any": ["1161", "1,161", "249"],
        "expect_abstention": False,
    },
    {
        "id": "ckd_gpu_missing",
        "mode": "ask",
        "query": "What GPU hardware was used to train the CKD model?",
        "expected_sources": [],
        "must_contain_any": ["not stated", "no mention", "cannot be determined"],
        "expect_abstention": True,
    },
    {
        "id": "cross_paper_metrics",
        "mode": "compare",
        "query": "What dataset and evaluation metrics are used?",
        "expected_sources": [
            "438 Submission.pdf",
            "s10489-024-05821-3.pdf",
            "Attention is all u need.pdf",
        ],
        "must_contain_any": ["BLEU", "F1"],
        "expect_abstention": False,
    },
]


def _judge_answer(query: str, answer: str) -> dict:
    judge_prompt = (
        "You are a strict RAG evaluator. Score the response from 1 to 5 on:\n"
        "- faithfulness: Are all factual claims supported by the cited excerpts or properly marked as not stated?\n"
        "- relevancy: Does the response directly address the user's question?\n"
        "Respond ONLY with valid JSON in this exact format:\n"
        '{"faithfulness": 5, "relevancy": 5, "reason": "short explanation"}'
    )
    user_msg = f"{judge_prompt}\n\nQuestion: {query}\n\nResponse:\n{answer}"
    raw, _, _, _ = _call_llm(user_msg, temperature=0.0, max_tokens=400)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    return {"faithfulness": 0, "relevancy": 0, "reason": f"Could not parse judge output: {raw[:120]}"}


def run_eval(cases: list[dict] = BENCHMARK_CASES) -> list[dict]:
    results = []
    for case in cases:
        if case["mode"] == "compare":
            out = compare_papers(case["query"], per_paper_k=3, pool_k=24)
            text = out["comparison"]
            retrieved_files = {s["source"] for s in out["sources"]}
        else:
            out = answer_question(case["query"], k=6)
            text = out["answer"]
            docs = get_retriever(k=6).invoke(case["query"])
            retrieved_files = {d.metadata.get("source", "") for d in docs}

        expected = set(case["expected_sources"])
        if expected:
            hit_rate = len(expected & retrieved_files) / len(expected)
        else:
            hit_rate = 1.0

        lower_text = text.lower()
        keyword_pass = any(k.lower() in lower_text for k in case["must_contain_any"])
        non_empty = len(text.strip()) > 0
        judge = _judge_answer(case["query"], text) if non_empty else {
            "faithfulness": 0,
            "relevancy": 0,
            "reason": "Empty response",
        }

        results.append({
            "id": case["id"],
            "hit_rate": round(hit_rate, 2),
            "keyword_pass": keyword_pass,
            "non_empty": non_empty,
            "faithfulness": judge.get("faithfulness", 0),
            "relevancy": judge.get("relevancy", 0),
            "reason": judge.get("reason", ""),
        })

    return results


if __name__ == "__main__":
    rows = run_eval()
    print(json.dumps(rows, indent=2))
    avg_hit = sum(r["hit_rate"] for r in rows) / len(rows)
    avg_faith = sum(r["faithfulness"] for r in rows) / len(rows)
    avg_rel = sum(r["relevancy"] for r in rows) / len(rows)
    print(f"\nSummary -> Avg Hit Rate: {avg_hit:.2f} | Avg Faithfulness: {avg_faith:.2f}/5 | Avg Relevancy: {avg_rel:.2f}/5")