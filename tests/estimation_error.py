"""
Reproducible token-estimation error report.

Runs `estimate_tokens` against 10 sample prompts and compares against the
mock LLM's own token counter (the ground truth for this project). Prints a
Markdown table so it can be pasted straight into design_doc.md.

Usage:
    python -m tests.estimation_error
"""
from proxy.token_estimator import estimate_tokens
from mock_llm.main import count_tokens

SAMPLES = [
    "Hello, how are you today?",
    "The quick brown fox jumps over the lazy dog.",
    "def calculate_total(items): return sum(item.price for item in items)",
    '{"name": "Alice", "age": 30, "active": true}',
    "Explain quantum entanglement in simple terms for a beginner.",
    "import numpy as np\nx = np.array([1,2,3])\nprint(x.sum())",
    "userId, firstName, lastName = get_user_details(request)",
    "A" * 50,
    "supercalifragilisticexpialidocious",
    "What is 2+2? Also compute 15*37 and print the JSON result.",
]


def main() -> None:
    print("| # | Text | Estimated | Actual | Error % |")
    print("|---|---|---:|---:|---:|")
    rows = []
    for i, text in enumerate(SAMPLES, 1):
        est = estimate_tokens(text)
        act = count_tokens(text)
        err = abs(est - act) / act * 100 if act else 0.0
        rows.append((i, text, est, act, err))
        display = text if len(text) <= 55 else text[:52] + "..."
        display = display.replace("\n", "\\n").replace("|", "\\|")
        print(f"| {i} | `{display}` | {est} | {act} | {err:.1f}% |")

    avg = sum(r[4] for r in rows) / len(rows)
    worst = max(rows, key=lambda r: r[4])
    print(f"\n**Average error:** {avg:.1f}%")
    print(f"**Worst case:** sample #{worst[0]} (`{worst[1][:40]}...`) — "
          f"estimated {worst[2]}, actual {worst[3]}, error {worst[4]:.1f}%")


if __name__ == "__main__":
    main()
