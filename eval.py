
import re
from collections import Counter

from main import prepare_database
from src.embedding import load_embedding_model
from src.hybrid_search import build_bm25_index
from src.assistant import answer_question


# Evaluation settings
F1_THRESHOLD = 0.50

TEST_CASES = [
    {
        "question": "What is F1 score?",
        "expected": "The F1 score is the harmonic mean of precision and recall.",
        "expected_file": "machine_learning_basics.pdf",
        "expected_page": 2,
        "type": "answerable"
    },
    {
        "question": "What does GROUP BY do?",
        "expected": "GROUP BY creates groups for aggregate calculations in SQL.",
        "expected_file": "sql_fundamentals.pdf",
        "expected_page": 1,
        "type": "answerable"
    },
    {
        "question": "What is a dictionary in Python?",
        "expected": "A dictionary stores key-value pairs and is useful for representing structured records.",
        "expected_file": "python_basics.pdf",
        "expected_page": 1,
        "type": "answerable"
    },
    {
        "question": "What is supervised learning?",
        "expected": "Supervised learning uses labelled examples where the target answer is known.",
        "expected_file": "machine_learning_basics.pdf",
        "expected_page": 1,
        "type": "answerable"
    },
    {
        "question": "What is overfitting?",
        "expected": "Overfitting occurs when a model learns training details or noise too closely and performs poorly on new data.",
        "expected_file": "machine_learning_basics.pdf",
        "expected_page": 1,
        "type": "answerable"
    },
    {
        "question": "What is a function in Python?",
        "expected": "A function is a reusable block of code. Parameters receive input values and return sends a result back to the caller.",
        "expected_file": "python_basics.pdf",
        "expected_page": 1,
        "type": "answerable"
    },
    {
        "question": "What does INNER JOIN do?",
        "expected": "An INNER JOIN returns matching rows from two or more tables.",
        "expected_file": "sql_fundamentals.pdf",
        "expected_page": 1,
        "type": "answerable"
    },
    {
        "question": "What is Java?",
        "expected": "Not found in the notes.",
        "type": "unanswerable"
    },
    {
        "question": "What is JavaScript?",
        "expected": "Not found in the notes.",
        "type": "unanswerable"
    },
    {
        "question": "What is blockchain?",
        "expected": "Not found in the notes.",
        "type": "unanswerable"
    }
]


def normalize(text):
    """Remove citations and punctuation, then lowercase."""
    text = re.sub(r"\[S\d+\]", "", text)
    return re.findall(r"\b\w+\b", text.lower())


def calculate_f1(expected, predicted):
    """Calculate token-level precision, recall and F1."""

    expected_tokens = normalize(expected)
    predicted_tokens = normalize(predicted)

    if not expected_tokens or not predicted_tokens:
        return 0.0

    expected_counts = Counter(expected_tokens)
    predicted_counts = Counter(predicted_tokens)

    common = sum(
        (expected_counts & predicted_counts).values()
    )

    if common == 0:
        return 0.0

    precision = common / len(predicted_tokens)
    recall = common / len(expected_tokens)

    return 2 * precision * recall / (precision + recall)


def check_source(sources, expected_file, expected_page):
    """Check whether the expected PDF and page were cited."""

    for source in sources:
        if (
            source["filename"] == expected_file
            and source["page"] == expected_page
        ):
            return True

    return False


def run_evaluation():

    print("\nLOADING PDF STUDY ASSISTANT")
    model = load_embedding_model()

    index, chunks = prepare_database(model)

    print("\nBUILDING BM25 INDEX")
    bm25 = build_bm25_index(chunks)

    print("\nSTARTING EVALUATION")
    print("=" * 65)

    results = []
    answerable_f1_scores = []

    for number, test in enumerate(TEST_CASES, start=1):

        question = test["question"]

        print(f"\nTest {number}/10: {question}")

        try:
            answer, sources = answer_question(
                question, index, chunks, bm25, model
            )

            print("\nDEBUG - Retrieved sources:")

            for source in sources:
                print(
                    f"File: {source['filename']} | "
                    f"Page: {source['page']}"
                )

        except (RuntimeError, KeyError, ValueError) as error:
            print("Error:", error)
            answer = ""
            sources = []

        if test["type"] == "answerable":

            f1 = calculate_f1(
                test["expected"], answer
            )

            source_ok = check_source(
                sources,
                test["expected_file"],
                test["expected_page"]
            )

            passed = (
                f1 >= F1_THRESHOLD
                and source_ok
            )

            answerable_f1_scores.append(f1)

            print(f"F1 Score: {f1:.2f}")
            print(f"Expected source found: {source_ok}")

        else:

            passed = (
                answer.strip().lower()
                == "not found in the notes."
                and len(sources) == 0
            )

            f1 = None
            print("Correctly rejected:", passed)

        status = "PASS" if passed else "FAIL"

        print("Assistant:", answer)
        print("Result:", status)

        results.append(passed)

    # Final evaluation report
    print("\n" + "=" * 65)
    print("FINAL EVALUATION REPORT")
    print("=" * 65)

    total = len(TEST_CASES)
    passed_count = sum(results)
    failed_count = total - passed_count

    avg_f1 = (
        sum(answerable_f1_scores)
        / len(answerable_f1_scores)
    )

    print(f"Total questions: {total}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {failed_count}")
    print(f"Average answer F1: {avg_f1:.2f}")

    print(
        f"Overall result: "
        f"{'PASS' if failed_count == 0 else 'FAIL'}"
    )


if __name__ == "__main__":
    run_evaluation()
