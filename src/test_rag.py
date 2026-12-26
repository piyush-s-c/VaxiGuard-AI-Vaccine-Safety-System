
"""
VaxiGuard - RAG Retrieval Evaluation

Tests subsection-aware retrieval using the shared
retrieval function from rag_system.py.

Educational demonstration only.
Not intended for real-world medical decisions.
"""

import time
from pathlib import Path

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

from src.rag_system import (
    MODEL_NAME,
    PASSAGE_COLLECTION_NAME,
    retrieve_guidelines,
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_PATH = BASE_DIR / "outputs" / "chroma_store"

OUTPUT_PATH = (
    BASE_DIR / "outputs" / "rag_test_results.csv"
)

TOP_K = 3


# ==========================================
# TEST CASES
# ==========================================

TEST_CASES = [
    {
        "query": "What are the vaccine storage requirements?",
        "section": "Storage and Handling Requirements",
        "subsection": None
    },
    {
        "query": "What are the recommended age-based dosing guidelines?",
        "section": "Dosing Guidance",
        "subsection": "2.2 Age-Banded Reference Doses"
    },
    {
        "query": "What are the absolute contraindications and precautions?",
        "section": "Contraindications and Warnings",
        "subsection": None
    },
    {
        "query": "How long should patients be observed after vaccination?",
        "section": "Contraindications and Warnings",
        "subsection": "3.3 Standard Warnings"
    },
    {
        "query": "How should adverse events be documented?",
        "section": "Adverse Event Documentation",
        "subsection": "4.1 Reporting Thresholds"
    }
]


# ==========================================
# MAIN TESTING FUNCTION
# ==========================================

def main():

    print("\n========== VAXIGUARD RAG TESTING ==========\n")

    if not CHROMA_PATH.exists():

        raise FileNotFoundError(
            "ChromaDB not found. Run rag_system.py first."
        )

    # --------------------------------------
    # CONNECT TO PASSAGE COLLECTION
    # --------------------------------------

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=PASSAGE_COLLECTION_NAME
    )

    print("Database connected successfully!")

    print(
        "Stored subsection passages:",
        collection.count()
    )

    if collection.count() == 0:

        raise ValueError(
            "Subsection retrieval collection is empty."
        )

    # --------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------

    print("\nLoading BGE embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    # --------------------------------------
    # RUN RETRIEVAL TESTS
    # --------------------------------------

    all_results = []
    latencies = []

    successful_tests = 0
    top1_section_matches = 0
    top1_subsection_matches = 0

    print("\n========== RAG RETRIEVAL TESTS ==========")

    for test_number, test_case in enumerate(
        TEST_CASES,
        start=1
    ):

        query = test_case["query"]
        expected_section = test_case["section"]
        expected_subsection = test_case["subsection"]

        print("\n" + "=" * 65)

        print(f"TEST CASE {test_number}")
        print("Query:", query)
        print("Expected section:", expected_section)

        if expected_subsection:

            print(
                "Expected subsection:",
                expected_subsection
            )

        try:

            retrieved, latency = retrieve_guidelines(
                collection,
                model,
                query,
                top_k=TOP_K
            )

            latencies.append(latency)

            if not retrieved:

                raise ValueError(
                    "No passages were retrieved."
                )

            print("\nRetrieved passages:")

            test_section_match = False
            test_subsection_match = False

            for rank, item in enumerate(
                retrieved,
                start=1
            ):

                retrieved_section = item["section"]
                retrieved_subsection = item["subsection"]
                distance = item["distance"]
                document = item["text"]

                section_match = (
                    retrieved_section == expected_section
                )

                subsection_match = (
                    expected_subsection is None
                    or retrieved_subsection == expected_subsection
                )

                if section_match:

                    test_section_match = True

                if section_match and subsection_match:

                    test_subsection_match = True

                if rank == 1 and section_match:

                    top1_section_matches += 1

                if (
                    rank == 1
                    and expected_subsection is not None
                    and subsection_match
                ):

                    top1_subsection_matches += 1

                print(f"\nResult {rank}")

                print("Section:", retrieved_section)

                print(
                    "Subsection:",
                    retrieved_subsection
                )

                print(
                    "Cosine distance:",
                    round(distance, 4)
                )

                print(
                    "Expected section match:",
                    section_match
                )

                print(
                    "Expected subsection match:",
                    subsection_match
                )

                print("Text:", document[:500])

                all_results.append({
                    "test_number": test_number,
                    "query": query,
                    "expected_section": expected_section,
                    "expected_subsection": (
                        expected_subsection or "Any"
                    ),
                    "retrieved_section": retrieved_section,
                    "retrieved_subsection": retrieved_subsection,
                    "rank": rank,
                    "distance": round(distance, 6),
                    "section_match": section_match,
                    "subsection_match": subsection_match,
                    "retrieved_text": document,
                    "manual_relevance_review": "Pending manual review"
                })

            # ----------------------------------
            # TEST SUCCESS CRITERIA
            # ----------------------------------

            if test_section_match and test_subsection_match:

                successful_tests += 1

            print("\nRetrieval latency:", round(latency, 4), "seconds")

            print(
                "Expected section found:",
                test_section_match
            )

            print(
                "Expected subsection found:",
                test_subsection_match
            )

            print(
                "Test status:",
                "PASSED"
                if test_section_match and test_subsection_match
                else "FAILED"
            )

        except Exception as error:

            print("\nTest failed:", error)

            all_results.append({
                "test_number": test_number,
                "query": query,
                "expected_section": expected_section,
                "expected_subsection": (
                    expected_subsection or "Any"
                ),
                "retrieved_section": "Error",
                "retrieved_subsection": "Error",
                "rank": 0,
                "distance": None,
                "section_match": False,
                "subsection_match": False,
                "retrieved_text": str(error),
                "manual_relevance_review": "Test failed"
            })

    # ==========================================
    # SAVE CSV RESULTS
    # ==========================================

    print("\n========== SAVING TEST RESULTS ==========")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("Test results saved successfully!")
    print("Location:", OUTPUT_PATH)

    # ==========================================
    # TEST SUMMARY
    # ==========================================

    print("\n========== TEST SUMMARY ==========")

    print("Total test queries:", len(TEST_CASES))

    print(
        "Successful retrieval tests:",
        successful_tests
    )

    print(
        "Top-1 expected section matches:",
        top1_section_matches
    )

    print(
        "Top-1 expected subsection matches:",
        top1_subsection_matches
    )

    print(
        "Total retrieved passages:",
        len(all_results)
    )

    average_latency = (
        sum(latencies) / len(latencies)
        if latencies else 0
    )

    print(
        "Average retrieval latency:",
        round(average_latency, 4),
        "seconds"
    )

    print(
        "Target latency: Greater than 0 and less than 5 seconds"
    )

    latency_passed = (
        0 < average_latency < 5
        and len(latencies) == len(TEST_CASES)
    )

    print(
        "Latency target:",
        "PASSED" if latency_passed else "FAILED"
    )

    print(
        "\nAutomated retrieval tests:",
        "PASSED"
        if successful_tests == len(TEST_CASES)
        else "REQUIRES IMPROVEMENT"
    )

    print(
        "\nManual relevance review is still required."
    )

    print("\nRAG testing completed!")

    print(
        "\nDISCLAIMER: Educational project only. "
        "Not intended for medical decisions."
    )


if __name__ == "__main__":

    main()
