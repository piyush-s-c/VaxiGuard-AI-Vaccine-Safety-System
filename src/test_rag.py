
import time
from pathlib import Path

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

CHROMA_PATH = BASE_DIR / "outputs" / "chroma_store"

OUTPUT_PATH = BASE_DIR / "outputs" / "rag_test_results.csv"

COLLECTION_NAME = "vaxiguard_safety_guidelines"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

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
        "subsection": None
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
        "subsection": None
    }
]


# ==========================================
# CREATE METADATA FILTER
# ==========================================

def create_metadata_filter(section, subsection=None):

    conditions = [
        {"section": section},
        {"text_type": "content"}
    ]

    if subsection:

        conditions.append({
            "subsection": subsection
        })

    return {
        "$and": conditions
    }


# ==========================================
# MAIN TESTING FUNCTION
# ==========================================

def main():

    print("\n========== VAXIGUARD RAG TESTING ==========\n")

    # Connect database

    if not CHROMA_PATH.exists():

        raise FileNotFoundError(
            "ChromaDB not found. Run rag_system.py first."
        )

    print("Connecting to ChromaDB...")

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    print("Database connected successfully!")
    print("Stored chunks:", collection.count())

    # Load model

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    all_results = []
    latencies = []

    # Run tests

    print("\n========== RAG RETRIEVAL TESTS ==========")

    for test_number, test_case in enumerate(
        TEST_CASES,
        start=1
    ):

        query = test_case["query"]
        expected_section = test_case["section"]
        expected_subsection = test_case["subsection"]

        print("\n" + "=" * 60)
        print(f"TEST CASE {test_number}")
        print("Query:", query)
        print("Expected section:", expected_section)

        if expected_subsection:

            print("Expected subsection:", expected_subsection)

        try:

            # Query embedding

            query_embedding = model.encode(
                [query],
                convert_to_numpy=True
            )

            # Metadata filter

            metadata_filter = create_metadata_filter(
                expected_section,
                expected_subsection
            )

            # Count matching chunks

            available = collection.get(
                where=metadata_filter,
                include=["metadatas"]
            )

            available_count = len(available["ids"])

            if available_count == 0:

                print("No matching chunks found.")

                all_results.append({
                    "test_number": test_number,
                    "query": query,
                    "expected_section": expected_section,
                    "expected_subsection": expected_subsection or "Any",
                    "retrieved_section": "No results",
                    "retrieved_subsection": "No results",
                    "rank": 0,
                    "distance": None,
                    "section_match": False,
                    "subsection_match": False,
                    "retrieved_text": "",
                    "manual_relevance_review": "No matching chunks"
                })

                continue

            number_to_retrieve = min(
                TOP_K,
                available_count
            )

            # Retrieve documents

            start_time = time.perf_counter()

            results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=number_to_retrieve,
                where=metadata_filter
            )

            latency = time.perf_counter() - start_time

            latencies.append(latency)

            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            print("\nRetrieved Documents:")

            for rank, document in enumerate(
                documents,
                start=1
            ):

                metadata = metadatas[rank - 1]

                retrieved_section = metadata["section"]
                retrieved_subsection = metadata["subsection"]

                distance = distances[rank - 1]

                print(f"\nResult {rank}:")
                print("Section:", retrieved_section)
                print("Subsection:", retrieved_subsection)
                print("Distance:", round(distance, 4))
                print(document)

                all_results.append({
                    "test_number": test_number,
                    "query": query,
                    "expected_section": expected_section,
                    "expected_subsection": expected_subsection or "Any",
                    "retrieved_section": retrieved_section,
                    "retrieved_subsection": retrieved_subsection,
                    "rank": rank,
                    "distance": round(distance, 6),
                    "section_match": (
                        retrieved_section == expected_section
                    ),
                    "subsection_match": (
                        expected_subsection is None
                        or retrieved_subsection == expected_subsection
                    ),
                    "retrieved_text": document,
                    "manual_relevance_review": "Pending manual review"
                })

            print(
                "\nRetrieval latency:",
                round(latency, 4),
                "seconds"
            )

        except Exception as error:

            print("\nTest failed:", error)

            all_results.append({
                "test_number": test_number,
                "query": query,
                "expected_section": expected_section,
                "expected_subsection": expected_subsection or "Any",
                "retrieved_section": "Error",
                "retrieved_subsection": "Error",
                "rank": 0,
                "distance": None,
                "section_match": False,
                "subsection_match": False,
                "retrieved_text": str(error),
                "manual_relevance_review": "Test failed"
            })

    # Save CSV

    print("\n========== SAVING TEST RESULTS ==========")

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("Test results saved successfully!")
    print("Location:", OUTPUT_PATH)

    # Summary

    print("\n========== TEST SUMMARY ==========")

    print("Total test queries:", len(TEST_CASES))
    print("Total retrieved chunks:", len(all_results))

    average_latency = (
        sum(latencies) / len(latencies)
        if latencies else 0
    )

    print(
        "Average retrieval latency:",
        round(average_latency, 4),
        "seconds"
    )

    print("Target latency: Less than 5 seconds")

    print(
        "Latency target:",
        "PASSED" if average_latency < 5 else "FAILED"
    )

    print("\nManual relevance review is still required.")

    print("\nRAG testing completed!")

    print(
        "\nDISCLAIMER: Educational project only. "
        "Not intended for medical decisions."
    )


if __name__ == "__main__":
    main()
