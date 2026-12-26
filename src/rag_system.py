
"""
VaxiGuard - Educational AI Report Generator
Module 3: Token-Aware RAG System

Parent chunks:
- 300-500 tokens
- 50-token overlap

Retrieval passages:
- Subsection-aware
- Independently embedded
- Used for accurate guideline retrieval

Educational demonstration only.
Not intended for real-world medical decisions.
"""

import re
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

GUIDELINE_PATH = BASE_DIR / "data" / "mrna_safety_guidelines.txt"
CHROMA_PATH = BASE_DIR / "outputs" / "chroma_store"

COLLECTION_NAME = "vaxiguard_safety_guidelines"
PASSAGE_COLLECTION_NAME = "vaxiguard_guideline_passages"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

MIN_CHUNK_SIZE = 300
MAX_CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

TOP_K = 3

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

SECTION_NAMES = {
    "1": "Storage and Handling Requirements",
    "2": "Dosing Guidance",
    "3": "Contraindications and Warnings",
    "4": "Adverse Event Documentation",
}


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# HEADING DETECTION
# ==========================================

def is_heading_line(line):

    stripped = line.strip()

    if not stripped:
        return False

    clean_line = re.sub(
        r"^#{1,6}\s*",
        "",
        stripped
    ).strip()

    return bool(
        re.match(
            r"^Section\s+[1-4]\s*[:.)-]",
            clean_line,
            re.IGNORECASE
        )
        or re.match(r"^[1-4]\.\d+\s+", clean_line)
        or re.match(
            r"^Important Project Disclaimer\s*$",
            clean_line,
            re.IGNORECASE
        )
    )


def is_heading_only(text):

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    return not lines or all(
        is_heading_line(line)
        for line in lines
    )


# ==========================================
# SPLIT DOCUMENT INTO SUBSECTIONS
# ==========================================

def split_document(text):

    sections = []

    current_section = "General Safety Guidelines"
    current_subsection = "General Information"
    current_lines = []

    def save_current():

        content = "\n".join(current_lines).strip()

        if not content:
            return

        content_lines = [
            line
            for line in content.splitlines()
            if not is_heading_line(line)
        ]

        content = "\n".join(content_lines).strip()

        if content:

            sections.append({
                "section": current_section,
                "subsection": current_subsection,
                "text": content,
            })

    for line in text.splitlines():

        clean_line = re.sub(
            r"^#{1,6}\s*",
            "",
            line.strip()
        ).strip()

        main_match = re.match(
            r"^Section\s+([1-4])\s*[:.)-]\s*(.*?)\s*$",
            clean_line,
            re.IGNORECASE
        )

        subsection_match = re.match(
            r"^([1-4]\.\d+)\s+(.+?)\s*$",
            clean_line
        )

        disclaimer_match = re.match(
            r"^Important Project Disclaimer\s*$",
            clean_line,
            re.IGNORECASE
        )

        if main_match:

            save_current()

            current_section = SECTION_NAMES[
                main_match.group(1)
            ]

            current_subsection = current_section
            current_lines = []

        elif disclaimer_match:

            save_current()

            current_section = "General Safety Guidelines"
            current_subsection = "Project Disclaimer"
            current_lines = []

        elif subsection_match:

            save_current()

            current_subsection = (
                subsection_match.group(1)
                + " "
                + subsection_match.group(2)
            )

            current_lines = []

        elif is_heading_line(line):

            continue

        else:

            current_lines.append(line)

    save_current()

    return sections


# ==========================================
# TOKEN COUNT
# ==========================================

def count_tokens(text, tokenizer):

    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False
        )
    )


# ==========================================
# BUILD DOCUMENT TOKEN STREAM
# ==========================================

def build_document_tokens(section_data, tokenizer):

    parts = []
    block_ranges = []
    current_position = 0

    for item in section_data:

        content = item["text"].strip()

        if not content or is_heading_only(content):
            continue

        block = (
            f"Section: {item['section']}\n"
            f"Subsection: {item['subsection']}\n"
            f"{content}"
        )

        if parts:

            separator = "\n\n"
            parts.append(separator)
            current_position += len(separator)

        char_start = current_position

        parts.append(block)
        current_position += len(block)

        block_ranges.append({
            "char_start": char_start,
            "char_end": current_position,
            "section": item["section"],
            "subsection": item["subsection"],
        })

    full_text = "".join(parts)

    encoded = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    section_ranges = []

    for item in block_ranges:

        matching_tokens = [
            index
            for index, (start, end) in enumerate(offsets)
            if (
                start < item["char_end"]
                and end > item["char_start"]
            )
        ]

        if matching_tokens:

            section_ranges.append({
                "start": matching_tokens[0],
                "end": matching_tokens[-1] + 1,
                "section": item["section"],
                "subsection": item["subsection"],
            })

    return token_ids, section_ranges


# ==========================================
# CALCULATE PARENT CHUNK WINDOWS
# ==========================================

def calculate_chunk_windows(total_tokens):

    if total_tokens < MIN_CHUNK_SIZE:

        raise ValueError(
            f"Document contains only {total_tokens} tokens. "
            f"At least {MIN_CHUNK_SIZE} are required."
        )

    if total_tokens <= MAX_CHUNK_SIZE:

        return [(0, total_tokens)]

    step_size = MAX_CHUNK_SIZE - CHUNK_OVERLAP

    chunk_count = (
        total_tokens - CHUNK_OVERLAP + step_size - 1
    ) // step_size

    total_window_tokens = (
        total_tokens
        + (chunk_count - 1) * CHUNK_OVERLAP
    )

    chunk_size = (
        total_window_tokens + chunk_count - 1
    ) // chunk_count

    if not MIN_CHUNK_SIZE <= chunk_size <= MAX_CHUNK_SIZE:

        raise ValueError(
            "Unable to calculate valid parent chunk sizes."
        )

    windows = []
    start = 0

    for index in range(chunk_count):

        if index == chunk_count - 1:
            end = total_tokens
        else:
            end = min(start + chunk_size, total_tokens)

        windows.append((start, end))
        start += chunk_size - CHUNK_OVERLAP

    return windows


# ==========================================
# CREATE PARENT CHUNKS
# ==========================================

def create_chunks(section_data, tokenizer):

    token_ids, section_ranges = build_document_tokens(
        section_data,
        tokenizer
    )

    if not token_ids:

        raise ValueError(
            "No document tokens were generated."
        )

    windows = calculate_chunk_windows(
        len(token_ids)
    )

    chunks = []

    for index, (start, end) in enumerate(windows):

        chunk_token_ids = token_ids[start:end]

        chunk_text = tokenizer.decode(
            chunk_token_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        ).strip()

        token_count = len(chunk_token_ids)

        if not MIN_CHUNK_SIZE <= token_count <= MAX_CHUNK_SIZE:

            raise ValueError(
                f"Parent chunk {index + 1} has invalid size: "
                f"{token_count}"
            )

        chunk_sections = []
        chunk_subsections = []

        for item in section_ranges:

            if item["start"] < end and item["end"] > start:

                if item["section"] not in chunk_sections:
                    chunk_sections.append(item["section"])

                if item["subsection"] not in chunk_subsections:
                    chunk_subsections.append(item["subsection"])

        overlap = 0

        if index > 0:

            previous_start, previous_end = windows[index - 1]

            overlap = max(
                0,
                min(previous_end, end)
                - max(previous_start, start)
            )

        chunks.append({
            "text": chunk_text,
            "section": " | ".join(chunk_sections),
            "subsection": " | ".join(chunk_subsections),
            "token_count": token_count,
            "start": start,
            "end": end,
            "overlap": overlap,
        })

    return chunks


# ==========================================
# CREATE SUBSECTION RETRIEVAL PASSAGES
# ==========================================

def create_retrieval_passages(section_data):

    passages = []

    for item in section_data:

        content = item["text"].strip()

        if not content or is_heading_only(content):
            continue

        passage_text = (
            f"Section: {item['section']}\n"
            f"Subsection: {item['subsection']}\n"
            f"{content}"
        )

        passages.append({
            "text": passage_text,
            "section": item["section"],
            "subsection": item["subsection"],
        })

    if not passages:

        raise ValueError(
            "No subsection retrieval passages were created."
        )

    return passages


# ==========================================
# SHARED RETRIEVAL FUNCTION
# ==========================================

def retrieve_guidelines(
    collection,
    embedding_model,
    query,
    top_k=TOP_K
):

    if not query or not query.strip():

        raise ValueError(
            "Retrieval query cannot be empty."
        )

    if collection.count() == 0:

        raise ValueError(
            "Retrieval collection is empty."
        )

    query_embedding = embedding_model.encode(
        [QUERY_PREFIX + query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    start_time = time.perf_counter()

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count()),
        where={"text_type": "passage"},
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    latency = time.perf_counter() - start_time

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):

        retrieved.append({
            "text": document,
            "section": metadata.get(
                "section",
                "Unknown section"
            ),
            "subsection": metadata.get(
                "subsection",
                "Unknown subsection"
            ),
            "distance": float(distance),
        })

    return retrieved, latency


# ==========================================
# MAIN RAG SYSTEM
# ==========================================

def main():

    print("\n========== VAXIGUARD RAG SYSTEM ==========\n")

    print("Loading safety guidelines...")

    if not GUIDELINE_PATH.exists():

        raise FileNotFoundError(
            f"Guideline file not found: {GUIDELINE_PATH}"
        )

    text = clean_text(
        GUIDELINE_PATH.read_text(encoding="utf-8")
    )

    print("Guideline characters:", len(text))

    print("\nSplitting document into subsections...")

    sections = split_document(text)

    retrieval_sections = [
        item
        for item in sections
        if not (
            item["section"] == "General Safety Guidelines"
            and item["subsection"] in [
                "General Information",
                "Project Disclaimer",
            ]
        )
    ]

    if not retrieval_sections:

        raise ValueError(
            "No eligible guideline sections were found."
        )

    print("Subsections retained:", len(retrieval_sections))

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    tokenizer = model.tokenizer

    print("Embedding model loaded successfully!")
    print("Model maximum sequence length:", model.max_seq_length)

    usable_limit = (
        model.max_seq_length
        - tokenizer.num_special_tokens_to_add(pair=False)
    )

    if usable_limit < MAX_CHUNK_SIZE:

        raise ValueError(
            "Embedding model cannot safely support the "
            "configured parent chunk size."
        )

    # --------------------------------------
    # CREATE AND VALIDATE PARENT CHUNKS
    # --------------------------------------

    print("\nCreating parent chunks...")

    chunks = create_chunks(
        retrieval_sections,
        tokenizer
    )

    print("\n========== PARENT CHUNK VALIDATION ==========")

    for index, chunk in enumerate(chunks, start=1):

        print(
            f"\nParent chunk {index}: "
            f"{chunk['token_count']} tokens"
        )

        print("Sections:", chunk["section"])
        print("Subsections:", chunk["subsection"])
        print("Overlap:", chunk["overlap"])

    for index, chunk in enumerate(chunks):

        if not MIN_CHUNK_SIZE <= chunk["token_count"] <= MAX_CHUNK_SIZE:

            raise ValueError(
                f"Invalid parent chunk size at index {index}."
            )

        if index > 0 and chunk["overlap"] != CHUNK_OVERLAP:

            raise ValueError(
                f"Invalid overlap at parent chunk {index + 1}."
            )

    print("\nParent chunk size and overlap validation passed!")

    # --------------------------------------
    # CREATE SUBSECTION PASSAGES
    # --------------------------------------

    print("\nCreating subsection retrieval passages...")

    passages = create_retrieval_passages(
        retrieval_sections
    )

    for index, passage in enumerate(passages, start=1):

        passage_tokens = count_tokens(
            passage["text"],
            tokenizer
        )

        if passage_tokens >= usable_limit:

            raise ValueError(
                f"Passage {index} exceeds the model's "
                "safe embedding input limit."
            )

        print(
            f"Passage {index}: "
            f"{passage['section']} | "
            f"{passage['subsection']} | "
            f"{passage_tokens} tokens"
        )

    # --------------------------------------
    # GENERATE PARENT EMBEDDINGS
    # --------------------------------------

    print("\nGenerating parent chunk embeddings...")

    parent_documents = [
        chunk["text"]
        for chunk in chunks
    ]

    parent_embeddings = model.encode(
        parent_documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    parent_metadata = []

    for index, chunk in enumerate(chunks):

        parent_metadata.append({
            "source": "mrna_safety_guidelines.txt",
            "chunk_index": index,
            "section": chunk["section"],
            "subsection": chunk["subsection"],
            "token_count": chunk["token_count"],
            "text_type": "content",
        })

    # --------------------------------------
    # GENERATE PASSAGE EMBEDDINGS
    # --------------------------------------

    print("\nGenerating subsection passage embeddings...")

    passage_documents = [
        passage["text"]
        for passage in passages
    ]

    passage_embeddings = model.encode(
        passage_documents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    passage_metadata = []

    for index, passage in enumerate(passages):

        passage_metadata.append({
            "source": "mrna_safety_guidelines.txt",
            "passage_index": index,
            "section": passage["section"],
            "subsection": passage["subsection"],
            "text_type": "passage",
        })

    # --------------------------------------
    # CONNECT TO CHROMADB
    # --------------------------------------

    print("\nConnecting to ChromaDB...")

    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # --------------------------------------
    # REBUILD BOTH COLLECTIONS
    # --------------------------------------

    existing_collections = {
        item.name
        for item in client.list_collections()
    }

    for collection_name in [
        COLLECTION_NAME,
        PASSAGE_COLLECTION_NAME
    ]:

        if collection_name in existing_collections:

            client.delete_collection(
                name=collection_name
            )

            print(
                "Deleted previous collection:",
                collection_name
            )

    parent_collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    passage_collection = client.create_collection(
        name=PASSAGE_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # --------------------------------------
    # STORE PARENT CHUNKS
    # --------------------------------------

    parent_collection.add(
        ids=[
            f"guideline_chunk_{index}"
            for index in range(len(chunks))
        ],
        documents=parent_documents,
        embeddings=parent_embeddings.tolist(),
        metadatas=parent_metadata
    )

    # --------------------------------------
    # STORE SUBSECTION PASSAGES
    # --------------------------------------

    passage_collection.add(
        ids=[
            f"guideline_passage_{index}"
            for index in range(len(passages))
        ],
        documents=passage_documents,
        embeddings=passage_embeddings.tolist(),
        metadatas=passage_metadata
    )

    print("\n========== DATABASE VALIDATION ==========")

    print(
        "Parent chunks stored:",
        parent_collection.count()
    )

    print(
        "Subsection passages stored:",
        passage_collection.count()
    )

    if parent_collection.count() != len(chunks):

        raise ValueError(
            "Parent collection count mismatch."
        )

    if passage_collection.count() != len(passages):

        raise ValueError(
            "Passage collection count mismatch."
        )

    # --------------------------------------
    # TEST SHARED RETRIEVAL
    # --------------------------------------

    print("\n========== SEMANTIC RETRIEVAL TEST ==========")

    test_query = (
        "What are the vaccine storage requirements?"
    )

    retrieved, latency = retrieve_guidelines(
        passage_collection,
        model,
        test_query,
        top_k=TOP_K
    )

    print("Query:", test_query)
    print("Retrieved passages:", len(retrieved))
    print("Retrieval latency:", round(latency, 4), "seconds")

    for index, item in enumerate(retrieved, start=1):

        print(f"\nResult {index}")
        print("Section:", item["section"])
        print("Subsection:", item["subsection"])
        print("Distance:", round(item["distance"], 4))
        print("Text:", item["text"][:400])

    print("\n========== RAG SYSTEM COMPLETED ==========")

    print(
        "\nDISCLAIMER: Educational project only. "
        "Not intended for medical decisions."
    )


if __name__ == "__main__":
    main()