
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
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 500
TOP_K = 3


# ==========================================
# SECTION DEFINITIONS
# ==========================================

SECTION_NAMES = {
    "1": "Storage and Handling Requirements",
    "2": "Dosing Guidance",
    "3": "Contraindications and Warnings",
    "4": "Adverse Event Documentation"
}


# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(text):

    text = text.replace("\r\n", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ==========================================
# SPLIT DOCUMENT INTO SECTIONS
# ==========================================

def split_document(text):

    sections = []

    current_section = "General Safety Guidelines"
    current_subsection = "General Information"
    current_lines = []

    def save_current():

        content = "\n".join(current_lines).strip()

        if content:

            sections.append({
                "section": current_section,
                "subsection": current_subsection,
                "text": content
            })

    for line in text.splitlines():

        stripped = line.strip()

        main_match = re.match(
            r"^\s*#{0,6}\s*Section\s+([1-4])\s*[:.)-]\s*(.*?)\s*$",
            stripped,
            re.IGNORECASE
        )

        subsection_match = re.match(
            r"^\s*#{1,6}\s*([1-4]\.\d+)\s+(.+?)\s*$",
            stripped
        )

        disclaimer_match = re.match(
            r"^\s*#{1,6}\s*Important Project Disclaimer\s*$",
            stripped,
            re.IGNORECASE
        )

        if main_match:

            save_current()

            current_section = SECTION_NAMES[
                main_match.group(1)
            ]

            current_subsection = current_section
            current_lines = [stripped]

        elif disclaimer_match:

            save_current()

            current_section = "General Safety Guidelines"
            current_subsection = "Project Disclaimer"
            current_lines = [stripped]

        elif subsection_match:

            save_current()

            current_subsection = (
                subsection_match.group(1)
                + " "
                + subsection_match.group(2)
            )

            current_lines = [stripped]

        else:

            current_lines.append(line)

    save_current()

    return sections


# ==========================================
# SENTENCE SPLITTING
# ==========================================

def split_into_sentences(text):

    sentences = re.split(
        r"(?<=[.!?])\s+|\n+",
        text
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


# ==========================================
# CREATE CHUNKS
# ==========================================

def create_chunks(section_data):

    all_chunks = []

    for item in section_data:

        sentences = split_into_sentences(
            item["text"]
        )

        current_sentences = []
        current_length = 0

        def save_chunk():

            nonlocal current_sentences
            nonlocal current_length

            if not current_sentences:
                return

            chunk_text = " ".join(
                current_sentences
            ).strip()

            if chunk_text:

                all_chunks.append({
                    "text": chunk_text,
                    "section": item["section"],
                    "subsection": item["subsection"]
                })

            previous_sentence = current_sentences[-1]

            if len(previous_sentence) <= 50:

                current_sentences = [previous_sentence]
                current_length = len(previous_sentence)

            else:

                current_sentences = []
                current_length = 0

        for sentence in sentences:

            parts = []

            if len(sentence) > CHUNK_SIZE:

                words = sentence.split()
                current_part = ""

                for word in words:

                    candidate = (
                        current_part + " " + word
                    ).strip()

                    if (
                        len(candidate) > CHUNK_SIZE
                        and current_part
                    ):

                        parts.append(current_part)
                        current_part = word

                    else:

                        current_part = candidate

                if current_part:
                    parts.append(current_part)

            else:

                parts = [sentence]

            for part in parts:

                if (
                    current_length + len(part) + 1 > CHUNK_SIZE
                    and current_sentences
                ):

                    save_chunk()

                if (
                    current_length + len(part) + 1 > CHUNK_SIZE
                    and current_sentences
                ):

                    current_sentences = []
                    current_length = 0

                current_sentences.append(part)
                current_length += len(part) + 1

        if current_sentences:

            all_chunks.append({
                "text": " ".join(current_sentences).strip(),
                "section": item["section"],
                "subsection": item["subsection"]
            })

    return all_chunks


# ==========================================
# MAIN RAG SYSTEM
# ==========================================

def main():

    print("\n========== VAXIGUARD RAG SYSTEM ==========\n")

    if not GUIDELINE_PATH.exists():

        raise FileNotFoundError(
            f"Guideline file not found: {GUIDELINE_PATH}"
        )

    # Load guidelines

    print("Loading safety guidelines...")

    text = clean_text(
        GUIDELINE_PATH.read_text(encoding="utf-8")
    )

    print("Guidelines loaded successfully!")
    print("Total characters:", len(text))

    # Split sections

    print("\nDetecting sections and subsections...")

    sections = split_document(text)

    for item in sections:

        print(
            f"- {item['section']} | {item['subsection']}"
        )

    # Create chunks

    print("\nCreating focused chunks...")

    chunks = create_chunks(sections)

    if not chunks:

        raise ValueError("No chunks were created.")

    print("Total chunks:", len(chunks))

    for index, chunk in enumerate(chunks, start=1):

        print(
            f"Chunk {index}: "
            f"{len(chunk['text'])} characters | "
            f"{chunk['subsection']}"
        )

    # Load embedding model

    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully!")

    # Generate embeddings

    print("\nGenerating embeddings...")

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        documents,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    # Connect to ChromaDB

    print("\nConnecting to ChromaDB...")

    CHROMA_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    # Rebuild collection

    existing = [
        item.name
        for item in client.list_collections()
    ]

    if COLLECTION_NAME in existing:

        client.delete_collection(
            name=COLLECTION_NAME
        )

        print("Previous collection deleted.")

    collection = client.create_collection(
        name=COLLECTION_NAME
    )

    # Prepare metadata

    metadata = []

    for index, chunk in enumerate(chunks):

        is_heading_only = (
            len(chunk["text"].split()) < 8
        )

        metadata.append({
            "source": "mrna_safety_guidelines.txt",
            "chunk_index": index,
            "section": chunk["section"],
            "subsection": chunk["subsection"],
            "text_type": (
                "heading" if is_heading_only else "content"
            )
        })

    ids = [
        f"guideline_chunk_{index}"
        for index in range(len(chunks))
    ]

    # Store chunks

    print("\nStoring documents in ChromaDB...")

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadata
    )

    print("ChromaDB storage completed!")
    print("Stored documents:", collection.count())

    # Initial retrieval test

    query = "What are the vaccine storage requirements?"

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    )

    start_time = time.perf_counter()

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(TOP_K, collection.count()),
        where={
            "$and": [
                {"section": SECTION_NAMES["1"]},
                {"text_type": "content"}
            ]
        }
    )

    latency = time.perf_counter() - start_time

    print("\nInitial retrieval test:")
    print("Query:", query)

    for index, document in enumerate(
        results["documents"][0],
        start=1
    ):

        item = results["metadatas"][0][index - 1]

        print(f"\nResult {index}:")
        print("Section:", item["section"])
        print("Subsection:", item["subsection"])
        print(document)

    print(
        "\nRetrieval latency:",
        round(latency, 4),
        "seconds"
    )

    print("\n========== RAG SYSTEM COMPLETED ==========")

    print("Database location:", CHROMA_PATH)

    print(
        "\nDISCLAIMER: Educational project only. "
        "Not intended for real-world medical decisions."
    )


if __name__ == "__main__":
    main()
