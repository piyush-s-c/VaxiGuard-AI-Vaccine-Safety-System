
"""
VaxiGuard - Self-Attention from Scratch

Module 2:
RNA sequence encoding and scaled dot-product attention.

Educational project only.
Not intended for real-world medical decisions.
"""

import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

ATTENTION_PATH = OUTPUT_DIR / "attention_weights.npy"
HEATMAP_PATH = FIGURE_DIR / "attention_heatmap.png"
EXPLANATION_PATH = OUTPUT_DIR / "attention_explanation.txt"


# --------------------------------------------------
# 2. CONFIGURATION
# --------------------------------------------------

EMBEDDING_DIM = 4
RANDOM_STATE = 42

# Default RNA sequence (10 bases)
DEFAULT_SEQUENCE = "AUGCUAGCAU"


# --------------------------------------------------
# 3. RNA SEQUENCE VALIDATION
# --------------------------------------------------

def encode_sequence(sequence):

    if not isinstance(sequence, str):
        raise ValueError("RNA sequence must be a string.")

    sequence = sequence.strip().upper()

    if not 5 <= len(sequence) <= 50:
        raise ValueError(
            "RNA sequence length must be between 5 and 50."
        )

    valid_bases = {"A", "C", "G", "U"}

    for base in sequence:
        if base not in valid_bases:
            raise ValueError(
                f"Invalid RNA base: {base}. "
                "Only A, C, G and U are allowed."
            )

    return sequence


# --------------------------------------------------
# 4. RNA EMBEDDING
# --------------------------------------------------

def create_embeddings(sequence):

    rng = np.random.default_rng(RANDOM_STATE)

    bases = ["A", "C", "G", "U"]

    embedding_table = rng.normal(
        loc=0.0,
        scale=1.0,
        size=(len(bases), EMBEDDING_DIM)
    )

    embedding_lookup = {
        base: embedding_table[index]
        for index, base in enumerate(bases)
    }

    embeddings = np.array([
        embedding_lookup[base]
        for base in sequence
    ])

    return embeddings


# --------------------------------------------------
# 5. SOFTMAX FUNCTION
# --------------------------------------------------

def softmax(values):

    shifted_values = values - np.max(
        values,
        axis=-1,
        keepdims=True
    )

    exponentials = np.exp(shifted_values)

    return exponentials / np.sum(
        exponentials,
        axis=-1,
        keepdims=True
    )


# --------------------------------------------------
# 6. SCALED DOT-PRODUCT ATTENTION
# --------------------------------------------------

def calculate_attention(embeddings):

    rng = np.random.default_rng(RANDOM_STATE + 1)

    # Create Query, Key and Value weight matrices
    W_Q = rng.normal(
        size=(EMBEDDING_DIM, EMBEDDING_DIM)
    )

    W_K = rng.normal(
        size=(EMBEDDING_DIM, EMBEDDING_DIM)
    )

    W_V = rng.normal(
        size=(EMBEDDING_DIM, EMBEDDING_DIM)
    )

    # Calculate Query, Key and Value
    Q = embeddings @ W_Q
    K = embeddings @ W_K
    V = embeddings @ W_V

    # Calculate attention scores
    scores = Q @ K.T

    # Scale scores
    scaled_scores = scores / np.sqrt(EMBEDDING_DIM)

    # Convert scores into attention weights
    attention_weights = softmax(scaled_scores)

    # Calculate final attention output
    attention_output = attention_weights @ V

    return Q, K, V, attention_weights, attention_output


# --------------------------------------------------
# 7. GENERATE ATTENTION HEATMAP
# --------------------------------------------------

def create_heatmap(sequence, attention_weights):

    plt.figure(figsize=(9, 7))

    plt.imshow(
        attention_weights,
        cmap="viridis",
        aspect="auto"
    )

    plt.colorbar(label="Attention Weight")

    positions = list(range(len(sequence)))

    plt.xticks(positions, list(sequence))
    plt.yticks(positions, list(sequence))

    plt.xlabel("Key Positions")
    plt.ylabel("Query Positions")

    plt.title("RNA Sequence Self-Attention Heatmap")

    plt.tight_layout()

    plt.savefig(
        HEATMAP_PATH,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

    print("\nAttention heatmap saved!")
    print("Location:", HEATMAP_PATH)


# --------------------------------------------------
# 8. SAVE ATTENTION EXPLANATION
# --------------------------------------------------

def save_explanation(sequence, attention_weights):

    explanation = f"""
VaxiGuard - Self-Attention Explanation

The self-attention module was implemented from scratch
using NumPy.

Input RNA sequence: {sequence}

Sequence length: {len(sequence)}

Embedding dimension: {EMBEDDING_DIM}

The RNA sequence contains four possible bases:
Adenine (A), Cytosine (C), Guanine (G) and Uracil (U).

Each base is converted into a numerical embedding.
These embeddings are used to calculate Query, Key and
Value matrices.

Scaled dot-product attention calculates the relationship
between sequence positions. The Query matrix is multiplied
by the transpose of the Key matrix. The scores are divided
by the square root of the embedding dimension.

The softmax function converts these scores into attention
weights. Each row of the attention matrix sums to 1.

The attention weights are multiplied by the Value matrix
to produce the final attention output.

The attention heatmap provides a visual representation
of how the positions attend to one another.

This implementation demonstrates the mathematical
working of self-attention. The embeddings and projection
matrices are randomly initialized with a fixed seed and
are not biologically trained.

Therefore, the attention values must not be interpreted
as validated biological relationships or clinical evidence.

This is an educational AI demonstration only.
It is not intended for medical diagnosis or clinical
decision-making.
"""

    with open(
        EXPLANATION_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(explanation.strip())

    print("\nAttention explanation saved!")
    print("Location:", EXPLANATION_PATH)


# --------------------------------------------------
# 9. MAIN PROGRAM
# --------------------------------------------------

def main():

    print("\n========== VAXIGUARD SELF-ATTENTION ==========\n")

    sequence = input(
        "Enter an RNA sequence (A, C, G, U) "
        "or press Enter for the default sequence: "
    )

    if not sequence.strip():
        sequence = DEFAULT_SEQUENCE

    # Validate sequence
    sequence = encode_sequence(sequence)

    print("\nRNA sequence:", sequence)
    print("Sequence length:", len(sequence))

    # Generate embeddings
    embeddings = create_embeddings(sequence)

    print("\nEmbedding matrix shape:", embeddings.shape)

    # Calculate attention
    Q, K, V, attention_weights, attention_output = (
        calculate_attention(embeddings)
    )

    print("\nQuery matrix shape:", Q.shape)
    print("Key matrix shape:", K.shape)
    print("Value matrix shape:", V.shape)

    print("\nAttention weights shape:", attention_weights.shape)
    print("Attention output shape:", attention_output.shape)

    print("\nAttention row sums:")
    print(np.sum(attention_weights, axis=1))

    # Verify attention
    assert attention_weights.shape == (
        len(sequence),
        len(sequence)
    )

    assert np.allclose(
        np.sum(attention_weights, axis=1),
        1.0
    )

    print("\nAttention validation successful!")

    # Save outputs
    np.save(ATTENTION_PATH, attention_weights)

    print("\nAttention weights saved!")
    print("Location:", ATTENTION_PATH)

    create_heatmap(sequence, attention_weights)

    save_explanation(sequence, attention_weights)

    print("\n========== SELF-ATTENTION COMPLETED ==========")

    print("\nAll outputs generated successfully!")

    print(
        "\nDISCLAIMER: Educational demonstration only. "
        "Not intended for real medical decisions."
    )


if __name__ == "__main__":
    main()
