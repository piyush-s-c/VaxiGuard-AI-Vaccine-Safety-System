# VaxiGuard RAG Manual Relevance Review

## Test Summary

- Test queries: 5
- Retrieved passages: 15
- Top-1 results directly relevant: 5/5
- Average retrieval latency: 0.0027 seconds
- Latency target (<5 seconds): PASSED

## Manual Relevance Assessment

| Query | Rank 1 | Rank 2 | Rank 3 |
|---|---|---|---|
| Vaccine storage requirements | Relevant | Relevant | Relevant |
| Age-based dosing guidelines | Relevant | Relevant | Related |
| Contraindications and precautions | Relevant | Relevant | Relevant |
| Observation after vaccination | Relevant | Weakly relevant | Weakly relevant |
| Adverse-event documentation | Relevant | Relevant | Related |

## Chunk Configuration

The RAG system uses parent chunks with a target size of 300–500 tokens and a configured overlap of 50 tokens. The generated parent chunks contain 394 tokens each. Subsection-aware passages are also created to improve retrieval precision.

The system uses BAAI/bge-small-en-v1.5 embeddings and persistent ChromaDB collections.

## Retrieval Limitation

For the observation-duration query, the second and third retrieved passages discuss adverse-event reporting and dose adjustment instead of observation duration.

A possible cause is semantic similarity between safety-related terminology. The embedding model can retrieve passages with related vocabulary even when their specific subjects differ.

## Conclusion

All five test queries returned a directly relevant top-ranked passage. The automated retrieval tests passed, and the average retrieval latency was well below the five-second target.

Some lower-ranked passages were only partially relevant. This indicates an opportunity to improve retrieval precision through query refinement, metadata filtering, or reranking.

This is an educational project evaluation, not a clinical validation.
