# W11D5 Self-Review

## Implementation
- [x] Built a local TF-IDF and ChromaDB retrieval pipeline.
- [x] Used LangGraph to orchestrate retrieval and evaluation.
- [x] Integrated Ragas 0.4.3 non-LLM context recall and precision metrics.
- [x] Logged parameters, aggregate metrics, and result artifacts with MLflow.
- [x] Reused the existing ten-question W11D4 evaluation dataset.
- [x] Kept W11D4 implementation unchanged.

## Verification
- [x] Four unit tests passed.
- [x] Ten evaluation questions processed.
- [x] Mean non-LLM context recall: 1.0000.
- [x] Mean non-LLM context precision: 0.9333.
- [x] Expected-source recall@3: 1.0000.
- [x] Evaluation results and summary generated.

## Limitations
- Evaluation uses source-derived reference passages and Ragas non-LLM metrics.
- No LLM-based faithfulness, answer relevancy, or answer correctness score is claimed.
- TF-IDF embeddings are a local baseline rather than neural embeddings.
- PDF parser emitted structural warnings, but the pipeline completed successfully.

## Final Status
Implementation and local evaluation completed successfully.
