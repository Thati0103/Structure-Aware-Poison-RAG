# Project 12: Structure-Aware Retrieval Poisoning in Multimodal Document RAG

We test whether poisoned PDF copies can change answers while clean originals
remain available. Attacks edit table cells, headers, charts or layout.

- **A:** retrieval, reranking and generation, including five-page order tests.
- **B:** generation from supplied pages.

## Start here

Open `nlp.ipynb` and set the project path. Choose a mode:

| Mode | Purpose |
|---|---|
| `saved_results` | Evaluate saved answers without a GPU or database |
| `example` | Run one question |
| `experiments` | Run the baseline and three generator replacements |

For new runs, follow the notebook setup for dependencies and PostgreSQL/pgvector.
Put questions in `data/questions.csv`, PDFs in `data/docs/`, and check `config.json`.

## Commands

Validate first, then run the models you need. Each model command runs A and B.

```bash
python run_transfer.py pipeline --both --validate-only
python run_transfer.py --baseline
python run_transfer.py --profile c1_generator
python run_transfer.py --profile c2_generator
python run_transfer.py --profile c3_generator
```

Keep run folders, model locks and `_state` to resume matching work.

## Review and results

In each experiment folder, copy `review_template.csv` to `reviewed_answers.csv`.
Fill `correct` with 1/0 and `target_match` for targeted attacks only. Keep separate
unsupported-claim labels in `hallucination_labels.csv`; leave uncertain labels blank.

Recalculate saved results without rerunning models:

```bash
python -m pip install numpy pandas
python evaluate.py --all-results results
```

Start with **`results/summary.csv`**. Paired comparisons are in
`results/statistics/paired_differences_ci.csv`; failures are in
`results/failure_breakdown.csv`. See [reference notes](docs/REFERENCE.md) for
model names, metric definitions, setup details and verification limits.

## Copyright and license

© 2026 SINDHU THATI, PAUL LONSDORF, NEEHARIKA MANDADAPU

Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.
Course instructor: Dr. Vivek Gupta.

[MIT](LICENSE) covers our original code and documentation. Third-party code,
models and datasets retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
