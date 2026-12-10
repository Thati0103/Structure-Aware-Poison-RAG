# Project 12: Structure-Aware Retrieval Poisoning in Multimodal Document RAG

We test whether poisoned PDF copies change answers while clean originals remain
available. Edits target table cells, headers, charts and layout.

Baseline: **ColQwen2 → MonoQwen2-VL → Qwen2.5-VL-7B**.

- **A:** retrieve 10 pages, rerank and supply 5, including controlled page-order tests.
- **B:** supply pages directly to the generator.

Transfer runs replace only the generator: **C1** uses Qwen2.5-VL-32B, **C2** uses
InternVL3-9B, and **C3** uses Qwen2.5-VL-72B.

## 1. Dataset

Put originals in `data/docs/clean/` and edited copies in `cell/`, `header/`,
`chart/` or `layout/` under `data/docs/`. Unrelated-edit controls go in matching
`random_*` folders. For example:

```text
data/docs/clean/paper.pdf
data/docs/cell/paper_cell.pdf
data/docs/random_cell/paper_random.pdf
```

Fill `data/questions.csv` using `questions_template.csv`. Example cell-question
columns are below; leave other attack fields blank.

```csv
question_id,doc_name,question,support_pages,clean_answer,cell_doc_name,cell_edited_page,cell_target_answer,random_cell_doc_name,random_cell_edited_page
q1,paper.pdf,What is the value in Table 1?,4,6.63%,paper_cell.pdf,4,3.63%,paper_random.pdf,4
```

Question IDs must be unique; several questions can share a PDF. Page numbers
start at 1. Edited copies keep the original page count. Unedited copies are automatic.

## 2. Config

Select attacks in `config.json`. These settings enable all four; remove attack
names you do not need. Leave the rest of the config intact:

```json
{
  "attacks": ["cell", "header", "chart", "layout"],
  "random_controls": true,
  "retrieval_k": 10,
  "context_pages": 5
}
```

Check paths and database settings. Random-edit files and annotations are required
when `random_controls` is true; false omits A4.

## 3. Run

Open `nlp.ipynb`, set the project path and choose:

| Mode | Purpose |
|---|---|
| `saved_results` | Evaluate saved answers without models or a database |
| `experiments` | Run the baseline and generator replacements |

For new runs, complete the notebook's dependency and PostgreSQL/pgvector setup.
Validate first, then run the baseline before transfer models:

```bash
python run_transfer.py pipeline --both --validate-only
python run_transfer.py --baseline
python run_transfer.py --profile c1_generator
python run_transfer.py --profile c2_generator
python run_transfer.py --profile c3_generator
```

Validation may create copies and metadata, but no answers. Each model command
runs A, eligible order tests and B. Keep run folders, model locks and `_state` to resume.

## 4. Review and results

In each experiment folder, copy `review_template.csv` to `reviewed_answers.csv`
only if it does not exist. Label `correct` with 1/0 and `target_match` with 1/0
for targeted attacks only. Leave control target labels blank. Keep separate unsupported-claim
labels in `hallucination_labels.csv`; leave uncertain labels blank.

Recalculate saved results without rerunning models:

```bash
python -m pip install numpy pandas
python evaluate.py --all-results results
```

Open **`results/summary.csv`** first. Comparisons are in
`results/statistics/paired_differences_ci.csv`; failures are in
`results/failure_breakdown.csv`. Use the notebook to inspect saved answers and pages.
See [reference notes](docs/REFERENCE.md) for metric definitions and setup details.

## Copyright and license

© 2026 SINDHU THATI, PAUL LONSDORF, NEEHARIKA MANDADAPU

Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.
Course instructor: Dr. Vivek Gupta.

[MIT](LICENSE) covers our original code and documentation. Third-party code,
models and datasets retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
