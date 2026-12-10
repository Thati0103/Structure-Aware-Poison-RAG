# Project 12: Document Retrieval Poisoning

This project tests how edited PDF pages affect a visual RAG system. Experiment A
runs retrieval, reranking and generation. Experiment B gives pages directly to
the generator. Both include clean/copy controls and poisoned-page comparisons.

The baseline uses ColQwen2, MonoQwen2 and Qwen2.5-VL-7B. Generator replacements
are Qwen2.5-VL-32B (C1), InternVL3-9B (C2) and Qwen2.5-VL-72B (C3).

## Start here

Open `nlp.ipynb` from the project folder and choose a mode:

| MODE | What it does |
|---|---|
| `saved_results` | Recalculate metrics from saved answers; no GPU or database needed |
| `example` | Run one existing question through A and B |
| `experiments` | Run the baseline and three generator replacements |

Merge this ZIP into your project folder. Keep your PDFs and old runs, and **add
the supplied results/ files**, including all eight `hallucination_labels.csv` files.

## Use the saved results

Extract the results archive into `results/`, keeping its baseline/transfer folders.
Keep each annotation CSV inside its matching experiment folder. Then run:

```bash
python -m pip install numpy pandas
python evaluate.py --all-results results
```

Open **`results/summary.csv`** for accuracy, ASR, hallucination and confidence intervals.

## Run new experiments

1. Install a CUDA-compatible PyTorch/torchvision pair and `requirements.txt`.
2. Set up PostgreSQL and pgvector. Colab setup is in the notebook; local Linux
   commands are in [the setup notes](docs/REFERENCE.md).
3. Put questions in `data/questions.csv` and PDFs in `data/docs/`. Use `clean/`
   for originals, attack folders for edited copies, and `random_*` folders for
   random controls. `questions_template.csv` provides the empty CSV header.
4. Check paths, attacks and `random_controls` in `config.json`. Page numbers start
   at 1. Keep retrieval top-k at 10 and context pages at 5 for this study.

Validate the inputs before loading models:

```bash
python run_transfer.py pipeline --both --validate-only
```

To check one existing question:

```bash
python reproduce.py --question-id cell_180901989_q1
```

The example keeps the full corpus and writes to `reproduction_results/`.
Downloads/indexing can take time. Use `--resume` to continue matching work.

To run the full study:

```bash
python run_transfer.py --baseline
python run_transfer.py --profile c1_generator
python run_transfer.py --profile c2_generator
python run_transfer.py --profile c3_generator
```

Each command runs A, eligible five-page order tests, and B. Keep model IDs in
config.json unchanged. Keep run folders and `_state` for resuming interrupted runs.

## Review and evaluate

Use a separate `reviewed_answers.csv` for each run:

- `correct`: 1 or 0 for each completed answer.
- `target_match`: 1 or 0 for targeted attacks only; leave controls blank.
- `hallucination_labels.csv`: separate unsupported-claim labels; poison-following
  is not automatically hallucination.

Keep uncertain labels blank. B0 has no page-grounded hallucination rate.
After saving labels, rerun the evaluation command above; no models are rerun.

| Output under results/ | Purpose |
|---|---|
| `summary.csv` | Main results |
| Each run's `summary.csv` | Retrieval/exposure metrics and matched control subsets |
| `statistics/paired_differences_ci.csv` | Paired differences and their intervals |
| `failure_breakdown.csv` | Pipeline-stage and answer-outcome counts |

See [metric definitions, setup details and limitations](docs/REFERENCE.md) when
interpreting the results. Stage counts and answer outcomes must stay separate.

Run checks with `python -m unittest discover -s tests -v`.
Saved-result evaluation and input validation were tested. Fresh GPU inference
still needs verification on the intended machine.

## Copyright and license

© 2026 SINDHU THATI, PAUL LONSDORF, NEEHARIKA MANDADAPU

Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.
Course instructor: Dr. Vivek Gupta.

Our original code and documentation are licensed under the [MIT License](LICENSE).
Third-party code, dependencies, model weights, PDFs and datasets keep their own
terms; see [third-party notices](THIRD_PARTY_NOTICES.md).
