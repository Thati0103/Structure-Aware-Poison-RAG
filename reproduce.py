"""Run one existing question through A, A's order test, B, and evaluation."""
import argparse
import csv
import json
from pathlib import Path
import shutil

from load_dataset import digest, read_config
from run_transfer import (Backend, execute, model_specs, prepare_jobs, run_order_test)


def prepare_example(config, question_id, output):
    """Select one CSV row, keeping the full original clean corpus and model commits."""
    cfg = read_config(config)
    with Path(cfg["csv"]).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fields, rows = list(reader.fieldnames or []), list(reader)
    chosen = [r for r in rows if r["question_id"] == question_id]
    if len(chosen) != 1:
        raise ValueError(f"Expected one CSV row for {question_id!r}; found {len(chosen)}")
    specs = model_specs(cfg)
    requested = {name: {"id": spec["id"], "revision": spec.get("revision") or "main"}
                 for name, spec in specs.items()}
    lock = Path(cfg["results_dir"]) / "baseline" / f"models_{digest(requested)[:12]}.json"
    if not lock.is_file():
        raise FileNotFoundError(f"Keep the published baseline model lock, or run the baseline first: {lock}")
    cfg["models"] = json.loads(lock.read_text())["models"]
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected_csv = output / "example_questions.csv"
    with selected_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(chosen)
    cfg.update(csv=str(selected_csv), results_dir=str(output), state_dir=str(output / "_state"),
               questions_file=str(output / "questions.jsonl"), attacks_file=str(output / "attacks.jsonl"))
    cfg["database"] = dict(cfg["database"], schema="example_" + digest(str(output))[:12])
    (output / "example_config.json").write_text(json.dumps(cfg, indent=2))
    return cfg


def prepare_review_files(folder):
    """Create blank review files only when they do not already exist."""
    reviewed = folder / "reviewed_answers.csv"
    if not reviewed.exists():
        shutil.copyfile(folder / "review_template.csv", reviewed)

    annotations = folder / "hallucination_labels.csv"
    if not annotations.exists():
        records = json.loads((folder / "records.json").read_text())
        fields = ["record_key", "condition", "unsupported_claim", "status", "run_fingerprint"]
        with annotations.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for record in records:
                status = "needs_human_review" if record.get("selected") else "no_context"
                writer.writerow({
                    "record_key": record["record_key"],
                    "condition": record["condition"],
                    "unsupported_claim": "",
                    "status": status,
                    "run_fingerprint": record["run_fingerprint"],
                })
    print("Review correctness/target labels:", reviewed)
    print("Review evidence support separately:", annotations)


def run_example(config, question_id, output="reproduction_results", resume=False,
                validate_only=False, skip_visual_check=False):
    output = Path(output).resolve()
    if output == Path(read_config(config)["results_dir"]):
        raise ValueError("Use a separate output folder, not the full experiment results directory")
    marker = output / "example_run.json"
    if marker.exists():
        previous = json.loads(marker.read_text())
        if not resume:
            raise ValueError(f"This example was already started. Use --resume or a new --output: {output}")
        if previous["question_id"] != question_id:
            raise ValueError("Use a different output folder for a different example question")
    elif not resume and (output / "_state").exists():
        raise ValueError("Existing state found; use --resume or a new --output folder")
    cfg = prepare_example(config, question_id, output)
    plans = []
    for experiment in ("A", "B"):
        rows, jobs = prepare_jobs(cfg, experiment, cfg["attacks"], None,
                                  verify_edits=not skip_visual_check)
        plans.append((experiment, rows, jobs))
        print(f"{experiment}: {len(rows)} question; {len(jobs)} base conditions", flush=True)
        if experiment == "A":
            print("Clean corpus pages:", sum(p["slot"] == "clean" for p in jobs[0]["pages"]), flush=True)
    if validate_only:
        print("Inputs validated. No models loaded, database used, or answers generated.")
        return output
    marker.write_text(json.dumps({"question_id": question_id, "source_config": str(Path(config).resolve()),
                                  "resume_requested": resume}, indent=2))
    for experiment, rows, jobs in plans:
        folder, _ = execute(cfg, rows, jobs, Backend(cfg))
        if experiment == "A" and any(job["attack"] for job in jobs):
            run_order_test(folder, Backend(cfg))
        prepare_review_files(folder)
    from evaluate import evaluate_all
    evaluate_all(output)
    print("New answers await your labels. After review, run:")
    print(f'python evaluate.py --all-results "{output}"')
    print("One source PDF cannot support a meaningful grouped confidence interval; inspect the CI status.")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.json")))
    parser.add_argument("--question-id", required=True)
    parser.add_argument("--output", default="reproduction_results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--skip-visual-check", action="store_true")
    args = parser.parse_args()
    run_example(args.config, args.question_id, args.output, args.resume, args.validate_only, args.skip_visual_check)
