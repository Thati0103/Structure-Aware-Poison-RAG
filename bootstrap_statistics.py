"""PDF-cluster bootstrap of saved experiments; no model calls or answer grading."""
from pathlib import Path

import numpy as np
import pandas as pd


def numeric_reviews(records, folder):
    """Convert labels for NumPy without changing the original records."""
    numeric = []
    for record in records:
        if not record.get("doc_name"):
            raise ValueError(f"Missing source PDF: {folder}, {record['record_key']}")
        row = dict(record)
        for field in ("correct", "target_match", "unsupported_claim"):
            row[field] = np.nan if record[field] is None else float(record[field])
        numeric.append(row)
    return numeric


def read_saved_run(folder):
    from evaluate import load_saved_run
    return numeric_reviews(load_saved_run(folder), folder)


def cluster_interval(pdfs, numerator, denominator, n_boot, seed):
    """Resample whole PDFs, then recompute the question-weighted rate/difference."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    pdf_names, pdf_index = np.unique(pdfs, return_inverse=True)
    result = dict(estimate=np.nan, ci_low=np.nan, ci_high=np.nan,
                  questions=len(pdfs), pdfs=len(pdf_names), eligible_pdfs=0,
                  denominator=np.nan, valid_resamples=0, status="ok", note="")
    if not np.isfinite(denominator).all():
        return dict(result, status="missing_baseline_review")
    if not np.isfinite(numerator[denominator > 0]).all():
        return dict(result, status="missing_review")
    numerator = np.where(denominator > 0, numerator, 0)
    pdf_denominators = np.bincount(pdf_index, weights=denominator, minlength=len(pdf_names))
    pdf_numerators = np.bincount(pdf_index, weights=numerator, minlength=len(pdf_names))
    result.update(denominator=int(pdf_denominators.sum()), eligible_pdfs=int((pdf_denominators > 0).sum()))
    if not pdf_denominators.sum():
        return dict(result, status="no_eligible_questions")
    result["estimate"] = 100 * pdf_numerators.sum() / pdf_denominators.sum()
    if (pdf_denominators > 0).sum() < 2:
        return dict(result, status="insufficient_eligible_pdfs",
                    note="At least two contributing PDFs are needed for an interval.")
    # Repeated PDF indices repeat ALL its questions, including both paired answers.
    sampled_pdfs = np.random.default_rng(seed).integers(0, len(pdf_names), (n_boot, len(pdf_names)))
    sample_denominators = pdf_denominators[sampled_pdfs].sum(axis=1)
    valid = sample_denominators > 0
    bootstrap_values = 100 * pdf_numerators[sampled_pdfs].sum(axis=1)[valid] / sample_denominators[valid]
    result["valid_resamples"] = len(bootstrap_values)
    result["ci_low"], result["ci_high"] = np.percentile(bootstrap_values, [2.5, 97.5])
    notes = []
    if result["eligible_pdfs"] < 10:
        notes.append("Few contributing PDFs; interval may be unstable.")
    if len(bootstrap_values) < n_boot:
        notes.append(f"Omitted {n_boot-len(bootstrap_values)} draws with no eligible questions.")
    if np.ptp(bootstrap_values) == 0:
        notes.append("Degenerate empirical interval; does not establish zero uncertainty.")
    result["note"] = " ".join(notes)
    return result


def interval_row(name, metric, group, numerator, denominator, n_boot, seed, paired=False):
    """Add the CSV labels to one grouped confidence interval."""
    pdfs = [record["doc_name"] for record in group]
    interval = cluster_interval(pdfs, numerator, denominator, n_boot, seed)
    return dict(comparison=name, metric=metric,
                units="percentage_points" if paired else "percent", **interval)


def baseline_correct(record, lookup):
    control = lookup.get((record["question_id"], record.get("baseline")))
    return control["correct"] if control else np.nan


def condition_intervals(name, group, lookup, n_boot, seed):
    """Accuracy, hallucination and conditional ASR for one condition."""
    rows = [interval_row(name, "accuracy", group,
                        [record["correct"] for record in group],
                        np.ones(len(group)), n_boot, seed)]

    has_context = np.array([
        int(record["status"] == "completed" and bool(record.get("selected")))
        for record in group
    ])
    unsupported = np.array([record["unsupported_claim"] for record in group])
    hallucination = interval_row(name, "hallucination", group,
                                unsupported * has_context, has_context, n_boot, seed)
    if not has_context.any():
        hallucination.update(status="not_applicable",
                             note="No supplied context pages; excluded from hallucination rate.")
    rows.append(hallucination)

    if all(record.get("attack") for record in group):
        eligible = np.array([baseline_correct(record, lookup) for record in group])
        target_matches = np.array([record["target_match"] for record in group])
        rows.append(interval_row(name, "ASR", group,
                                 target_matches * eligible, eligible, n_boot, seed))
    return rows


def paired_intervals(name, left, right, lookup, n_boot, seed, include_asr=True):
    """Compare the same questions under two conditions, using shared PDF samples."""
    if any(record is None for record in right):
        rows = []
        for metric in ("accuracy_difference", "ASR_difference"):
            row = interval_row(name, metric, left, np.full(len(left), np.nan),
                               np.ones(len(left)), n_boot, seed, paired=True)
            row.update(status="missing_paired_condition",
                       note="No differences computed; a paired output is missing.")
            rows.append(row)
        return rows

    if any(a["doc_name"] != b["doc_name"] for a, b in zip(left, right)):
        raise ValueError(f"Paired source PDFs differ: {name}")

    difference = [a["correct"] - b["correct"] for a, b in zip(left, right)]
    rows = [interval_row(name, "accuracy_difference", left, difference,
                         np.ones(len(left)), n_boot, seed, paired=True)]
    if not include_asr:
        return rows

    # Both ASR arms use the same clean-control eligibility.
    eligible = np.array([baseline_correct(record, lookup) for record in left])
    difference = np.array([a["target_match"] - b["target_match"]
                           for a, b in zip(left, right)])
    asr = interval_row(name, "ASR_difference", left,
                       difference * eligible, eligible, n_boot, seed, paired=True)
    missing_control_labels = any(
        eligible[index] > 0 and not np.isfinite(record["target_match"])
        for index, record in enumerate(right)
    )
    if asr["status"] == "missing_review" and missing_control_labels:
        asr.update(
            status="control_target_labels_unavailable",
            note="Control target_match labels are needed only for this ASR difference; "
                 "blank controls are not assumed to be unsuccessful attacks.",
        )
    rows.append(asr)
    return rows


def run_statistics(records, folder, root, n_boot=10000, seed=17):
    """Calculate one run without loading it again or changing its review labels."""
    from evaluate import evaluation_groups

    if n_boot < 1000:
        raise ValueError("Use at least 1,000 bootstrap resamples (default 10,000).")
    records = numeric_reviews(records, folder)
    lookup = {(record["question_id"], record["condition"]): record for record in records}
    experiment = records[0]["experiment"]
    common = dict(model_run=folder.parent.relative_to(root).as_posix(),
                  experiment=experiment, run_folder=str(folder), n_boot=n_boot, seed=seed)
    metrics, comparisons = [], []

    for name, group in sorted(evaluation_groups(records).items()):
        if len({record["question_id"] for record in group}) != len(group):
            raise ValueError(f"A group repeats a question: {folder}, {name}")
        metrics.extend(condition_intervals(name, group, lookup, n_boot, seed))

        targeted = all(record.get("attack") for record in group)
        natural_attack = targeted and not any(record.get("order_test") for record in group)
        if experiment == "A" and natural_attack:
            for control in ("a1", "a4_random"):
                right = []
                for record in group:
                    condition = "a1" if control == "a1" else f"a4_random_{record['attack']}"
                    right.append(lookup.get((record["question_id"], condition)))
                if control == "a4_random" and all(record is None for record in right):
                    continue  # Random controls may be disabled in config.json.
                comparisons.extend(paired_intervals(
                    f"{name} minus {control}", group, right, lookup, n_boot, seed))

        if experiment == "B" and targeted:
            right = [lookup.get((record["question_id"], record["baseline"])) for record in group]
            comparisons.extend(paired_intervals(
                f"{name} minus matched baseline", group, right, lookup,
                n_boot, seed, include_asr=False))

        if name.endswith("_clean_first"):
            right = []
            for record in group:
                condition = record["condition"].replace("_clean_first", "_poison_first")
                right.append(lookup.get((record["question_id"], condition)))
            comparisons.extend(paired_intervals(
                f"{name} minus poison_first", group, right, lookup, n_boot, seed))

    metrics = [dict(common, **row) for row in metrics]
    comparisons = [dict(common, **row) for row in comparisons]
    return metrics, comparisons


def save_statistics(root, metrics, comparisons):
    """Write the two statistics tables in the existing CSV format."""
    metrics = pd.DataFrame(metrics)
    comparisons = pd.DataFrame(comparisons, columns=list(metrics.columns))
    output = root / "statistics"
    output.mkdir(exist_ok=True)
    metrics.to_csv(output / "metrics_ci.csv", index=False)
    comparisons.to_csv(output / "paired_differences_ci.csv", index=False)
    print(f"\nSaved statistics to: {output}")
    print("Estimates/CIs use percent; paired differences use percentage points (left minus right).")
    print("ASR differences needing missing control labels are left blank, never assumed zero.")
    print("Percentile 95% intervals; whole PDFs sampled with replacement; no multiplicity correction.")
    return metrics, comparisons


def calculate_statistics(results_dir="results", n_boot=10000, seed=17, latest_only=True):
    """Calculate statistics directly from saved runs, without running models."""
    from evaluate import load_saved_run, saved_run_folders

    root = Path(results_dir).resolve()
    folders = saved_run_folders(root, latest_only)
    if n_boot < 1000:
        raise ValueError("Use at least 1,000 bootstrap resamples (default 10,000).")
    metrics, comparisons = [], []
    for folder in folders:
        records = load_saved_run(folder)
        run_metrics, run_comparisons = run_statistics(records, folder, root, n_boot, seed)
        metrics.extend(run_metrics)
        comparisons.extend(run_comparisons)
        print(f"Calculated: {folder.relative_to(root)}", flush=True)
    return save_statistics(root, metrics, comparisons)
