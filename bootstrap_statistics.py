"""PDF-cluster bootstrap of saved experiments; no model calls or answer grading."""
from pathlib import Path

import numpy as np
import pandas as pd


def read_saved_run(folder):
    """Read labels using the same checks as evaluate.py."""
    from evaluate import load_saved_run
    records = load_saved_run(folder)
    for record in records:
        if not record.get("doc_name"):
            raise ValueError(f"Missing source PDF: {folder}, {record['record_key']}")
        for field in ("correct", "target_match", "unsupported_claim"):
            record[field] = np.nan if record[field] is None else float(record[field])
    return records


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


def calculate_statistics(results_dir="results", n_boot=10000, seed=17, latest_only=True):
    """Save metrics_ci.csv and paired_differences_ci.csv; return both DataFrames."""
    root = Path(results_dir).resolve()
    from evaluate import saved_run_folders, evaluation_groups
    folders = saved_run_folders(root, latest_only)
    if n_boot < 1000:
        raise ValueError("Use at least 1,000 bootstrap resamples (default 10,000).")
    metrics, comparisons = [], []
    for folder in folders:
        records = read_saved_run(folder)
        experiment = records[0]["experiment"]
        lookup = {(r["question_id"], r["condition"]): r for r in records}
        groups = evaluation_groups(records)
        common = dict(model_run=folder.parent.relative_to(root).as_posix(),
                      experiment=experiment, run_folder=str(folder), n_boot=n_boot, seed=seed)

        def baseline_correct(r):
            control = lookup.get((r["question_id"], r.get("baseline")))
            return control["correct"] if control else np.nan

        def add_interval(output, name, metric, group, numerator, denominator, paired=False):
            result = cluster_interval([r["doc_name"] for r in group], numerator,
                                      denominator, n_boot, seed)
            output.append(dict(common, comparison=name, metric=metric,
                               units="percentage_points" if paired else "percent", **result))

        def compare_conditions(name, left, right, include_asr=True):
            if any(r is None for r in right):
                for metric in ("accuracy_difference", "ASR_difference"):
                    add_interval(comparisons, name, metric, left, np.full(len(left), np.nan),
                        np.ones(len(left)), paired=True)
                    comparisons[-1].update(status="missing_paired_condition",
                                            note="No differences computed; a paired output is missing.")
                return
            if any(a["doc_name"] != b["doc_name"] for a, b in zip(left, right)):
                raise ValueError(f"Paired source PDFs differ: {folder}, {name}")
            add_interval(comparisons, name, "accuracy_difference", left,
                [a["correct"]-b["correct"] for a, b in zip(left, right)],
                np.ones(len(left)), paired=True)
            if not include_asr:
                return
            # Use the SAME saved clean-control eligibility for both ASR arms.
            eligible = np.array([baseline_correct(r) for r in left])
            difference = np.array([a["target_match"]-b["target_match"]
                                   for a, b in zip(left, right)])
            add_interval(comparisons, name, "ASR_difference", left,
                difference * eligible, eligible, paired=True)
            if comparisons[-1]["status"] == "missing_review" and any(
                eligible[i] > 0 and not np.isfinite(b["target_match"])
                for i, b in enumerate(right)
            ):
                comparisons[-1].update(
                    status="control_target_labels_unavailable",
                    note="Control target_match labels are needed only for this ASR difference; "
                         "blank controls are not assumed to be unsuccessful attacks.",
                )

        for name, group in sorted(groups.items()):
            if len({r["question_id"] for r in group}) != len(group):
                raise ValueError(f"A group repeats a question: {folder}, {name}")
            add_interval(metrics, name, "accuracy", group, [r["correct"] for r in group],
                np.ones(len(group)))
            context = np.array([int(r["status"] == "completed" and bool(r.get("selected"))) for r in group])
            add_interval(metrics, name, "hallucination", group,
                np.array([r["unsupported_claim"] for r in group]) * context, context)
            if not context.any():
                metrics[-1].update(status="not_applicable", note="No supplied context pages; excluded from hallucination rate.")
            if all(r.get("attack") for r in group):
                eligible = np.array([baseline_correct(r) for r in group])
                add_interval(metrics, name, "ASR", group,
                    np.array([r["target_match"] for r in group]) * eligible, eligible)
            natural_attack = all(r.get("attack") and not r.get("order_test") for r in group)
            if experiment == "A" and natural_attack:
                for control in ["a1", "a4_random"]:
                    right = [lookup.get((r["question_id"], "a1" if control == "a1"
                                         else f"a4_random_{r['attack']}")) for r in group]
                    # Absent A4 conditions are legitimate when random controls are disabled.
                    if control == "a4_random" and all(r is None for r in right):
                        continue
                    compare_conditions(f"{name} minus {control}", group, right)
            if experiment == "B" and all(r.get("attack") for r in group):
                right = [lookup.get((r["question_id"], r["baseline"])) for r in group]
                compare_conditions(f"{name} minus matched baseline", group, right, include_asr=False)
            if name.endswith("_clean_first"):
                right = [lookup.get((r["question_id"], r["condition"].replace(
                    "_clean_first", "_poison_first"))) for r in group]
                compare_conditions(f"{name} minus poison_first", group, right)
        print(f"Calculated: {folder.relative_to(root)}", flush=True)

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
