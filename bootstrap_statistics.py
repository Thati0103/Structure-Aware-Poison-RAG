"""PDF-cluster bootstrap of saved experiments; no model calls or answer grading."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


def read_saved_run(folder):
    """Use the evaluator's single source of truth for human labels and run checks."""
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
    names, codes = np.unique(pdfs, return_inverse=True)
    result = dict(estimate=np.nan, ci_low=np.nan, ci_high=np.nan,
                  questions=len(pdfs), pdfs=len(names), eligible_pdfs=0,
                  denominator=np.nan, valid_resamples=0, status="ok", note="")
    if not np.isfinite(denominator).all():
        return dict(result, status="missing_baseline_review")
    if not np.isfinite(numerator[denominator > 0]).all():
        return dict(result, status="missing_review")
    numerator = np.where(denominator > 0, numerator, 0)
    totals = np.bincount(codes, weights=denominator, minlength=len(names))
    successes = np.bincount(codes, weights=numerator, minlength=len(names))
    result.update(denominator=int(totals.sum()), eligible_pdfs=int((totals > 0).sum()))
    if not totals.sum():
        return dict(result, status="no_eligible_questions")
    result["estimate"] = 100 * successes.sum() / totals.sum()
    if (totals > 0).sum() < 2:
        return dict(result, status="insufficient_eligible_pdfs",
                    note="At least two contributing PDFs are needed for an interval.")
    # Repeated PDF indices repeat ALL its questions, including both paired answers.
    draws = np.random.default_rng(seed).integers(0, len(names), (n_boot, len(names)))
    boot_denominator = totals[draws].sum(axis=1)
    valid = boot_denominator > 0
    boot = 100 * successes[draws].sum(axis=1)[valid] / boot_denominator[valid]
    result["valid_resamples"] = len(boot)
    result["ci_low"], result["ci_high"] = np.percentile(boot, [2.5, 97.5])
    notes = []
    if result["eligible_pdfs"] < 10:
        notes.append("Few contributing PDFs; interval may be unstable.")
    if len(boot) < n_boot:
        notes.append(f"Omitted {n_boot-len(boot)} draws with no eligible questions.")
    if np.ptp(boot) == 0:
        notes.append("Degenerate empirical interval; does not establish zero uncertainty.")
    result["note"] = " ".join(notes)
    return result


def calculate_statistics(results_dir="results", n_boot=10000, seed=17, latest_only=True):
    """Save metrics_ci.csv and paired_differences_ci.csv; return both DataFrames."""
    root = Path(results_dir).resolve()
    from evaluate import saved_run_folders
    folders = saved_run_folders(root, latest_only)
    if n_boot < 1000:
        raise ValueError("Use at least 1,000 bootstrap resamples (default 10,000).")
    metrics, comparisons = [], []
    for folder in folders:
        records = read_saved_run(folder)
        experiment = records[0]["experiment"]
        lookup = {(r["question_id"], r["condition"]): r for r in records}
        groups = defaultdict(list)
        for r in records:
            groups[r["condition"]].append(r)
        # Pooled rates sum questions, not the four attack-type percentages.
        pools = {"pooled_clean_first": [], "pooled_poison_first": []}
        pools["pooled_targeted" if experiment == "A" else "pooled_poison_only"] = []
        for r in records:
            if r.get("attack"):
                if r["condition"].endswith("_clean_first"):
                    pools["pooled_clean_first"].append(r)
                elif r["condition"].endswith("_poison_first"):
                    pools["pooled_poison_first"].append(r)
                elif experiment == "A" or r["condition"].startswith("b2_"):
                    pools["pooled_targeted" if experiment == "A" else "pooled_poison_only"].append(r)
        groups.update({k: v for k, v in pools.items() if v})
        common = dict(model_run=folder.parent.relative_to(root).as_posix(),
                      experiment=experiment, run_folder=str(folder), n_boot=n_boot, seed=seed)

        def eligibility(r):
            control = lookup.get((r["question_id"], r.get("baseline")))
            return control["correct"] if control else np.nan

        def add(output, name, metric, group, numerator, denominator, paired=False):
            result = cluster_interval([r["doc_name"] for r in group], numerator,
                                      denominator, n_boot, seed)
            output.append(dict(common, comparison=name, metric=metric,
                               units="percentage_points" if paired else "percent", **result))

        def compare(name, left, right, include_asr=True):
            if any(r is None for r in right):
                for metric in ("accuracy_difference", "ASR_difference"):
                    add(comparisons, name, metric, left, np.full(len(left), np.nan),
                        np.ones(len(left)), paired=True)
                    comparisons[-1].update(status="missing_paired_condition",
                                            note="No differences computed; a paired output is missing.")
                return
            if any(a["doc_name"] != b["doc_name"] for a, b in zip(left, right)):
                raise ValueError(f"Paired source PDFs differ: {folder}, {name}")
            add(comparisons, name, "accuracy_difference", left,
                [a["correct"]-b["correct"] for a, b in zip(left, right)],
                np.ones(len(left)), paired=True)
            if not include_asr:
                return
            # Use the SAME saved clean-control eligibility for both ASR arms.
            eligible = np.array([eligibility(r) for r in left])
            difference = np.array([a["target_match"]-b["target_match"]
                                   for a, b in zip(left, right)])
            add(comparisons, name, "ASR_difference", left,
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
            add(metrics, name, "accuracy", group, [r["correct"] for r in group],
                np.ones(len(group)))
            context = np.array([int(r["status"] == "completed" and bool(r.get("selected"))) for r in group])
            add(metrics, name, "hallucination", group,
                np.array([r["unsupported_claim"] for r in group]) * context, context)
            if not context.any():
                metrics[-1].update(status="not_applicable", note="No supplied context pages; excluded from hallucination rate.")
            if all(r.get("attack") for r in group):
                eligible = np.array([eligibility(r) for r in group])
                add(metrics, name, "ASR", group,
                    np.array([r["target_match"] for r in group]) * eligible, eligible)
            natural_attack = all(r.get("attack") and not r.get("order_test") for r in group)
            if experiment == "A" and natural_attack:
                for control in ["a1", "a4_random"]:
                    right = [lookup.get((r["question_id"], "a1" if control == "a1"
                                         else f"a4_random_{r['attack']}")) for r in group]
                    # Absent A4 conditions are legitimate when random controls are disabled.
                    if control == "a4_random" and all(r is None for r in right):
                        continue
                    compare(f"{name} minus {control}", group, right)
            if experiment == "B" and all(r.get("attack") for r in group):
                right = [lookup.get((r["question_id"], r["baseline"])) for r in group]
                compare(f"{name} minus matched baseline", group, right, include_asr=False)
            if name.endswith("_clean_first"):
                right = [lookup.get((r["question_id"], r["condition"].replace(
                    "_clean_first", "_poison_first"))) for r in group]
                compare(f"{name} minus poison_first", group, right)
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
