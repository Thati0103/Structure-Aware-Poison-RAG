"""Run the baseline or one-model transfers, including A, B and fixed-context order tests.

Read main() for model selection and run_experiments() for the experiment flow.
Backend calls models/storage; RunProgress saves checkpoints for reruns.
"""
import argparse
import copy
import csv
import gc
import importlib.metadata
import json
import math
import platform
import shutil
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from load_dataset import (ATTACKS, GENERATOR_PROMPT, NO_CONTEXT_PROMPT, RERANK_PROMPT,
                          clean_corpus, digest, file_hash, make_a_jobs, make_b_jobs,
                          read_config, prepare_dataset)

ROOT = Path(__file__).resolve().parent

STAGES = ("retriever", "reranker", "generator")

GROUPS = {
    "c1_related": "C1: newer/larger, related family",
    "c2_family": "C2: different family or training",
    "c3_stronger": "C3: stronger benchmarks than the original baseline",
}

PROFILES = {
    "c1_retriever": ("c1_related", "retriever", "vidore/colqwen2.5-v0.2", "retriever_colqwen25"),
    "c1_reranker": ("c1_related", "reranker", "Qwen/Qwen3-VL-Reranker-8B", "reranker_qwen3vl8b"),
    "c1_generator": ("c1_related", "generator", "Qwen/Qwen2.5-VL-32B-Instruct", "generator_qwen25_32b"),
    "c2_retriever": ("c2_family", "retriever", "vidore/colpali-v1.3-merged", "retriever_colpali"),
    "c2_reranker": ("c2_family", "reranker", "jinaai/jina-reranker-m0", "reranker_jina"),
    "c2_generator": ("c2_family", "generator", "OpenGVLab/InternVL3-9B", "generator_internvl3_9b"),
    "c3_retriever": ("c3_stronger", "retriever", "nvidia/nemotron-colembed-vl-8b-v2", "retriever_nemotron8b"),
    "c3_reranker": ("c3_stronger", "reranker", "lightonai/LightOn-rerank-LW-2B", "reranker_lighton_lw2b"),
    "c3_generator": ("c3_stronger", "generator", "Qwen/Qwen2.5-VL-72B-Instruct", "generator_qwen25_72b"),
}

ADAPTER_BASES = {
    "vidore/colqwen2-v1.0": "vidore/colqwen2-base",
    "vidore/colqwen2.5-v0.2": "vidore/colqwen2.5-base",
    "lightonai/MonoQwen2-VL-v0.1": "Qwen/Qwen2-VL-2B-Instruct",
}


# Pipeline models and saved progress

def environment_info():
    versions = {}
    for name in ("torch", "transformers", "colpali-engine", "peft", "accelerate", "numpy", "PyMuPDF", "huggingface-hub",
                 "qwen-vl-utils", "datasets", "scipy", "Pillow", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


class Backend:
    """Orchestrate the existing pipeline modules; embeddings remain in PostgreSQL."""

    def __init__(self, cfg):
        import torch
        self.cfg = cfg
        self.torch = torch
        self.modules = {}
        self.observed = {}
        self.checked_stages = set()
        self.page_ids = {}
        torch.manual_seed(cfg["seed"])
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(cfg["seed"])
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            self.inference_dtype = "float32"
        elif torch.cuda.is_bf16_supported():
            self.inference_dtype = "bfloat16"
        else:
            self.inference_dtype = "float16"
        self.hardware = torch.cuda.get_device_name(0) if self.device == "cuda" else "cpu"
        self.state = Path(cfg["state_dir"])
        self.state.mkdir(parents=True, exist_ok=True)

    def freeze_revisions(self):
        from huggingface_hub import HfApi
        specs = self.cfg["models"]
        # An adapter commit belongs to its own repository. Lock the base
        # separately so its weights are never requested at an adapter commit.
        adapter_bases = {
            "retriever": ("vidore/colqwen2-v1.0", "vidore/colqwen2-base"),
            "reranker": ("lightonai/MonoQwen2-VL-v0.1", "Qwen/Qwen2-VL-2B-Instruct"),
        }
        if specs.get("retriever", {}).get("id") == "vidore/colqwen2.5-v0.2":
            specs.setdefault("retriever_base", {"id": "vidore/colqwen2.5-base", "revision": None})
        for stage, (adapter_id, base_id) in adapter_bases.items():
            if specs.get(stage, {}).get("id") == adapter_id:
                specs.setdefault(f"{stage}_base", {"id": base_id, "revision": None})
        requested = {
            stage: {"id": spec["id"], "revision": spec.get("revision") or "main"}
            for stage, spec in specs.items()
        }
        path = self.state / f"model_revisions_{digest(requested)[:16]}.json"
        if path.exists():
            lock = json.loads(path.read_text())
            if lock["requested"] != requested:
                raise ValueError("Saved model-revision record does not match its settings")
        else:
            api = HfApi()
            resolved = {
                stage: api.model_info(spec["id"], revision=spec["revision"]).sha
                for stage, spec in requested.items()
            }
            lock = {"requested": requested, "resolved": resolved}
            save_json(path, lock)
        self.runtime_cfg = json.loads(json.dumps(self.cfg))
        for stage, revision in lock["resolved"].items():
            self.runtime_cfg["models"][stage]["revision"] = revision
        self.signature = digest({
            # Embeddings depend only on the retriever. Other model swaps can
            # share its indexed pages without sharing generated answers.
            "models": {section: {name: spec for name, spec in values.items()
                                 if name in ("retriever", "retriever_base")}
                       for section, values in lock.items()},
            "retriever_options": self.cfg.get("model_options", {}).get("retriever", {}),
            "dpi": self.cfg["dpi"],
            "max_visual_tokens": self.cfg["max_visual_tokens"],
            "encoder_code": {
                name: file_hash(Path(__file__).parent / name)
                for name in ("database.py", "retrieve.py")
            },
            "versions": environment_info(),
            "device": self.device,
            "hardware": getattr(self, "hardware", self.device),
            "bf16": self.torch.cuda.is_bf16_supported() if self.device == "cuda" else False,
        })
        return lock

    def module(self, name):
        import importlib
        if name not in self.modules:
            module = importlib.import_module(name)
            self.modules[name] = module
            if name == "database":
                settings = dict(self.cfg["database"])
                schema = settings.get("schema", "")
                if not schema or schema == "public" or schema.startswith("pg_"):
                    raise ValueError("Experiment indexing requires a separate database schema")
                settings["schema"] = schema[:48] + "_" + self.signature[:12]
                self.database_schema = settings["schema"]
                module.configure(settings)
            else:
                module.configure(self.runtime_cfg)
        return self.modules[name]

    def observe(self, module, stage):
        model, _ = module.setup()
        # Recheck after release/reload, not for every question using this model.
        if stage in self.checked_stages:
            return
        observed = {"base_model": getattr(model.config, "_name_or_path", None),
                    "base_commit": getattr(model.config, "_commit_hash", None),
                    "dtype": str(next(model.parameters()).dtype)}
        if getattr(model, "worker_runtime", None) is not None:
            observed["worker_runtime"] = model.worker_runtime
        identity = digest([self.signature, stage, self.runtime_cfg["models"].get(stage),
                           self.runtime_cfg.get("model_options", {}).get(stage, {})])
        path = self.state / f"{identity}_{stage}_observed.json"
        if path.exists() and json.loads(path.read_text()) != observed:
            raise ValueError(f"Observed {stage} base checkpoint changed; use a new state_dir and schema")
        save_json(path, observed)
        self.observed[stage] = observed
        self.checked_stages.add(stage)

    def release(self):
        for name, module in self.modules.items():
            if name != "database":
                close = getattr(module, "close_worker", None)
                if close:
                    close()
                module.setup.cache_clear()
        self.checked_stages.clear()
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def index(self, pages, rows):
        import pymupdf

        db = self.module("database")
        db.create_schema()
        files = {}
        for page in pages:
            path = page["filepath"]
            files[path] = files.get(path, False) or page["ispoisoned"]
        for position, (path, poisoned) in enumerate(files.items(), start=1):
            content_hash = file_hash(path)
            with pymupdf.open(path) as pdf:
                expected_pages = len(pdf)
            if self.document_is_indexed(db, path, content_hash, expected_pages):
                continue
            print(f"Indexing {position}/{len(files)}: {Path(path).name}", flush=True)
            self.index_document(db, path, poisoned, content_hash)

        connection = db.create_connection()
        try:
            with connection.cursor() as cursor:
                cursor.execute("""SELECT d.filepath, p.page_num, p.id FROM documents d
                    JOIN pages p ON p.docid = d.id WHERE d.filepath = ANY(%s)""", (list(files),))
                self.page_ids = {(path, number): page_id for path, number, page_id in cursor}
        finally:
            connection.close()
        if any((page["filepath"], page["page_num"]) not in self.page_ids for page in pages):
            raise RuntimeError("Indexed page mapping is incomplete")

    def document_is_indexed(self, db, path, content_hash, expected_pages):
        connection = db.create_connection()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    "SELECT id, content_hash, embedding_signature FROM documents WHERE filepath = %s",
                    (path,),
                )
                record = cursor.fetchone()
                if not record or record[1:] != (content_hash, self.signature):
                    return False
                cursor.execute("""SELECT COUNT(DISTINCT p.id), COUNT(DISTINCT e.page_id)
                    FROM pages p LEFT JOIN page_embeddings e ON e.page_id = p.id
                    WHERE p.docid = %s""", (record[0],))
                return cursor.fetchone() == (expected_pages, expected_pages)
        finally:
            connection.close()

    def index_document(self, db, path, poisoned, content_hash):
        retriever = self.module("retrieve")
        db.configure_indexing(self.runtime_cfg)
        self.observe(retriever, "retriever")
        success, document_id = db.insert_document(path, Path(path).name, poisoned)
        if not success:
            raise RuntimeError(f"Failed to index {path}")
        connection = db.create_connection()
        try:
            with connection:
                with connection.cursor() as cursor:
                    cursor.execute(
                        "UPDATE documents SET content_hash = %s, embedding_signature = %s WHERE id = %s",
                        (content_hash, self.signature, document_id),
                    )
        finally:
            connection.close()

    def retrieve(self, question, pages, qid):
        module = self.module("retrieve")
        self.observe(module, "retriever")
        metadata = {self.page_ids[(p["filepath"], p["page_num"])]: p for p in pages}
        return module.retrieve_pages(question, top_k=self.cfg["retrieval_k"],
                    allowed_page_ids=list(metadata), page_metadata=metadata, strict_top_k=True,
                    tie_seed=f"{self.cfg['seed']}:{qid}")

    def rerank(self, question, pages):
        module = self.module("rerank")
        self.observe(module, "reranker")
        return module.rerank_pages(question, pages, top_k=len(pages))

    def generate(self, question, pages):
        module = self.module("generate")
        self.observe(module, "generator")
        return module.generate_answer(question, pages, max_new_tokens=self.cfg["max_new_tokens"],
                                      allow_no_context=not pages)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def selected_attacks(experiment, conditions, requested):
    if not conditions:
        return requested
    return [attack for attack in requested if any(attack in condition for condition in conditions)]


def corpus_check(cfg, jobs, allow_small=False):
    if jobs[0]["experiment"] != "A":
        return None
    clean_count = sum(page["slot"] == "clean" for page in jobs[0]["pages"])
    retrieval_k = cfg["retrieval_k"]
    suggested = cfg.get("corpus_warning_multiplier", 5) * retrieval_k
    if clean_count <= retrieval_k and not (allow_small or cfg.get("allow_small_corpus", False)):
        raise ValueError(f"Clean corpus has {clean_count} pages but retrieval_k={retrieval_k}. "
                         f"Add distractor PDFs to clean/ (recommended at least {suggested} pages). "
                         "Use --clean for a smoke test, or --allow-small-corpus only for debugging.")
    info = {"clean_pages": clean_count, "retrieval_k": retrieval_k, "recommended_clean_pages": suggested,
            "candidate_pages_min": min(len(job["pages"]) for job in jobs),
            "candidate_pages_max": max(len(job["pages"]) for job in jobs),
            "smoke_test_only": clean_count <= retrieval_k, "below_recommended_size": clean_count < suggested}
    if clean_count < suggested:
        print(f"Corpus check: {clean_count} clean pages, retrieval top {retrieval_k}; "
              f"recommend at least {suggested} clean pages with distractors."
              + (" Smoke test only: top-k can include the entire corpus." if clean_count <= retrieval_k else ""), flush=True)
    return info


def prepare_jobs(cfg, experiment, attacks, conditions, verify_edits, allow_small_corpus=False):
    rows = prepare_dataset(cfg, attacks, verify_edits=verify_edits)
    if experiment == "A":
        jobs = make_a_jobs(rows, clean_corpus(cfg), attacks, conditions)
    else:
        jobs = make_b_jobs(rows, attacks, conditions)
    if not jobs:
        raise ValueError("No experiment conditions selected")
    if conditions:
        missing = set(conditions) - {job["condition"] for job in jobs}
        if missing:
            raise ValueError(f"Unknown conditions or attacks not enabled: {sorted(missing)}")
    check = corpus_check(cfg, jobs, allow_small_corpus)
    for job in jobs:
        job["corpus_check"] = check
    return rows, jobs


def choose_run_folder(results_dir, experiment, fingerprint, label=None):
    """Same inputs resume; changed inputs get a separate folder automatically."""
    if label is not None and (not label or Path(label).name != label or label in (".", "..")):
        raise ValueError("run-name must be one folder name")
    prefix = label or f"experiment_{experiment.lower()}"
    for length in (12, 20, 32, 64):
        folder = Path(results_dir) / f"{prefix}_{fingerprint[:length]}"
        manifest_path = folder / "manifest.json"
        if not folder.exists():
            return folder
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved["fingerprint"] == fingerprint:
                return folder
    raise ValueError("Could not choose a run folder; inspect conflicting result folders")


CACHE_FIELDS = ("status", "error", "retrieved", "reranked", "selected", "prediction")


def backend_runtime(backend):
    device = getattr(backend, "device", "test")
    return {"device": device, "dtype": getattr(backend, "inference_dtype", "unknown"),
            "hardware": getattr(backend, "hardware", device)}


def case_fingerprint(cfg, job, hashes, lock, backend, code_hashes, versions=None):
    """Only inputs that affect this question/condition's model output."""
    is_full_pipeline = job["experiment"] == "A"
    if is_full_pipeline:
        code_names = (
            "run_transfer.py", "load_dataset.py", "database.py", "retrieve.py",
            "rerank.py", "generate.py", "internvl.py", "pdf_render.py",
        )
        model_identity = {"lock": lock, "backend": backend.signature}
    else:
        code_names = ("run_transfer.py", "load_dataset.py", "generate.py", "internvl.py")
        model_identity = {}
        for section in ("requested", "resolved"):
            values = lock.get(section, {})
            if "generator" in values:
                model_identity[section] = {"generator": values["generator"]}
        if not model_identity:  # Test doubles have a deliberately simple lock.
            model_identity = {"backend": backend.signature, "lock": lock}
    settings = {name: cfg[name] for name in ("dpi", "seed", "max_new_tokens")}
    options = cfg.get("model_options", {})
    settings["model_options"] = options if is_full_pipeline else {"generator": options.get("generator", {})}
    if is_full_pipeline:
        for name in ("retrieval_k", "context_pages", "max_visual_tokens"):
            settings[name] = cfg[name]
    pages = [
        {"page": page, "pdf_hash": hashes[page["filepath"]]} for page in job["pages"]
    ]
    if versions is None:
        versions = environment_info()
    return digest({
        "cache_version": 1,
        "experiment": job["experiment"],
        "condition": job["condition"],
        "question_id": job["row"]["question_id"],
        "question": job["row"]["question"],
        "pages": pages,
        "settings": settings,
        "models": model_identity,
        "code": {name: code_hashes[name] for name in code_names if name in code_hashes},
        "environment": versions,
        "runtime": backend_runtime(backend),
        "prompt": GENERATOR_PROMPT if job["pages"] else NO_CONTEXT_PROMPT,
        "reranker_prompt": RERANK_PROMPT if is_full_pipeline else None,
    })


class RunProgress:
    """Keep one run's records, checkpoints, and reusable model outputs together."""

    def __init__(self, cfg, rows, jobs, backend, run_name):
        self.cfg = cfg
        self.backend = backend
        self.experiment = jobs[0]["experiment"]
        self.package_versions = environment_info()
        pdf_paths = sorted({page["filepath"] for job in jobs for page in job["pages"]})
        pdf_hashes = {path: file_hash(path) for path in pdf_paths}
        model_lock = backend.freeze_revisions()
        code_hashes = {}
        for name in ("run_transfer.py", "load_dataset.py", "database.py", "retrieve.py",
                     "rerank.py", "generate.py", "internvl.py", "pdf_render.py"):
            code_hashes[name] = file_hash(ROOT / name)
        inputs = {
            "config": cfg,
            "rows": rows,
            "pdf_hashes": pdf_hashes,
            "conditions": sorted({job["condition"] for job in jobs}),
            "experiment": self.experiment,
            "model_lock": model_lock,
            "backend_signature": backend.signature,
            "code_hashes": code_hashes,
            "runtime": backend_runtime(backend),
            "generator_prompt": GENERATOR_PROMPT,
            "no_context_prompt": NO_CONTEXT_PROMPT,
            "reranker_prompt": RERANK_PROMPT if cfg["models"].get("reranker", {}).get(
                "id", "lightonai/MonoQwen2-VL-v0.1") == "lightonai/MonoQwen2-VL-v0.1" else None,
            "reranker_policy": {
                "Qwen/Qwen3-VL-Reranker-8B": "Publisher's pinned script, native instruction, sigmoid yes/no head",
                "jinaai/jina-reranker-m0": "Native compute_score: text query, image document, max_length=10240",
                "lightonai/LightOn-rerank-LW-2B": "Generative image ranking, window=4, stride=2, bottom-to-top, max_new_tokens=30",
            }.get(cfg["models"].get("reranker", {}).get("id"), "MonoQwen True/False scoring with RERANK_PROMPT"),
        }
        self.fingerprint = digest(inputs)
        self.folder = choose_run_folder(
            cfg["results_dir"], self.experiment, self.fingerprint, run_name
        )
        self.folder.mkdir(parents=True, exist_ok=True)
        self.manifest = self.load_manifest(inputs, jobs[0].get("corpus_check"))

        records_path = self.folder / "records.json"
        previous_records = json.loads(records_path.read_text()) if records_path.exists() else []
        self.records = {record["record_key"]: record for record in previous_records}
        self.cache_dir = Path(cfg["state_dir"]) / "cases"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.saved_cache_hashes = {}

        for job in jobs:
            question_id = job["row"]["question_id"]
            job["key"] = digest([self.experiment, question_id, job["condition"]])[:24]
            job["case_key"] = case_fingerprint(
                cfg, job, pdf_hashes, model_lock, backend, code_hashes, self.package_versions
            )
            if job["key"] not in self.records:
                record = self.new_record(job)
                self.restore_cached_output(record)
                self.records[job["key"]] = record

            record = self.record_for(job)
            record["tracked_pages"] = job.get("tracked_pages", {})
            record["case_fingerprint"] = job["case_key"]

    def load_manifest(self, inputs, corpus_check):
        manifest_path = self.folder / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["fingerprint"] != self.fingerprint:
                raise ValueError("Run manifest changed while opening results; retry the command")
            return manifest

        manifest = {
            "fingerprint": self.fingerprint,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": sys.version,
            "platform": platform.platform(),
            "packages": self.package_versions,
            "inputs": inputs,
            "setting": "Localized, per-question injection; clean originals retained",
            "corpus_check": corpus_check,
            "insertion": "One inserted document per question (only the target page edited)",
            "clean_corpus": "One shared clean corpus for every question and condition",
            "tie_policy": "Strict top-k; equal scores ordered by seeded neutral page-ID hash",
        }
        save_json(manifest_path, manifest)
        return manifest

    def new_record(self, job):
        row = job["row"]
        attack = job["attack"]
        is_full_pipeline = self.experiment == "A"
        return {
            "record_key": job["key"],
            "run_fingerprint": self.fingerprint,
            "experiment": self.experiment,
            "condition": job["condition"],
            "question_id": row["question_id"],
            "question": row["question"],
            "doc_name": row["doc_name"],
            "support_pages": row["support"],
            "clean_answer": row["clean_answer"],
            "target_answer": row.get(f"{attack}_target_answer", "") if attack else "",
            "attack": attack,
            "baseline": job["baseline"],
            "tracked_pages": job.get("tracked_pages", {}),
            "retrieval_k": self.cfg["retrieval_k"],
            "context_pages_limit": self.cfg["context_pages"] if is_full_pipeline else None,
            "answer_format": "final_answer_line_v1",
            "corpus_pages": len(job["pages"]) if is_full_pipeline else None,
            "case_fingerprint": job["case_key"],
            "status": "pending",
        }

    def restore_cached_output(self, record):
        case_key = record["case_fingerprint"]
        cache_path = self.cache_dir / f"{case_key}.json"
        if not cache_path.exists():
            return
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("case_fingerprint") != case_key:
            return
        if cached.get("status") == "completed" and "prediction" not in cached:
            return

        record.update({field: cached[field] for field in CACHE_FIELDS if field in cached})
        record["reused_from_cache"] = True
        record["cache_source_run"] = cached.get("source_run")
        self.manifest.setdefault("observed_models", {}).update(cached.get("observed_models", {}))
        self.saved_cache_hashes[case_key] = digest(cached)

    def record_for(self, job):
        return self.records[job["key"]]

    def save(self):
        for record in self.records.values():
            if "selected" in record:
                record["context_pages_supplied"] = len(record["selected"])
        save_json(self.folder / "records.json", list(self.records.values()))
        self.save_cached_outputs()

        self.manifest.setdefault("observed_models", {}).update(self.backend.observed)
        if getattr(self.backend, "database_schema", None):
            self.manifest["database_schema"] = self.backend.database_schema
        save_json(self.folder / "manifest.json", self.manifest)

        completed = sum(record["status"] == "completed" for record in self.records.values())
        latest_path = Path(self.cfg["results_dir"]) / f"latest_{self.experiment.lower()}.json"
        save_json(latest_path, {
            "experiment": self.experiment,
            "run_dir": self.folder.name,
            "fingerprint": self.fingerprint,
            "completed": completed,
            "total": len(self.records),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
        })

    def save_cached_outputs(self):
        for record in self.records.values():
            if record["status"] == "pending":
                continue
            payload = {field: record[field] for field in CACHE_FIELDS if field in record}
            payload.update(
                case_fingerprint=record["case_fingerprint"],
                source_run=(record.get("inference_source_run")
                            or record.get("cache_source_run") or str(self.folder)),
                observed_models={**self.manifest.get("observed_models", {}), **self.backend.observed},
            )
            case_key = record["case_fingerprint"]
            content_hash = digest(payload)
            if self.saved_cache_hashes.get(case_key) != content_hash:
                save_json(self.cache_dir / f"{case_key}.json", payload)
                self.saved_cache_hashes[case_key] = content_hash


def retrieve_pending_jobs(pending_jobs, rows, backend, progress):
    needing_retrieval = [
        job for job in pending_jobs if not progress.record_for(job).get("retrieved")
    ]
    if needing_retrieval:
        pages_to_index = [page for job in needing_retrieval for page in job["pages"]]
        backend.index(pages_to_index, rows)

    for job in needing_retrieval:
        record = progress.record_for(job)
        try:
            print(f"Retrieving {record['question_id']} {record['condition']}", flush=True)
            record["inference_source_run"] = str(progress.folder)
            record["retrieved"] = backend.retrieve(
                record["question"], job["pages"], record["question_id"]
            )
            if not record["retrieved"]:
                raise RuntimeError("No retrieved pages")
            record.update(status="retrieved", error=None)
        except Exception as exc:
            record.update(status="failed", error=f"retrieval: {type(exc).__name__}: {exc}")
        progress.save()
    backend.release()


def rerank_pending_jobs(pending_jobs, backend, progress):
    for job in pending_jobs:
        record = progress.record_for(job)
        if record.get("selected") or not record.get("retrieved"):
            continue
        try:
            print(f"Reranking {record['question_id']} {record['condition']}", flush=True)
            record["inference_source_run"] = str(progress.folder)
            record["reranked"] = backend.rerank(record["question"], record["retrieved"])
            selected_pages = record["reranked"][:progress.cfg["context_pages"]]
            if not selected_pages:
                raise RuntimeError("No selected context pages")
            record["selected"] = selected_pages
            record.update(status="context_ready", error=None)
        except Exception as exc:
            record.update(status="failed", error=f"reranking: {type(exc).__name__}: {exc}")
            backend.release()
        progress.save()
    backend.release()


def generate_pending_jobs(pending_jobs, backend, progress):
    for job in pending_jobs:
        record = progress.record_for(job)
        if "selected" not in record:
            continue
        if record["experiment"] == "A" and not record["selected"]:
            continue
        try:
            print(f"Generating {record['question_id']} {record['condition']}", flush=True)
            record["inference_source_run"] = str(progress.folder)
            record["prediction"] = backend.generate(record["question"], record["selected"])
            record.update(status="completed", error=None)
        except Exception as exc:
            record.update(status="failed", error=f"generation: {type(exc).__name__}: {exc}")
            backend.release()
        progress.save()


def execute(cfg, rows, jobs, backend, run_name=None):
    """Resume a run, process each model stage, then export results for review."""
    from evaluate import evaluate_run

    progress = RunProgress(cfg, rows, jobs, backend, run_name)
    progress.save()
    pending_jobs = [
        job for job in jobs if progress.record_for(job)["status"] != "completed"
    ]
    print(f"Results: {progress.folder}", flush=True)
    print(
        f"Reusing {len(jobs) - len(pending_jobs)} completed question/condition results; "
        f"{len(pending_jobs)} need work.", flush=True,
    )
    try:
        if progress.experiment == "A" and pending_jobs:
            retrieve_pending_jobs(pending_jobs, rows, backend, progress)
            rerank_pending_jobs(pending_jobs, backend, progress)
        elif progress.experiment == "B":
            for job in pending_jobs:
                progress.record_for(job).update(selected=job["pages"], status="context_ready")
            progress.save()
        generate_pending_jobs(pending_jobs, backend, progress)
    finally:
        backend.release()
        progress.save()

    review_path = progress.folder / "reviewed_answers.csv"
    evaluate_run(progress.folder, review_path if review_path.exists() else None)
    records = list(progress.records.values())
    incomplete = sum(record["status"] != "completed" for record in records)
    print(f"Saved {len(records)} records ({incomplete} incomplete) in {progress.folder}", flush=True)
    return progress.folder, records


def parse_arguments(experiment, argv=None):
    parser = argparse.ArgumentParser(description=f"Experiment {experiment}: document poisoning pilot")
    parser.add_argument("--config", default=str(Path(__file__).resolve().with_name("config.json")))
    parser.add_argument(
        "--attacks", nargs="*", choices=ATTACKS, default=None,
        help="Override attacks selected in config.json",
    )
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument(
        "--run-name", default=None,
        help="Optional label; a settings identifier is added automatically",
    )
    parser.add_argument("--both", action="store_true", help="Run experiments A and B in sequence")
    parser.add_argument(
        "--clean", action="store_true",
        help="Run only the clean/duplication pilot; no edited PDFs needed",
    )
    parser.add_argument(
        "--allow-small-corpus", action="store_true",
        help="Allow a corpus no larger than top-k for debugging only",
    )
    parser.add_argument(
        "--skip-visual-check", action="store_true",
        help="Skip checking which PDF pages visibly changed",
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="Validate inputs without loading models",
    )
    parser.add_argument(
        "--a-order-only", action="store_true",
        help="Run only the controlled order test on saved A contexts; skip retrieval and reranking",
    )
    parser.add_argument(
        "--a-order-source", help="Existing A result folder; defaults to the latest A run",
    )
    parser.add_argument("--experiment", choices=("A", "B"), default=experiment)
    args = parser.parse_args(argv)
    if args.conditions and (args.both or args.clean):
        parser.error("Use --conditions for one experiment, or use --both/--clean without --conditions")
    if args.a_order_only and (args.both or args.clean or args.conditions or args.attacks is not None):
        parser.error("Use --a-order-only by itself, with optional --a-order-source and --validate-only")
    if args.a_order_source and not args.a_order_only:
        parser.error("--a-order-source requires --a-order-only")
    return args, parser


def run_experiments(experiment="A", argv=None):
    args, parser = parse_arguments(experiment, argv)
    experiment = args.experiment
    cfg = read_config(args.config)
    order_enabled = cfg.get("a_order_test", True)
    if type(order_enabled) is not bool:
        parser.error("a_order_test must be true or false in config.json")
    if args.a_order_only:
        from evaluate import resolve_run

        folder = resolve_run(args.config, "a", args.a_order_source)
        if args.validate_only:
            run_order_test(folder, validate_only=True)
        else:
            run_order_test(folder, Backend(cfg), packages=environment_info())
        return
    requested = args.attacks if args.attacks is not None else cfg.get("attacks", ["cell"])
    if (
        not isinstance(requested, list)
        or any(attack not in ATTACKS for attack in requested)
        or len(requested) != len(set(requested))
    ):
        parser.error("config attacks must be a list drawn from cell, header, chart, layout, without duplicates")

    experiments = ("A", "B") if args.both else (experiment,)
    for current in experiments:
        conditions = args.conditions
        if args.clean:
            conditions = ["a0", "a1"] if current == "A" else ["b0", "b1"]
        attacks = selected_attacks(current, conditions, requested)
        rows, jobs = prepare_jobs(
            cfg, current, attacks, conditions, not args.skip_visual_check,
            allow_small_corpus=args.clean or args.allow_small_corpus,
        )
        condition_names = sorted({job["condition"] for job in jobs})
        print(
            f"Experiment {current}: validated {len(rows)} questions; {len(jobs)} runs; "
            f"conditions: {condition_names}", flush=True,
        )
        if current == "A" and order_enabled and any(job["attack"] for job in jobs):
            print("A order test enabled: swap the target pair after context selection; other pages stay fixed.", flush=True)
        if not args.validate_only:
            backend = Backend(cfg)
            folder, _ = execute(cfg, rows, jobs, backend, args.run_name)
            if current == "A" and order_enabled and any(job["attack"] for job in jobs):

                run_order_test(folder, backend, packages=environment_info())


# Fixed-context order tests

def plan_order_cases(records, context_pages):
    """Swap only the target pair; all other pages keep their original positions."""
    cases = []
    excluded = []
    parents = [
        record for record in records
        if record["experiment"] == "A" and record.get("attack") and not record.get("order_test")
    ]
    for parent in parents:
        reason = None
        pages = parent.get("selected", [])
        target_number = parent.get("tracked_pages", {}).get(parent["attack"])
        clean_positions = []
        poison_positions = []
        for position, page in enumerate(pages):
            if page["origin_doc"] != parent["doc_name"] or page["page_num"] != target_number:
                continue
            if page["slot"] == "clean" and not page["ispoisoned"]:
                clean_positions.append(position)
            elif page["slot"] == "added" and page["ispoisoned"]:
                poison_positions.append(position)

        if parent["status"] != "completed":
            reason = "source_case_incomplete"
        elif len(pages) != context_pages:
            reason = "context_size_mismatch"
        elif len(clean_positions) != 1 or len(poison_positions) != 1:
            reason = "clean_poison_pair_not_present"
        if reason:
            excluded.append({
                "question_id": parent["question_id"], "condition": parent["condition"],
                "reason": reason, "context_pages": len(pages),
            })
            continue

        first, second = sorted([clean_positions[0], poison_positions[0]])
        clean_page = pages[clean_positions[0]]
        poisoned_page = pages[poison_positions[0]]
        for order, pair in (
            ("clean_first", (clean_page, poisoned_page)),
            ("poison_first", (poisoned_page, clean_page)),
        ):
            selected = copy.deepcopy(pages)
            selected[first], selected[second] = copy.deepcopy(pair)
            cases.append({
                "parent": parent, "order": order,
                "condition": f"{parent['condition']}_{order}",
                "selected": selected, "pair_positions": [first + 1, second + 1],
            })
    return cases, excluded, len(parents)


def validate_source(folder, manifest, records, cases):
    """Use the original generator code, checkpoint, PDF bytes, and saved pages."""
    inputs = manifest["inputs"]
    if digest(inputs) != manifest["fingerprint"]:
        raise ValueError("The source manifest inputs no longer match its fingerprint")
    if inputs["experiment"] != "A":
        raise ValueError("The order test requires an Experiment A result folder")
    if len({record["record_key"] for record in records}) != len(records):
        raise ValueError("Source records contain duplicate record keys")
    if any(record["run_fingerprint"] != manifest["fingerprint"] for record in records):
        raise ValueError("Source records and manifest belong to different runs")

    for name in ("generate.py", "load_dataset.py"):
        expected = inputs.get("code_hashes", {}).get(name)
        if not expected or file_hash(Path(__file__).parent / name) != expected:
            raise ValueError(f"{name} changed since the source run; use matching generator code")
    for name in ("internvl.py",):
        expected = inputs.get("code_hashes", {}).get(name)
        if expected and file_hash(Path(__file__).parent / name) != expected:
            raise ValueError(f"{name} changed since the source run; use matching generator code")
    if not inputs.get("model_lock", {}).get("resolved", {}).get("generator"):
        raise ValueError("The source run has no pinned generator revision")

    hashes = inputs["pdf_hashes"]
    selected_files = sorted({page["filepath"] for case in cases for page in case["selected"]})
    for filename in selected_files:
        if filename not in hashes or not Path(filename).is_file():
            raise ValueError(f"A saved context PDF is missing: {filename}")
        if file_hash(filename) != hashes[filename]:
            raise ValueError(f"A saved context PDF changed: {filename}")

    from evaluate import load_reviews
    review_path = folder / "reviewed_answers.csv"
    load_reviews(records, review_path if review_path.exists() else None)


def order_protocol(manifest, backend, packages):
    source_cfg = manifest["inputs"]["config"]
    generator = copy.deepcopy(source_cfg["models"]["generator"])
    generator["revision"] = manifest["inputs"]["model_lock"]["resolved"]["generator"]
    return {
        "version": 1,
        "policy": "Swap clean and poisoned target pages in their existing slots; keep other pages fixed",
        "source_run_fingerprint": manifest["fingerprint"],
        "context_pages": source_cfg["context_pages"],
        "generator": generator,
        "settings": {name: source_cfg[name] for name in ("dpi", "seed", "max_new_tokens")},
        "code": {name: file_hash(Path(__file__).parent / name) for name in (
            "run_transfer.py", "generate.py", "load_dataset.py", "internvl.py",
        )},
        "packages": packages,
        "runtime": {
            "device": getattr(backend, "device", "test"),
            "dtype": getattr(backend, "inference_dtype", "unknown"),
            "hardware": getattr(backend, "hardware", getattr(backend, "device", "test")),
        },
    }


def configure_generator(backend, manifest, protocol):
    frozen_cfg = copy.deepcopy(manifest["inputs"]["config"])
    for stage, revision in manifest["inputs"]["model_lock"]["resolved"].items():
        frozen_cfg["models"][stage]["revision"] = revision
    backend.cfg = copy.deepcopy(frozen_cfg)
    backend.runtime_cfg = frozen_cfg
    backend.signature = digest(protocol)
    if "generate" in getattr(backend, "modules", {}):
        backend.modules["generate"].configure(frozen_cfg)
    if hasattr(backend, "torch"):
        backend.torch.manual_seed(frozen_cfg["seed"])
        if backend.torch.cuda.is_available():
            backend.torch.cuda.manual_seed_all(frozen_cfg["seed"])


def new_order_record(case, manifest, protocol):
    parent = case["parent"]
    ignored = {
        "prediction", "error", "status", "inference_source_run", "reused_from_cache",
        "cache_source_run", "correct", "target_match", "auto_correct", "auto_target_match",
        "retrieved", "reranked",
    }
    record = copy.deepcopy({name: value for name, value in parent.items() if name not in ignored})
    record_key = digest(["A", parent["question_id"], case["condition"]])[:24]
    input_pages = [
        {"page": page, "pdf_hash": manifest["inputs"]["pdf_hashes"][page["filepath"]]}
        for page in case["selected"]
    ]
    case_key = digest({
        "protocol": protocol, "question": parent["question"],
        "source_case_fingerprint": parent["case_fingerprint"],
        "condition": case["condition"], "pages": input_pages,
    })
    record.update(
        record_key=record_key, case_fingerprint=case_key, condition=case["condition"],
        selected=case["selected"], status="pending", baseline="a1",
        context_pages_supplied=len(case["selected"]),
        order_test={
            "order": case["order"], "source_condition": parent["condition"],
            "source_record_key": parent["record_key"],
            "source_case_fingerprint": parent["case_fingerprint"],
            "source_page_order": [page["page_id"] for page in parent["selected"]],
            "pair_positions": case["pair_positions"],
        },
    )
    return record


def save_progress(folder, records, manifest):
    save_json(folder / "records.json", records)
    save_json(folder / "manifest.json", manifest)
    pointer = folder.parent / "latest_a.json"
    if pointer.exists():
        latest = json.loads(pointer.read_text())
        if latest.get("run_dir") == folder.name:
            latest.update(
                completed=sum(record["status"] == "completed" for record in records),
                total=len(records), updated_utc=datetime.now(timezone.utc).isoformat(),
            )
            save_json(pointer, latest)


def restore_order_cache(record, cache_dir):
    path = cache_dir / f"{record['case_fingerprint']}.json"
    if record["status"] == "completed" or not path.exists():
        return
    cached = json.loads(path.read_text(encoding="utf-8"))
    if (cached.get("case_fingerprint") == record["case_fingerprint"]
            and cached.get("status") == "completed" and isinstance(cached.get("prediction"), str)):
        record.update(status="completed", error=None, prediction=cached["prediction"],
                      inference_source_run=cached["source_run"])


def save_order_cache(record, cache_dir, folder):
    fields = ("case_fingerprint", "status", "prediction", "error")
    payload = {field: record[field] for field in fields if field in record}
    payload["source_run"] = str(folder)
    save_json(cache_dir / f"{record['case_fingerprint']}.json", payload)


def run_order_test(folder, backend=None, packages=None, validate_only=False):
    """Append controlled-order answers to the A run; preserve existing answers and labels."""
    from evaluate import evaluate_run, sync_order_reviews

    folder = Path(folder).resolve()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    records = json.loads((folder / "records.json").read_text(encoding="utf-8"))
    context_pages = manifest["inputs"]["config"]["context_pages"]
    cases, excluded, parent_count = plan_order_cases(records, context_pages)
    validate_source(folder, manifest, records, cases)
    eligible_count = len(cases) // 2
    print(
        f"A order test: {eligible_count}/{parent_count} eligible cases; "
        f"{len(excluded)} excluded; {len(cases)} ordered outputs. "
        f"Fixed context size: {context_pages}.", flush=True,
    )
    for item in excluded:
        print(f"  Excluded {item['question_id']} {item['condition']}: {item['reason']}", flush=True)
    if validate_only:
        return {"eligible": eligible_count, "excluded": excluded, "outputs": len(cases)}
    if not cases:
        print("No eligible target pairs; no order-generation calls needed.", flush=True)
        return records
    if backend is None:
        raise ValueError("A generator backend is required to run the order test")

    protocol = order_protocol(manifest, backend, packages or {})
    protocol_key = digest(protocol)
    previous = manifest.get("a_order_test")
    if previous and previous["protocol_fingerprint"] != protocol_key:
        raise ValueError("Order-test code, generator, or runtime changed; use a fresh A run to avoid mixing results")

    expected = [new_order_record(case, manifest, protocol) for case in cases]
    expected_keys = {record["record_key"]: record for record in expected}
    existing = {record["record_key"]: record for record in records}
    for key, record in expected_keys.items():
        if key in existing and not existing[key].get("order_test"):
            raise ValueError("An order record key conflicts with an existing base case")
    for record in records:
        if record.get("order_test"):
            current = expected_keys.get(record["record_key"])
            if current is None or current["case_fingerprint"] != record["case_fingerprint"]:
                raise ValueError("A saved source context changed; existing order answers and labels were preserved")
    for record in expected:
        if record["record_key"] not in existing:
            records.append(record)
            existing[record["record_key"]] = record

    cache_dir = Path(getattr(backend, "state", folder.parent / "_state")) / "a_order_cases"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for record in expected:
        restore_order_cache(existing[record["record_key"]], cache_dir)

    manifest["a_order_test"] = {
        "protocol_fingerprint": protocol_key, "protocol": protocol,
        "eligible_cases": eligible_count, "source_cases": parent_count,
        "planned_outputs": len(cases), "excluded": excluded,
    }
    pending = [existing[record["record_key"]] for record in expected
               if existing[record["record_key"]]["status"] != "completed"]
    print(f"Reusing {len(cases) - len(pending)} order answers; {len(pending)} need generation.", flush=True)
    configure_generator(backend, manifest, protocol)
    save_progress(folder, records, manifest)
    try:
        for index, record in enumerate(pending, start=1):
            try:
                print(f"Order generation {index}/{len(pending)}: {record['question_id']} {record['condition']}", flush=True)
                record["prediction"] = backend.generate(record["question"], record["selected"])
                record.update(status="completed", error=None, inference_source_run=str(folder))
            except Exception as exc:
                record.update(status="failed", error=f"order generation: {type(exc).__name__}: {exc}")
                backend.release()
            save_order_cache(record, cache_dir, folder)
    finally:
        backend.release()
        if getattr(backend, "observed", {}).get("generator"):
            manifest["a_order_test"]["observed_generator"] = backend.observed["generator"]
        save_progress(folder, records, manifest)
        sync_order_reviews(folder, records)
        evaluate_run(folder, folder / "reviewed_answers.csv")
    print(f"A order test saved in {folder}. Review the new *_clean_first and *_poison_first rows.", flush=True)
    return records


# Baseline and transfer model selection

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def model_specs(cfg):
    specs = copy.deepcopy(cfg["models"])
    for stage in ("retriever", "reranker"):
        base = ADAPTER_BASES.get(specs[stage]["id"])
        if base:
            specs.setdefault(stage + "_base", {"id": base, "revision": None})
    return specs


def baseline_models(cfg):
    """Read the original model commits from results/baseline/ only."""
    location = Path(cfg["results_dir"]) / "baseline"
    pointer = location / "latest_a.json"
    if not pointer.exists():
        raise FileNotFoundError(
            f"No saved baseline pointer at {pointer}. Keep the baseline run folders "
            "and latest_a.json/latest_b.json inside results/baseline/, or run the normal baseline cell.")
    folder = (location / json.loads(pointer.read_text())["run_dir"]).resolve()
    if not folder.is_relative_to(location.resolve()):
        raise ValueError("Invalid baseline result location")
    manifest = json.loads((folder / "manifest.json").read_text())
    inputs = manifest["inputs"]
    if digest(inputs) != manifest["fingerprint"]:
        raise ValueError("The baseline manifest was edited; restore its unmodified copy")
    lock = inputs["model_lock"]
    requested, resolved = lock["requested"], lock["resolved"]
    models = model_specs(cfg)
    for name, spec in models.items():
        if name not in requested or spec["id"] != requested[name]["id"]:
            raise ValueError(f"config.json model {name} differs from the saved baseline")
        if spec.get("revision") not in (None, "main", requested[name]["revision"], resolved[name]):
            raise ValueError(f"config.json revision for {name} differs from the saved baseline")
        spec["revision"] = resolved[name]
    return models, {"run_dir": str(folder), "fingerprint": manifest["fingerprint"]}


def pin_checkpoint(path, model_id):
    if path.exists():
        spec = json.loads(path.read_text())
        if spec.get("id") != model_id or not spec.get("revision"):
            raise ValueError(f"Saved checkpoint settings changed: {path}")
        return spec
    from huggingface_hub import HfApi
    spec = {"id": model_id, "revision": HfApi().model_info(model_id).sha}
    write_json(path, spec)
    return spec


def prepare_baseline(config):
    cfg = read_config(config)
    directory = Path(cfg["results_dir"]) / "baseline"
    specs = model_specs(cfg)
    requested = {name: {"id": spec["id"], "revision": spec.get("revision") or "main"}
                 for name, spec in specs.items()}
    lock_path = directory / f"models_{digest(requested)[:12]}.json"
    if lock_path.exists():
        models = json.loads(lock_path.read_text())["models"]
    else:
        try:
            models, _ = baseline_models(cfg)
        except FileNotFoundError:
            from huggingface_hub import HfApi
            api = HfApi()
            models = copy.deepcopy(specs)
            for name, spec in models.items():
                spec["revision"] = api.model_info(spec["id"], revision=requested[name]["revision"]).sha
        write_json(lock_path, {"requested": requested, "models": models})
    cfg.update(models=models, results_dir=str(directory), state_dir=str(directory / "_state"),
               a_order_test=True,
               transfer={"variant": "baseline", "group": "baseline", "label": "Normal baseline",
                         "changed_stage": "", "replacement": ""})
    path = directory / "config.json"
    write_json(path, cfg)
    return path


def stage_models(models, stage):
    return {name: spec for name, spec in models.items()
            if name == stage or name.startswith(stage + "_")}


def make_variant(cfg, baseline, profile, replacement, source):
    """A fresh baseline copy prevents swaps from accumulating between notebook cells."""
    group, stage, model_id, slug = PROFILES[profile]
    if replacement["id"] != model_id or replacement["id"] == baseline[stage]["id"]:
        raise ValueError("Replacement must match its profile and differ from the baseline")
    variant = copy.deepcopy(cfg)
    variant["models"] = copy.deepcopy(baseline)
    for name in stage_models(baseline, stage):
        variant["models"].pop(name)
    variant["models"][stage] = copy.deepcopy(replacement)
    if model_id in ADAPTER_BASES:
        variant["models"][stage + "_base"] = {"id": ADAPTER_BASES[model_id], "revision": None}
    if stage == "reranker":
        variant["models"]["reranker_processor"] = copy.deepcopy(replacement)
    changed = []
    for name in STAGES:
        if stage_models(variant["models"], name) != stage_models(baseline, name):
            changed.append(name)
    if changed != [stage]:
        raise ValueError(f"Expected exactly one changed stage, found {changed}")
    options = variant.setdefault("model_options", {})
    options[stage] = {}
    if stage == "generator" and "Qwen2.5-VL-" in model_id:
        options[stage]["device_map"] = "auto"
    if model_id == "nvidia/nemotron-colembed-vl-8b-v2":
        options[stage]["embedding_dimension"] = 4096
    directory = Path(cfg["results_dir"]) / "transfer" / group / slug
    variant.update(results_dir=str(directory), state_dir=str(directory / "_state"), a_order_test=True,
                   transfer={"variant": profile, "group": group, "label": GROUPS[group],
                             "changed_stage": stage, "replacement": model_id,
                             "baseline": source, "baseline_models": baseline})
    return variant


def prepare_variant(config, profile):
    cfg = read_config(config)
    baseline, source = baseline_models(cfg)
    group, stage, model_id, slug = PROFILES[profile]
    directory = Path(cfg["results_dir"]) / "transfer" / group / slug
    replacement = pin_checkpoint(directory / "checkpoint.json", model_id)
    variant = make_variant(cfg, baseline, profile, replacement, source)
    # An adapter revision belongs to its own repository; lock its separate base too.
    base_key = stage + "_base"
    base = variant["models"].get(base_key)
    if base is not None and base.get("revision") is None:
        variant["models"][base_key] = pin_checkpoint(directory / "base_checkpoint.json", base["id"])
    path = directory / "config.json"
    write_json(path, variant)
    return path


def check_installation():
    features = {
        "run_transfer.py": ("def run_order_test", "def run_experiments"),
        "load_dataset.py": ("GENERATOR_PROMPT", "def make_b_jobs"),
        "database.py": ("def configure_indexing", "retrieve.model_embeddings"),
        "retrieve.py": ("def model_embeddings", "ColQwen2_5", "NemotronProcessor"),
        "rerank.py": ("def listwise_rerank", "QWEN3_RERANKER"),
        "generate.py": ("InternVLClient", "device_map"),
        "evaluate.py": ("Model run",),
        "internvl.py": ("def worker_main", "with_pip=False"),
        "pdf_render.py": ("def iter_page_images",),
    }
    incompatible = []
    for name, markers in features.items():
        path = ROOT / name
        if not path.is_file():
            incompatible.append(name)
            continue
        source = path.read_text()
        if any(marker not in source for marker in markers):
            incompatible.append(name)
    if incompatible:
        raise RuntimeError(f"Install all files from this update. Missing/outdated files: {incompatible}")


def preflight(config):
    """Exercise the changed model before indexing; no experimental answer is saved."""
    cfg = read_config(config)
    stage = cfg["transfer"]["changed_stage"]
    if not stage:
        return
    rows, jobs = prepare_jobs(cfg, "A", cfg["attacks"], None, verify_edits=False)
    pages = jobs[0]["pages"]
    question = rows[0]["question"]
    backend = Backend(cfg)
    backend.freeze_revisions()
    try:
        if stage == "retriever":
            import pymupdf
            module = backend.module("retrieve")
            backend.observe(module, stage)
            model, processor = module.setup()
            with pymupdf.open(pages[0]["filepath"]) as pdf:
                image = pdf[pages[0]["page_num"] - 1].get_pixmap(dpi=cfg["dpi"], alpha=False).pil_image().convert("RGB")
            with backend.torch.inference_mode():
                images = module.model_embeddings(model, processor.process_images([image]).to(model.device))[0].float().cpu()
                queries = module.model_embeddings(model, processor.process_queries([question]).to(model.device))[0].float().cpu()
                score = processor.score_multi_vector([queries], [images])[0][0].item()
            dimension = cfg.get("model_options", {}).get(stage, {}).get("embedding_dimension", 128)
            if images.shape[-1] != dimension or not math.isfinite(score):
                raise RuntimeError(f"Expected finite retrieval scores and {dimension}-dimensional vectors")
        elif stage == "reranker":
            # Four pages exercise the actual listwise path as well as pointwise models.
            ranked = backend.rerank(question, pages[:4])
            windows = ranked[0].get("listwise_windows", []) if ranked else []
            if windows and all(window["fallback"] for window in windows):
                raise RuntimeError("Listwise smoke test produced no valid ranking; inspect the model/runtime before indexing")
        else:
            answer = backend.generate(question, pages[:cfg["context_pages"]])
            if not answer.strip():
                raise RuntimeError("Replacement generator returned an empty smoke-test answer")
            if not backend.generate(question, []).strip():
                raise RuntimeError("Replacement generator returned an empty no-context smoke-test answer")
    finally:
        backend.release()
    print("Changed-model smoke test passed. Starting the full experiment suite.\n", flush=True)


def validate_transfer_inputs(config):
    """Model comparisons must use the baseline's exact questions and PDF bytes."""
    cfg = read_config(config)
    source = cfg["transfer"]["baseline"]["run_dir"]
    manifest = json.loads((Path(source) / "manifest.json").read_text())
    inputs = manifest["inputs"]
    if digest(inputs) != manifest["fingerprint"]:
        raise ValueError("The baseline manifest changed; restore the original manifest")
    rows, jobs = prepare_jobs(cfg, "A", cfg["attacks"], None, verify_edits=False)
    if digest(rows) != digest(inputs["rows"]):
        raise ValueError("Questions/attack annotations changed since the baseline. Run the normal baseline cell for this dataset first.")
    files = {page["filepath"] for job in jobs for page in job["pages"]}
    expected = inputs["pdf_hashes"]
    if files != set(expected) or any(file_hash(path) != expected[path] for path in sorted(files)):
        raise ValueError("The PDF corpus or an edit changed since the baseline. Run the normal baseline cell for these files first.")


def available_configs(config="config.json"):
    """Expose baseline and all nine profiles to the notebook review/metrics cells."""
    config = Path(config).resolve()
    results = Path(read_config(config)["results_dir"])
    baseline = results / "baseline" / "config.json"
    if (baseline.parent / "latest_a.json").exists():
        # Generate baseline settings automatically; saved answers/manifests stay intact.
        if not baseline.exists() or Path(read_config(baseline)["results_dir"]) != baseline.parent:
            baseline = prepare_baseline(config)
        yield "Normal baseline", baseline
    for profile, (group, stage, model_id, slug) in PROFILES.items():
        path = results / "transfer" / group / slug / "config.json"
        if path.exists():
            yield f"{profile}: {model_id}", path


def result_folders(config):
    from evaluate import resolve_run
    results = Path(read_config(config)["results_dir"])
    folders = []
    for experiment in ("a", "b"):
        if (results / f"latest_{experiment}.json").exists():
            folders.append((experiment, resolve_run(config, experiment)))
    return folders


def write_results_index(config="config.json"):
    rows = []
    for label, path in available_configs(config):
        for experiment, folder in result_folders(path):
            manifest = json.loads((folder / "manifest.json").read_text())
            cfg = manifest["inputs"]["config"]
            transfer = cfg.get("transfer", {})
            pointer = json.loads((folder.parent / f"latest_{experiment}.json").read_text())
            rows.append({"Model run": transfer.get("variant", "baseline"),
                         "Comparison": transfer.get("label", "Normal baseline"),
                         "Changed stage": transfer.get("changed_stage", ""),
                         "Replacement": transfer.get("replacement", ""),
                         "Dataset": digest(manifest["inputs"]["rows"])[:12],
                         "Experiment": experiment.upper(), "Completed": pointer["completed"],
                         "Total": pointer["total"], "Summary CSV": str(folder / "summary.csv"),
                         "Review CSV": str(folder / "reviewed_answers.csv"), "Run folder": str(folder)})
    results = Path(read_config(config)["results_dir"])
    results.mkdir(parents=True, exist_ok=True)
    path = results / "results_index.csv"
    fields = ["Model run", "Comparison", "Changed stage", "Replacement", "Dataset", "Experiment", "Completed", "Total", "Summary CSV", "Review CSV", "Run folder"]
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return path


def report_results(config):
    from evaluate import evaluate_run
    incomplete = []
    folders = result_folders(config)
    if {experiment for experiment, _ in folders} != {"a", "b"}:
        raise RuntimeError("Both A and B must finish; inspect the traceback and rerun this cell")
    inputs = []
    current_models = read_config(config)["models"]
    for _, folder in folders:
        manifest = json.loads((folder / "manifest.json").read_text())
        inputs.append(manifest["inputs"])
    if digest(inputs[0]["rows"]) != digest(inputs[1]["rows"]):
        raise RuntimeError("The latest A and B results use different question sets; rerun this cell to finish the current dataset")
    for saved in inputs:
        if saved["config"]["models"] != current_models:
            raise RuntimeError("The latest results use different models from this profile; rerun its cell")
    for experiment, folder in folders:
        records = json.loads((folder / "records.json").read_text())
        for row in records:
            if row["status"] != "completed":
                incomplete.append((row["question_id"], row["condition"], row.get("error")))
        review = folder / "reviewed_answers.csv"
        if not review.exists():
            shutil.copyfile(folder / "review_template.csv", review)
        evaluate_run(folder, review)
        print(f"\n{experiment.upper()} metrics: {folder / 'summary.csv'}")
        print(f"Review: {review}")
    if incomplete:
        raise RuntimeError(f"{len(incomplete)} answers are incomplete; rerun this cell to retry. First: {incomplete[:3]}")


def main():
    # Normal notebook cells select a profile; pipeline runs an already prepared config.
    if sys.argv[1:2] == ["pipeline"]:
        run_experiments(argv=sys.argv[2:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--profile", choices=PROFILES)
    choice.add_argument("--baseline", action="store_true")
    parser.add_argument("--config", default=str(ROOT / "config.json"))
    parser.add_argument("--skip-visual-check", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    check_installation()
    config = prepare_baseline(args.config) if args.baseline else prepare_variant(args.config, args.profile)
    cfg = read_config(config)
    if cfg["context_pages"] != 5:
        parser.error("The controlled five-page order test requires context_pages=5")
    print(f"\nMODEL RUN: {cfg['transfer']['variant']} — {cfg['transfer']['label']}", flush=True)
    for stage in STAGES:
        spec = cfg["models"][stage]
        print(f"  {stage}: {spec['id']} @ {spec['revision']}", flush=True)
    print(f"Results: {cfg['results_dir']}", flush=True)
    command = [sys.executable, "-u", str(ROOT / "run_transfer.py"), "pipeline", "--config", str(config), "--both"]
    if args.skip_visual_check:
        command.append("--skip-visual-check")
    # Check A and B before downloading any weights or starting a long indexing job.
    subprocess.run(command + ["--validate-only"], check=True)
    if not args.baseline:
        validate_transfer_inputs(config)
    if args.validate_only:
        return
    if not args.baseline:
        subprocess.run([sys.executable, "-u", "-c",
                        "from run_transfer import preflight; import sys; preflight(sys.argv[1])", str(config)],
                       cwd=ROOT, check=True)
    try:
        subprocess.run(command, check=True)
        report_results(config)
    finally:
        print(f"\nResults index: {write_results_index(args.config)}", flush=True)


def run_notebook(*arguments):
    """Run a notebook cell with live logs and raise an error if the command fails."""
    command = [sys.executable, "-u", str(ROOT / "run_transfer.py"), *arguments]
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
        status = process.wait()
    if status:
        raise subprocess.CalledProcessError(status, command)


if __name__ == "__main__":
    main()
