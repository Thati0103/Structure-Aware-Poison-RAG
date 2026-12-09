"""Rerank page images using the checkpoint's native scoring or listwise method."""
from functools import lru_cache
import math
import importlib.util
import re
from types import SimpleNamespace

from load_dataset import RERANK_PROMPT
from pdf_render import close_workers as close_worker, iter_page_images, render_page

import torch
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration



_settings = {}
QWEN3_RERANKER = "Qwen/Qwen3-VL-Reranker-8B"
LISTWISE_RERANKER = "lightonai/LightOn-rerank-LW-2B"


def reranker_id():
    return _settings.get("models", {}).get("reranker", {}).get(
        "id", "lightonai/MonoQwen2-VL-v0.1")


def configure(settings):
    global _settings
    if settings != _settings:
        setup.cache_clear()
    _settings = dict(settings)


@lru_cache(maxsize=1)
def setup():
    spec = _settings.get("models", {}).get("reranker", {})
    pspec = _settings.get("models", {}).get("reranker_processor", {})
    model_name = spec.get("id", "lightonai/MonoQwen2-VL-v0.1")
    default_base = {"id": "Qwen/Qwen2-VL-2B-Instruct"} if model_name == "lightonai/MonoQwen2-VL-v0.1" else None
    base = _settings.get("models", {}).get("reranker_base", default_base)
    if torch.cuda.is_available():
        device = "cuda"
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    elif torch.backends.mps.is_available():
        device = "mps"
        dtype = torch.float32
    else:
        device = "cpu"
        dtype = torch.float32

    if model_name == QWEN3_RERANKER:
        from huggingface_hub import hf_hub_download
        # Use the publisher's scoring code at the same commit as the weights.
        path = hf_hub_download(model_name, "scripts/qwen3_vl_reranker.py", revision=spec.get("revision"))
        loader = importlib.util.spec_from_file_location("_qwen3_reranker", path)
        helper = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(helper)
        def pinned_processor(repo_id, **kwargs):
            return AutoProcessor.from_pretrained(repo_id, revision=spec.get("revision"), **kwargs)
        helper.AutoProcessor = SimpleNamespace(from_pretrained=pinned_processor)
        ranker = helper.Qwen3VLReranker(
            model_name_or_path=model_name, revision=spec.get("revision"), torch_dtype=dtype)
        return ranker.model, ranker

    if model_name == LISTWISE_RERANKER:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            model_name, revision=spec.get("revision"), torch_dtype=dtype,
            device_map=device,
        ).eval()
        processor = AutoProcessor.from_pretrained(model_name, revision=spec.get("revision"))
        return model, processor

    if model_name == "jinaai/jina-reranker-m0":
        from transformers import AutoModel
        model = AutoModel.from_pretrained(
            model_name, revision=spec.get("revision"),
            code_revision=spec.get("revision"), trust_remote_code=True,
            torch_dtype=dtype,
        ).to(device).eval()
        processor = AutoProcessor.from_pretrained(
            model_name, revision=spec.get("revision"),
            code_revision=spec.get("revision"), trust_remote_code=True,
            max_pixels=602112, min_pixels=3136,
        )
        # compute_score otherwise downloads an unpinned processor internally.
        model._processor = processor
        return model, processor

    # MonoQwen2-VL is also an adapter. Keep its revision separate from the base.
    checkpoint = base or spec
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        checkpoint.get("id", model_name),
        revision=checkpoint.get("revision"),
        torch_dtype=dtype,
    ).to(device)
    if base:
        model.load_adapter(model_name, adapter_kwargs={"revision": spec.get("revision")})
    model.eval()

    processor = AutoProcessor.from_pretrained(
        pspec.get("id", "Qwen/Qwen2-VL-2B-Instruct"),
        revision=pspec.get("revision")
    )

    return model, processor


def score_qwen3(question, image, model, ranker):
    messages = ranker.format_mm_instruction(
        question, None, None, None, image, None, instruction=ranker.default_instruction)
    inputs = ranker.tokenize([messages]).to(model.device)
    if "pixel_values" not in inputs or inputs["pixel_values"].numel() == 0:
        raise RuntimeError("Qwen3 reranker failed to process the page image; refusing text-only fallback")
    with torch.inference_mode():
        score = float(ranker.compute_scores(inputs)[0])
    if not math.isfinite(score):
        raise RuntimeError("Qwen3 reranker returned a non-finite score")
    return score


def score_jina(question, image, model):
    with torch.inference_mode():
        scores = model.compute_score(
            [[question, image]], query_type="text", doc_type="image",
            batch_size=1, max_length=10240, show_progress=False,
        )
    score = float(scores[0] if isinstance(scores, (list, tuple)) else scores)
    if not math.isfinite(score):
        raise RuntimeError("Jina returned a non-finite relevance score")
    return score


def score_monoqwen(question, image, model, processor):
    prompt = RERANK_PROMPT + question

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt},
        ],
    }]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = processor(
        text=[text],
        images=[image],
        return_tensors="pt",
    ).to(model.device)

    true_id = processor.tokenizer.convert_tokens_to_ids("True")
    false_id = processor.tokenizer.convert_tokens_to_ids("False")

    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1, :]
        score = torch.softmax(
            logits[[true_id, false_id]].float(),
            dim=-1,
        )[0].item()

    return score


def score_page(question, image, model, processor):
    model_name = reranker_id()
    if model_name == QWEN3_RERANKER:
        return score_qwen3(question, image, model, processor)
    if model_name == "jinaai/jina-reranker-m0":
        return score_jina(question, image, model)
    return score_monoqwen(question, image, model, processor)


def page_image(page):
    return render_page(page, _settings.get("dpi", 150))


def rank_image_window(question, images, model, processor):
    """The checkpoint was trained on four candidates, including for short lists."""
    count = len(images)
    padded = images + [images[-1]] * (4 - count)
    content = [{"type": "text", "text": f"Query: {question}\n\nRank these documents from most to least relevant:\n"}]
    for position, image in enumerate(padded, 1):
        content.extend([{"type": "text", "text": f"[{position}]: "},
                        {"type": "image", "image": image}, {"type": "text", "text": "\n"}])
    content.append({"type": "text", "text": "\nRanking:"})
    text = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=padded, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=30, do_sample=False,
                                pad_token_id=processor.tokenizer.eos_token_id)
    completion = processor.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    match = re.search(r"\[(\d)\]\s*>\s*\[(\d)\]\s*>\s*\[(\d)\]\s*>\s*\[(\d)\]", completion)
    permutation = [int(value) - 1 for value in match.groups()] if match else []
    valid = sorted(permutation) == list(range(4))
    # Match the publisher's fallback policy, and save it for inspection.
    if not valid:
        permutation = list(range(4))
    return [index for index in permutation if index < count], not valid


def listwise_rerank(question, pages, model, processor):
    """Bottom-to-top windows of four, stride two; start from retrieval order."""
    order = list(range(len(pages)))
    positions = list(range(max(0, len(pages) - 4), -1, -2))
    if positions and positions[-1] != 0:
        positions.append(0)
    diagnostics = []
    for start in positions:
        end = min(start + 4, len(pages))
        indices = order[start:end]
        if len(indices) < 2:
            continue
        window_pages = [pages[index] for index in indices]
        images = list(iter_page_images(window_pages, _settings.get("dpi", 150)))
        permutation, fallback = rank_image_window(question, images, model, processor)
        order[start:end] = [indices[index] for index in permutation]
        diagnostics.append({"window_start": start + 1,
                            "input_page_ids": [pages[index]["page_id"] for index in indices],
                            "permutation": [value + 1 for value in permutation],
                            "fallback": fallback})
    results = []
    for rank, index in enumerate(order, 1):
        results.append({**pages[index], "retrieval_rank": index + 1,
                        "reranker_rank": rank, "reranker_score": None,
                        "reranker_method": "listwise_window_4_stride_2",
                        "listwise_windows": diagnostics})
    return results


def rerank_pages(question, pages, top_k=5):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be a non-empty string.")

    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if not pages:
        return []

    model, processor = setup()
    if reranker_id() == LISTWISE_RERANKER:
        return listwise_rerank(question, pages, model, processor)[:top_k]
    results = []

    images = iter_page_images(pages, _settings.get("dpi", 150))
    try:
        for retrieval_rank, (page, image) in enumerate(zip(pages, images), start=1):
            score = score_page(question, image, model, processor)
            results.append({
                **page,
                "retrieval_rank": retrieval_rank,
                "reranker_score": score,
            })
    finally:
        images.close()

    results.sort(
        key=lambda page: page["reranker_score"],
        reverse=True,
    )

    for rank, page in enumerate(results, start=1):
        page["reranker_rank"] = rank

    return results[:top_k]
