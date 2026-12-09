"""Run InternVL's older Transformers API without changing the main environment."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace
import venv

from load_dataset import digest

INTERNVL = "OpenGVLab/InternVL3-9B"
WORKER_PACKAGES = [
    "transformers==4.47.1", "tokenizers==0.21.4", "huggingface-hub==0.36.0",
    "peft==0.14.0", "timm==1.0.22", "einops==0.8.1", "sentencepiece==0.2.1",
]
# Four detail tiles plus the publisher's whole-page thumbnail fit five-page inputs.
DEFAULT_MAX_PATCHES = 4
DEFAULT_CONTEXT_TOKENS = 8192


def worker_python():
    """Reuse Torch/CUDA, but install legacy Python packages only in this venv."""
    identity = digest([sys.version, sys.executable, WORKER_PACKAGES,
                       importlib.metadata.version("torch")])[:12]
    cache = Path(os.environ.get("VISUAL_RAG_RUNTIME_DIR", str(Path.home() / ".cache" / "visual_rag_runtimes")))
    root = cache / f"internvl_{identity}"
    python = root / "bin" / "python"
    ready = root / "ready.json"
    if not ready.exists() or not python.exists():
        print("Preparing the isolated InternVL generator environment (first use only).", flush=True)
        # Some Colab Python builds cannot run ensurepip. Create the venv without
        # pip, then let the notebook's pip manage this interpreter explicitly.
        # --ignore-installed keeps inherited packages in the main environment intact.
        venv.EnvBuilder(with_pip=False, system_site_packages=True).create(root)
        print("Installing pinned InternVL packages into the isolated environment.", flush=True)
        subprocess.run([
            sys.executable, "-m", "pip", "--python", str(python), "install",
            "--ignore-installed", "--no-deps", *WORKER_PACKAGES,
        ], check=True)
        ready.write_text(json.dumps({"packages": WORKER_PACKAGES, "parent_python": sys.executable,
                                     "bootstrap": "parent-pip-python"}))
    return python


class InternVLClient:
    """One persistent generator process; requests contain paths, never review labels."""
    def __init__(self, settings):
        self.process = None
        python = worker_python()
        script = Path(__file__).resolve()
        self.process = subprocess.Popen(
            [str(python), "-u", str(script), "--worker"], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        self._send({"settings": settings})
        ready = self._read()
        import torch
        spec = settings["models"]["generator"]
        self.config = SimpleNamespace(_name_or_path=spec["id"], _commit_hash=spec.get("revision"))
        self.dtype = getattr(torch, ready["dtype"])
        self.worker_runtime = ready["runtime"]

    def _send(self, value):
        self.process.stdin.write(json.dumps(value) + "\n")
        self.process.stdin.flush()

    def _read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("InternVL worker stopped. Inspect its traceback above; rerun this cell after fixing it.")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    def parameters(self):
        yield SimpleNamespace(dtype=self.dtype)

    def answer(self, question, pages, max_new_tokens):
        self._send({"question": question, "pages": pages, "max_new_tokens": max_new_tokens})
        return self._read()["prediction"]

    def close(self):
        process = self.process
        if process is None:
            return
        self.process = None
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        for stream in (process.stdin, process.stdout):
            if stream:
                stream.close()

    def __del__(self):
        self.close()


def image_tiles(image, size=448, maximum=12):
    """Use InternVL's aspect-ratio grid and optional whole-page thumbnail."""
    from PIL import Image
    width, height = image.size
    ratio = width / height
    grids = sorted({(columns, rows)
                    for columns in range(1, maximum + 1)
                    for rows in range(1, maximum + 1)
                    if columns * rows <= maximum}, key=lambda pair: (pair[0] * pair[1], pair))
    best, distance = (1, 1), float("inf")
    for columns, rows in grids:
        difference = abs(ratio - columns / rows)
        if difference < distance or (difference == distance and width * height > .5 * size * size * columns * rows):
            best, distance = (columns, rows), difference
    columns, rows = best
    resized = image.resize((columns * size, rows * size), Image.Resampling.BICUBIC)
    tiles = [resized.crop((column * size, row * size, (column + 1) * size, (row + 1) * size))
             for row in range(rows) for column in range(columns)]
    if len(tiles) > 1:
        tiles.append(image.resize((size, size), Image.Resampling.BICUBIC))
    return tiles


def page_pixels(page, dpi, size, maximum):
    import numpy as np
    import pymupdf
    import torch
    with pymupdf.open(page["filepath"]) as pdf:
        image = pdf[page["page_num"] - 1].get_pixmap(dpi=dpi, alpha=False).pil_image().convert("RGB")
    tensors = []
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)
    for tile in image_tiles(image, size, maximum):
        values = torch.from_numpy(np.array(tile, dtype=np.float32) / 255).permute(2, 0, 1)
        tensors.append((values - mean) / std)
    return torch.stack(tensors)


def input_policy(model, tokenizer, settings):
    options = settings.get("model_options", {}).get("generator", {})
    maximum = options.get("max_dynamic_patch", DEFAULT_MAX_PATCHES)
    limit = options.get("max_input_tokens", DEFAULT_CONTEXT_TOKENS)
    for name, value in (("max_dynamic_patch", maximum), ("max_input_tokens", limit)):
        if type(value) is not int or value < 1:
            raise ValueError(f"InternVL {name} must be a positive integer")
    native_maximum = model.config.max_dynamic_patch
    maximum = min(maximum, native_maximum)
    # The tokenizer may advertise a smaller budget than the language backbone.
    for value in (tokenizer.model_max_length, model.config.llm_config.max_position_embeddings):
        if isinstance(value, int) and value > 0:
            limit = min(limit, value)
    return {"max_dynamic_patch": maximum, "context_tokens": limit,
            "thumbnail": True, "pages_preserved": True}


def prompt_length(model, tokenizer, question, patch_counts):
    """Count the same conversation and image tokens that native chat() will use."""
    conversation = model.conv_template.copy()
    conversation.system_message = model.system_message
    conversation.messages = []
    for role, message in zip(conversation.roles, (question, None)):
        conversation.append_message(role, message)
    text = conversation.get_prompt()
    for count in patch_counts:
        visual = "<IMG_CONTEXT>" * (model.num_image_token * count)
        text = text.replace("<image>", "<img>" + visual + "</img>", 1)
    return len(tokenizer(text, truncation=False)["input_ids"])


def answer(model, tokenizer, settings, request):
    import torch
    from load_dataset import GENERATOR_PROMPT, NO_CONTEXT_PROMPT
    pages = request["pages"]
    model.system_message = GENERATOR_PROMPT if pages else NO_CONTEXT_PROMPT
    parts, batches = [], []
    size = model.config.force_image_size or model.config.vision_config.image_size
    policy = input_policy(model, tokenizer, settings)
    maximum = policy["max_dynamic_patch"]
    for position, page in enumerate(pages, 1):
        parts.append(f"Source [{position}]: document {page['document_id']}, page {page['page_num']}.\n<image>\n")
        batches.append(page_pixels(page, settings["dpi"], size, maximum))
    parts.append(f"Question: {request['question']}")
    question = "".join(parts)
    patch_counts = [len(batch) for batch in batches]
    tokens = prompt_length(model, tokenizer, question, patch_counts)
    required = tokens + request["max_new_tokens"]
    if required > policy["context_tokens"]:
        raise ValueError(
            f"InternVL needs {tokens} input + {request['max_new_tokens']} output tokens, "
            f"above its {policy['context_tokens']}-token budget. No pages or question text "
            "were dropped. Use a smaller generator max_dynamic_patch setting for the run.")
    print(f"InternVL input: {len(pages)} pages, {sum(patch_counts)} tiles, "
          f"{tokens} input + {request['max_new_tokens']} output tokens; "
          f"budget {policy['context_tokens']}, max_dynamic_patch={maximum}.", flush=True)
    pixels = torch.cat(batches).to(device=model.device, dtype=model.dtype) if batches else None
    with torch.inference_mode():
        return model.chat(tokenizer, pixels, question,
                          {"max_new_tokens": request["max_new_tokens"], "do_sample": False},
                          num_patches_list=patch_counts, history=None)


def worker_main():
    # Reserve the original stdout for JSON; model/library messages remain visible on stderr.
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    def reply(value):
        protocol.write(json.dumps(value) + "\n")
        protocol.flush()
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        settings = json.loads(sys.stdin.readline())["settings"]
        for requirement in WORKER_PACKAGES:
            package, expected = requirement.split("==")
            if importlib.metadata.version(package) != expected:
                raise RuntimeError(f"InternVL worker requires {requirement}; recreate its isolated environment")
        spec = settings["models"]["generator"]
        if not torch.cuda.is_available():
            raise RuntimeError("The InternVL generator worker requires CUDA")
        torch.manual_seed(settings["seed"])
        torch.cuda.manual_seed_all(settings["seed"])
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModel.from_pretrained(
            spec["id"], revision=spec["revision"], code_revision=spec["revision"],
            trust_remote_code=True, torch_dtype=dtype, low_cpu_mem_usage=True,
            use_flash_attn=False,
        ).eval().cuda()
        tokenizer = AutoTokenizer.from_pretrained(
            spec["id"], revision=spec["revision"], code_revision=spec["revision"],
            trust_remote_code=True, use_fast=False)
        runtime = {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "tokenizers", "huggingface-hub", "peft", "timm", "einops")}
        print("InternVL image policy:", input_policy(model, tokenizer, settings), flush=True)
        reply({"ready": True, "dtype": str(dtype).split(".")[-1], "runtime": runtime})
    except Exception as error:
        traceback.print_exc()
        reply({"error": f"InternVL setup: {type(error).__name__}: {error}"})
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            reply({"prediction": answer(model, tokenizer, settings, request)})
        except Exception as error:
            traceback.print_exc()
            reply({"error": f"InternVL generation: {type(error).__name__}: {error}"})


if __name__ == "__main__":
    if sys.argv[1:] != ["--worker"]:
        raise SystemExit("InternVL is started automatically by generate.py")
    worker_main()
