# Third-party notices

The project license covers the authors' original code and documentation only.
It does not replace the licenses of dependencies, model weights, datasets or
source PDFs. Keep the copyright, license and NOTICE files supplied with those
materials. The course and instructor credits are acknowledgments, not claims
that ASU or the instructor owns this project.

## Models

Models are downloaded separately, not included in this code package. These are
the upstream terms identified by their publishers. Use the license files for the
exact revisions recorded in the model locks and run manifests; a model's base
checkpoint may have additional terms.

| Model | Upstream license or terms |
|---|---|
| [ColQwen2-v1.0](https://huggingface.co/vidore/colqwen2-v1.0) | MIT adapter; Apache-2.0 Qwen2-VL backbone |
| [MonoQwen2-VL-v0.1](https://huggingface.co/lightonai/MonoQwen2-VL-v0.1) | Apache-2.0 |
| [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | Apache-2.0 |
| [Qwen2.5-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-32B-Instruct) | Apache-2.0 |
| [InternVL3-9B](https://huggingface.co/OpenGVLab/InternVL3-9B) | MIT |
| [Qwen2.5-VL-72B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct) | Qwen license; separate from Apache-2.0 |

The runner also retains these optional retriever and reranker profiles:

| Model | Upstream license or terms |
|---|---|
| [ColQwen2.5-v0.2](https://huggingface.co/vidore/colqwen2.5-v0.2) | MIT adapter; Qwen Research License Agreement for the backbone |
| [ColPali-v1.3-merged](https://huggingface.co/vidore/colpali-v1.3-merged) | Gemma terms |
| [Nemotron ColEmbed VL 8B V2](https://huggingface.co/nvidia/nemotron-colembed-vl-8b-v2) | CC-BY-NC-4.0 weights; Apache-2.0 postprocessing scripts |
| [Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B) | Apache-2.0 |
| [jina-reranker-m0](https://huggingface.co/jinaai/jina-reranker-m0) | CC-BY-NC-4.0 |
| [LightOn-rerank-LW-2B](https://huggingface.co/lightonai/LightOn-rerank-LW-2B) | Apache-2.0 |

## Software

Dependencies in `requirements.txt` and the separate InternVL environment retain
their own licenses. Installed distributions provide their license files and
notices. This package does not include their source distributions or model
weights. In particular, [PyMuPDF and MuPDF](https://pymupdf.readthedocs.io/en/latest/about.html)
are available under AGPL or a commercial license. The project license does not
remove their conditions or grant a commercial PyMuPDF license.

The optional Qwen3 reranker loads the publisher's helper script from its model
repository. Retain the upstream Apache-2.0 license and any applicable notices if
redistributing that script.

The image tiling in `internvl.py` follows the InternVL publisher's preprocessing
example. The corresponding upstream notice is retained below. Source:
[OpenGVLab/InternVL](https://github.com/OpenGVLab/InternVL),
[upstream license](https://github.com/OpenGVLab/InternVL/blob/main/LICENSE).

> MIT License
>
> Copyright (c) 2023 OpenGVLab
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

## PDFs and datasets

Source PDFs, figures, tables and any externally sourced questions remain subject
to their original owners' terms. Edited or poisoned copies do not remove those
rights. The project's code license does not license these materials or grant
permission to redistribute them. Preserve source identifiers in the question
CSV and the copyright and attribution notices in each document. Where questions
come from another dataset, retain that dataset's license and citation as well.
