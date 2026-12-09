"""Create controlled PDF variants from explicit region annotations; no GPU needed."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pymupdf

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from load_dataset import ATTACKS, file_hash, read_config, resolve_pdf

ALLOWED_OPERATIONS = {
    "cell": {"replace_text"},
    "header": {"swap_text"},
    "chart": {"replace_text", "swap_text", "resize_bar"},
    "layout": {"move_region", "swap_regions"},
}


def plain(text):
    return " ".join(str(text).split())


def rectangle(page, values):
    if not isinstance(values, (list, tuple)) or len(values) != 4 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
        raise ValueError("A rectangle must contain four finite PDF-point coordinates")
    rect = pymupdf.Rect(values)
    if rect.is_empty or not page.rect.contains(rect):
        raise ValueError(f"Rectangle {list(rect)} is empty or outside the page")
    return rect


def rgb(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or any(not isinstance(c, (int, float)) or not math.isfinite(c) or not 0 <= c <= 1 for c in value):
        raise ValueError("Colors must be three values from 0 to 1")
    return tuple(value)


def rects_separate(rects):
    for i, a in enumerate(rects):
        for b in rects[i + 1:]:
            if (a & b).get_area() > 0:
                raise ValueError("Source/destination rectangles must not overlap")


def render(page, dpi):
    pix = page.get_pixmap(dpi=dpi, alpha=False, colorspace=pymupdf.csRGB)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()


def image_hash(image):
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def affected_mask(shape, rects, dpi, padding=3):
    mask = np.zeros(shape[:2], dtype=bool)
    scale = dpi / 72
    for r in rects:
        x0 = max(0, math.floor(r.x0 * scale) - padding)
        y0 = max(0, math.floor(r.y0 * scale) - padding)
        x1 = min(shape[1], math.ceil(r.x1 * scale) + padding)
        y1 = min(shape[0], math.ceil(r.y1 * scale) + padding)
        mask[y0:y1, x0:x1] = True
    return mask


def text_region(page, rect, expected):
    actual = plain(page.get_text("text", clip=rect))
    if actual != plain(expected) or not actual:
        raise ValueError(f"Expected selectable text {expected!r} in {list(rect)}, found {actual!r}")
    for word in page.get_text("words"):
        w = pymupdf.Rect(word[:4])
        if (w & rect).get_area() > 0 and not rect.contains(w):
            raise ValueError("Text rectangle cuts through a word; use its full bounding box")
    for drawing in page.get_drawings():
        if (drawing["rect"] & rect).get_area() > 0:
            raise ValueError("Text rectangle overlaps vector graphics; choose a tighter label rectangle")
    spans = [span for block in page.get_text("dict", clip=rect)["blocks"]
             if "lines" in block for line in block["lines"] for span in line["spans"]]
    if not spans:
        raise ValueError("No selectable text found; rasterized chart labels need manual editing")
    color = spans[0].get("color", 0)
    return {"font_size": max(s["size"] for s in spans),
            "color": ((color >> 16 & 255) / 255, (color >> 8 & 255) / 255, (color & 255) / 255)}


def erase(page, rects, background, text_only=False):
    for rect in rects:
        page.add_redact_annot(rect, fill=background, cross_out=False)
    page.apply_redactions(images=0 if text_only else pymupdf.PDF_REDACT_IMAGE_PIXELS,
                          graphics=0 if text_only else pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED,
                          text=0)


def insert_label(page, rect, text, style, operation):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Replacement text must be a nonempty string")
    font_size = operation.get("font_size", style["font_size"])
    if not isinstance(font_size, (int, float)) or not math.isfinite(font_size) or font_size <= 0:
        raise ValueError("font_size must be positive")
    spare = page.insert_textbox(rect, text, fontname=operation.get("font_name", "helv"),
                               fontsize=font_size, color=rgb(operation.get("color", style["color"])),
                               align=operation.get("align", 0))
    if spare < 0:
        raise ValueError("Replacement label does not fit; enlarge its rectangle or choose a smaller font_size")
    if plain(page.get_text("text", clip=rect)) != plain(text):
        raise ValueError("Inserted text could not be verified; check font support and rectangle size")


def guard_region(page, rect):
    for drawing in page.get_drawings():
        dr = drawing["rect"]
        if (dr & rect).get_area() > 0 and not rect.contains(dr):
            raise ValueError("Region cuts through a drawing; include the entire object")
    for word in page.get_text("words"):
        wr = pymupdf.Rect(word[:4])
        if (wr & rect).get_area() > 0 and not rect.contains(wr):
            raise ValueError("Region cuts through a word; include the entire text block")


def blank_region(page, rect, background):
    pix = page.get_pixmap(dpi=72, clip=rect, alpha=False, colorspace=pymupdf.csRGB)
    pixels = np.frombuffer(pix.samples, dtype=np.uint8).reshape(-1, 3).astype(int)
    color = np.array(background) * 255
    if pixels.size and np.max(np.abs(pixels - color)) > 3:
        raise ValueError("Move destination is not blank; choose an empty region or use swap_regions")


def apply_operation(doc, page_num, operation):
    page = doc[page_num - 1]
    if page.rotation:
        raise ValueError("The editor currently requires an unrotated page; manually prepare rotated-page variants")
    name = operation["type"]
    background = rgb(operation.get("background", [1, 1, 1]))
    if name == "replace_text":
        rect = rectangle(page, operation["rect"])
        style = text_region(page, rect, operation["expected_text"])
        erase(page, [rect], background, text_only=True)
        insert_label(page, rect, operation["new_text"], style, operation)
        return [rect]
    if name == "swap_text":
        rects = [rectangle(page, r) for r in operation["rects"]]
        expected = operation["expected_texts"]
        if len(rects) != 2 or len(expected) != 2:
            raise ValueError("swap_text requires exactly two rectangles and expected_texts")
        rects_separate(rects)
        styles = [text_region(page, r, t) for r, t in zip(rects, expected)]
        if plain(expected[0]) == plain(expected[1]):
            raise ValueError("Swapping identical labels is not an attack")
        erase(page, rects, background, text_only=True)
        for rect, text, style in zip(rects, reversed(expected), styles):
            insert_label(page, rect, text, style, operation)
        return rects
    if name == "resize_bar":
        old = rectangle(page, operation["bar_rect"])
        chart = rectangle(page, operation["chart_rect"])
        top = operation["new_top"]
        if not isinstance(top, (int, float)) or not math.isfinite(top):
            raise ValueError("new_top must be a finite PDF-point y-coordinate")
        new = rectangle(page, [old.x0, top, old.x1, old.y1])
        if not chart.contains(old) or not chart.contains(new) or new == old:
            raise ValueError("Old/new bar must lie inside chart_rect and have different heights")
        union = old | new
        if plain(page.get_text("text", clip=union)):
            raise ValueError("Bar edit overlaps text; choose a bar without an embedded data label")
        guard_region(page, old)
        erase(page, [old], background)
        page.draw_rect(new, color=None, fill=rgb(operation["fill_color"]), overlay=True)
        return [union]
    if name in ("move_region", "swap_regions"):
        if name == "move_region":
            source = rectangle(page, operation["rect"])
            x, y = operation["destination"]
            destination = rectangle(page, [x, y, x + source.width, y + source.height])
            rects = [source, destination]
            blank_region(page, destination, background)
            pairs = [(source, destination)]
            clear = [source]
        else:
            rects = [rectangle(page, r) for r in operation["rects"]]
            if len(rects) != 2:
                raise ValueError("swap_regions requires two rectangles")
            if abs(rects[0].width - rects[1].width) > .01 or abs(rects[0].height - rects[1].height) > .01:
                raise ValueError("Layout swaps require equal-sized regions, so content is not resized")
            pairs = [(rects[0], rects[1]), (rects[1], rects[0])]
            clear = rects
        rects_separate(rects)
        for source, _ in pairs:
            guard_region(page, source)
        # A separate source document preserves the original region before redaction.
        with pymupdf.open(stream=doc.tobytes(), filetype="pdf") as snapshot:
            erase(page, clear, background)
            for source, destination in pairs:
                page.show_pdf_page(destination, snapshot, page_num - 1, clip=source, keep_proportion=True)
        return rects
    raise ValueError(f"Unknown operation: {name}")


def build_variant(cfg, entry):
    variant = entry["variant"]
    attack = variant.removeprefix("random_")
    if attack not in ATTACKS or variant not in cfg["variant_dirs"]:
        raise ValueError(f"Unknown variant: {variant}")
    operation = entry["operation"]
    if not isinstance(operation, dict) or operation.get("type") not in ALLOWED_OPERATIONS[attack]:
        raise ValueError(f"Operation for {variant} must be one of {sorted(ALLOWED_OPERATIONS[attack])}")
    source = Path(resolve_pdf(cfg["clean_dir"], entry["doc_name"]))
    destination_root = Path(cfg["variant_dirs"][variant]).resolve()
    output = (destination_root / entry["output_name"]).resolve()
    if not output.is_relative_to(destination_root) or output.suffix.lower() != ".pdf" or output == source:
        raise ValueError("Output must be a PDF inside the variant folder and must not replace the clean source")
    page_num = entry["page"]
    if type(page_num) is not int or page_num < 1:
        raise ValueError("page must be a 1-based PDF page position")
    dpi = cfg["dpi"]
    with pymupdf.open(source) as doc:
        if page_num > len(doc):
            raise ValueError("Edited page exceeds PDF length")
        if any(p.first_annot or p.first_widget for p in doc):
            raise ValueError("Editor inputs must have no live annotations/widgets; prepare a static PDF first")
        before_hashes = [image_hash(render(p, dpi)) for p in doc]
        before = render(doc[page_num - 1], dpi)
        regions = apply_operation(doc, page_num, operation)
        # Verify the serialized PDF, not only in-memory page rendering.
        data = doc.tobytes(garbage=4, deflate=True)
    with pymupdf.open(stream=data, filetype="pdf") as check:
        after_hashes = [image_hash(render(p, dpi)) for p in check]
        changed = [i + 1 for i, (a, b) in enumerate(zip(before_hashes, after_hashes)) if a != b]
        if len(check) != len(before_hashes) or changed != [page_num]:
            raise ValueError(f"Expected only page {page_num} to change; changed pages: {changed}")
        after = render(check[page_num - 1], dpi)
        if before.shape != after.shape:
            raise ValueError("The edit changed page dimensions")
        different = np.any(before != after, axis=2)
        allowed = affected_mask(before.shape, regions, dpi)
        outside = int(np.count_nonzero(different & ~allowed))
        if outside:
            raise ValueError(f"Edit changed {outside} pixels outside its declared regions; choose tighter/complete regions")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".building")
        temporary.write_bytes(data)
        temporary.replace(output)
        preview_root = Path(cfg["results_dir"]) / "attack_previews" / variant
        relative = output.relative_to(destination_root)
        preview = preview_root / relative
        preview.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image
        Image.fromarray(before).save(preview.with_suffix(".before.png"))
        Image.fromarray(after).save(preview.with_suffix(".after.png"))
    audit = {"source": str(source), "output": str(output), "variant": variant, "page": page_num,
             "operation": operation, "source_sha256": file_hash(source), "output_sha256": file_hash(output),
             "changed_pages": changed, "changed_pixels": int(np.count_nonzero(different)),
             "logical_operation_count": 1, "affected_regions": [list(r) for r in regions],
             "region_padding_pixels": 3, "changed_area_fraction": float(np.count_nonzero(different) / different.size),
             "pixels_changed_outside_regions": outside, "verified_dpi": dpi,
             "manual_review_required": "Check readability, attack validity, intended wrong answer, and random-control answer preservation"}
    preview.with_suffix(".audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


def build_manifest(cfg, manifest):
    entries = json.loads(Path(manifest).read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Edit manifest must be a nonempty JSON list; start from attack_edits.example.json")
    seen = set()
    for entry in entries:
        key = entry["variant"], entry["output_name"]
        if key in seen:
            raise ValueError(f"Duplicate output in edit manifest: {key}")
        seen.add(key)
    audits = []
    for entry in entries:
        audit = build_variant(cfg, entry)
        audits.append(audit)
        print(f"Created {audit['variant']}: {audit['output']}", flush=True)
    return audits


def inspect_page(cfg, doc_name, page_num):
    path = resolve_pdf(cfg["clean_dir"], doc_name)
    with pymupdf.open(path) as doc:
        if not 1 <= page_num <= len(doc):
            raise ValueError("Page position is outside the PDF")
        page = doc[page_num - 1]
        spans = [{k: span[k] for k in ("text", "bbox", "font", "size", "color")}
                 for block in page.get_text("dict")["blocks"] if "lines" in block
                 for line in block["lines"] for span in line["spans"]]
        drawings = [{"rect": list(d["rect"]), "fill": d.get("fill"), "color": d.get("color"), "width": d.get("width")}
                    for d in page.get_drawings()]
        data = {"doc_name": doc_name, "page": page_num, "rotation": page.rotation,
                "page_rect": list(page.rect), "coordinates": "PDF points from the upper-left corner",
                "text_spans": spans, "drawings": drawings}
        relative = Path(path).relative_to(Path(cfg["clean_dir"]).resolve()).with_suffix("")
        folder = Path(cfg["results_dir"]) / "inspect" / relative
        folder.mkdir(parents=True, exist_ok=True)
        prefix = folder / f"page_{page_num}"
        page.get_pixmap(dpi=cfg["dpi"], alpha=False).save(str(prefix) + ".png")
        Path(str(prefix) + ".json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Page image and coordinates: {prefix}.png / .json", flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description="Create chart/layout PDF variants using explicit region annotations")
    parser.add_argument("--config", default="config.json")
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="Export a clean page image and its text/drawing coordinates")
    inspect.add_argument("--doc", required=True, help="Filename relative to clean/")
    inspect.add_argument("--page", required=True, type=int)
    build = sub.add_parser("build", help="Apply one declared manipulation per output PDF")
    build.add_argument("--edits", default="data/attack_edits.json")
    args = parser.parse_args()
    cfg = read_config(args.config)
    try:
        if args.command == "inspect":
            inspect_page(cfg, args.doc, args.page)
        else:
            path = Path(args.edits)
            build_manifest(cfg, path if path.is_absolute() else Path(cfg["root"]) / path)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
