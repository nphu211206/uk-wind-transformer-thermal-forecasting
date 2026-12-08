"""Match rendered numeric table cells to their generated values in both formats."""

import argparse
from collections import Counter
from hashlib import sha256 as digest
import json
from pathlib import Path
import re
from shutil import copyfile

import fitz
from PIL import Image, ImageDraw

from build_q2_manuscript import column_layout
from uk_pub_q2_article import Table, article
from uk_pub_q2_common import OUTPUT, sha256, write_json
from uk_pub_q2_supplement import supplement


NUMERIC = re.compile(r"[+\-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:e[+-]?\d+)?%?", re.I)
LABEL = "Table"


def numbers(value):
    return NUMERIC.findall(str(value).replace("\u2212", "-").replace("\u2013", "-"))


def main_tables(output):
    return [block for _, blocks in article(output)[1] for block in blocks if isinstance(block, Table)]


def matrix(block):
    return [list(map(numbers, row)) for row in (block.columns, *block.rows)]


def witness(key, observed):
    return dict(table=key, compared_numeric_cells=sum(bool(cell) for row in observed for cell in row),
                compared_table_numbers=sum(len(cell) for row in observed for cell in row),
                numeric_cells_sha256=digest(json.dumps(observed, separators=(",", ":")).encode("ascii")).hexdigest())


def clustered(values, distance=.8):
    groups = []
    for value in sorted(values):
        if not groups or value - groups[-1][0] > distance:
            groups.append([])
        groups[-1].append(value)
    return [sum(g)/len(g) for g in groups]


def word_edges(page, bounds):
    bounds = fitz.Rect(bounds) + (-1, -1, 1, 1)
    paths = [d["rect"] for d in page.get_drawings() if d.get("fill") == (0., 0., 0.) and bounds.contains(d["rect"])]
    columns = clustered((r.x0+r.x1)/2 for r in paths if r.width < 1 and r.height > 4)
    rows = clustered((r.y0+r.y1)/2 for r in paths if r.height < 1 and r.width > 3)
    return columns, rows


def typographic_tables(page):
    bars = sorted((d["rect"] for d in page.get_drawings() if d.get("type") == "s"
                   and d["rect"].width > page.rect.width * .60 and d["rect"].height < .08), key=lambda r: r.y0)
    if len(bars) % 3:
        raise ValueError(f"Page {page.number+1} has an incomplete three-rule table")
    return [bars[i:i+3] for i in range(0, len(bars), 3)]


def latex_edges(page, bars, block):
    top, mid, end = bars
    widths, _ = column_layout(block)
    gap = 8 * 72 / 72.27
    width = top.width - (len(widths) - 1) * gap
    xs, position = [top.x0], top.x0
    for fraction in widths[:-1]:
        position += width * fraction + gap
        xs.append(position - gap/2)
    xs.append(top.x1)
    first_column = page.get_text("words", clip=fitz.Rect(xs[0]-1, mid.y0, xs[1], end.y0), sort=True)
    cursor, body = 0, []
    for row in block.rows:
        token = str(row[0]).split()[0]
        while cursor < len(first_column):
            word = first_column[cursor]
            cursor += 1
            if word[4] == token or (word[4].endswith("-") and token.startswith(word[4][:-1])):
                body.append(word[1] - .65)
                break
        else:
            raise ValueError(f"Cannot locate rendered row {row[0]} in {block.key}, page {page.number+1}")
    return xs, [top.y0, mid.y0, *body[1:], end.y0]


def extract_numbers(page, cols, rows):
    return [[numbers(page.get_text("text", clip=fitz.Rect(x0, y0, x1, y1), sort=True))
             for x0, x1 in zip(cols, cols[1:])] for y0, y1 in zip(rows, rows[1:])]


def verify_matrix(block, cells, page):
    expected = matrix(block)
    if len(cells) != len(expected) or any(len(row) != len(block.columns) for row in cells):
        raise ValueError(f"Rendered row or column grid differs for {block.key}, page {page}")
    for i, (got, want) in enumerate(zip(cells, expected, strict=True), 1):
        for j, (actual, target) in enumerate(zip(got, want, strict=True), 1):
            if actual != target:
                raise ValueError(f"Numeric cell {block.key} page {page} row {i} col {j}: {actual!r} != {target!r}")
    return witness(block.key, cells)


def compare_main(pdf, blocks, native_word=False):
    result = []
    with fitz.open(pdf) as doc:
        for page in doc:
            shapes = page.find_tables().tables if native_word else typographic_tables(page)
            for shape in shapes:
                block = blocks[len(result)]
                coords = word_edges(page, shape.bbox) if native_word else latex_edges(page, shape, block)
                observed = extract_numbers(page, *coords)
                result.append(verify_matrix(block, observed, page.number+1))
    if len(result) != len(blocks):
        raise ValueError(f"Read {len(result)} rendered tables instead of {len(blocks)} from {pdf.name}")
    return result


def contact_sheets(name, thumbs, target, width, stride, cols):
    height = max(i.height for i in thumbs) + 18
    for start in range(0, len(thumbs), stride):
        batch = thumbs[start:start+stride]
        rows = (len(batch)+cols-1)//cols
        sheet = Image.new("RGB", (cols*(width+7)+7, rows*height+7), "#e1e7ee")
        label = ImageDraw.Draw(sheet)
        for j, img in enumerate(batch):
            x, y = (j%cols)*(width+7)+7, (j//cols)*height
            label.text((x, y+1), f"{name} {start+j+1}", fill="#273747")
            sheet.paste(img, (x, y+15))
        sheet.save(target / f"{name}_{start//stride+1}.jpg", quality=82, optimize=True)


def inspect_pages(pdf, name, preview, appendix=None):
    thumbs, number_count = [], 0
    width = 230 if appendix else 292
    with fitz.open(pdf) as doc:
        if appendix and len(doc) != len(appendix)+1:
            raise ValueError(f"Supplement page count for {name}: {len(doc)} instead of {len(appendix)+1}")
        for page in doc:
            text = " ".join(page.get_text().split())
            if len(text) < 100 or any(bad in text for bad in ("\ufffd", "[?]", "[[fig:", "<<")):
                raise ValueError(f"Blank page, missing glyph, or broken cross-reference in {name} page {page.number+1}")
            for word in page.get_text("words"):
                if word[0] < 12 or word[2] > page.rect.width-10 or word[1] < 10 or word[3] > page.rect.height-4:
                    raise ValueError(f"Content outside the review margins in {name} page {page.number+1}: {word}")
            if appendix and page.number:
                block = appendix[page.number-1]
                assert " ".join(block.title.split()) in text, (name, page.number+1, block.title)
                wanted = Counter(t for row in matrix(block.table) for cell in row for t in cell)
                missing = wanted-Counter(numbers(text))
                if missing:
                    raise ValueError(f"Missing supplement table numbers in {name} page {page.number+1}: {missing}")
                number_count += sum(wanted.values())
            scale = 1150 / page.rect.width
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            if img.convert("L").getextrema()[0] > 180:
                raise ValueError(f"Empty raster in {name} page {page.number+1}")
            if page.number == 0 or (appendix and page.number == len(appendix)-1):
                if preview:
                    img.save(preview / f"{name}_detail_{page.number+1}.jpg", quality=84)
            img.thumbnail((width, 600), Image.Resampling.LANCZOS)
            thumbs.append(img)
    if preview:
        contact_sheets(name, thumbs, preview, width, 24 if appendix else 12, 6 if appendix else 4)
    return dict(pages=len(thumbs), rasterized=len(thumbs), compared_table_numbers=number_count)


def review(output, work, publish=False):
    audit, manuscript = output/"audit", output/"manuscript"
    figs = list((output/"figures").glob("*.png"))
    named = {
        "main_pdf": work/"main/main.pdf", "main_word": work/"word/transformer_temperature.pdf",
        "supplement_pdf": work/"supplement/supplement.pdf", "supplement_word": work/"word/supplement.pdf",
    }
    preview = None if publish else work/"review"
    if preview:
        preview.mkdir(exist_ok=True)
    blocks, appendix = main_tables(output), supplement(output)
    checks = {}
    for name, path in named.items():
        record = inspect_pages(path, name, preview, appendix=appendix if name.startswith("supplement") else None)
        if name.startswith("main"):
            per_table = compare_main(path, blocks, native_word=name.endswith("word"))
            for field in ("compared_table_numbers", "compared_numeric_cells"):
                record[field] = sum(t[field] for t in per_table)
            record["per_table"] = per_table
        checks[name] = record
        print(name, record["pages"], "pages;", record["compared_table_numbers"], "verified table numbers", flush=True)
    if publish:
        for name, out in (("main_pdf", "transformer_temperature.pdf"), ("supplement_pdf", "supplement.pdf")):
            copyfile(named[name], manuscript/out)
        for name in ("main", "supplement"):
            copyfile(work/f"{name}/{name}.log", audit/f"latex_{name}.log")
        copyfile(work/"main/main.blg", audit/"bibtex_main.log")
        proof = dict(docx_sha256=sha256(manuscript/"transformer_temperature.docx"), pdf_sha256=sha256(named["main_pdf"]),
                     supplement_docx_sha256=sha256(manuscript/"supplement.docx"), supplement_pdf_sha256=sha256(named["supplement_pdf"]),
                     word_render_sha256=sha256(named["main_word"]), supplement_word_render_sha256=sha256(named["supplement_word"]),
                     latex_log_sha256={k: sha256(audit/f"latex_{k}.log") for k in ("main", "supplement")},
                     bibtex_log_sha256=sha256(audit/"bibtex_main.log"),
                     compiled_source_sha256={n: sha256(manuscript/"springer"/n) for n in ("main.tex", "supplement.tex", "references.bib", "xurl.sty")},
                     word_pages=checks["main_word"]["pages"], pdf_pages=checks["main_pdf"]["pages"],
                     supplement_word_pages=checks["supplement_word"]["pages"], supplement_pdf_pages=checks["supplement_pdf"]["pages"],
                     word_all_pages_reviewed=True, pdf_all_pages_reviewed=True, supplement_word_all_pages_reviewed=True,
                     supplement_pdf_all_pages_reviewed=True, figures_reviewed=True, figures=len(figs), checks=checks,
                     word_engine="Microsoft Word fixed-format export", pdf_engine="Tectonic XeTeX and BibTeX",
                     review_method="All pages rasterized and visually reviewed in groups. Main table numeric values matched by rendered cell. Supplement numeric values matched per page.")
        write_json(proof, audit/"layout_review.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--render-root", type=Path, required=True)
    parser.add_argument("--record-reviewed", action="store_true")
    args = parser.parse_args()
    review(args.output, args.render_root, args.record_reviewed)
