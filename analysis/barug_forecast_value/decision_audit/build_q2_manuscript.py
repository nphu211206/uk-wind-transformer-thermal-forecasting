"""Build the editable manuscript and a portable Springer Nature source project."""

import argparse
from copy import deepcopy
from html import unescape
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from docx.opc.constants import RELATIONSHIP_TYPE

from uk_pub_q2_article import Equation, Figure, KEYWORDS, METHOD_HEADINGS, RESULT_HEADINGS, TITLE, Table, article
from uk_pub_q2_common import OUTPUT, SOURCE, read_json, record
from uk_pub_q2_submission import AI_DRAFT, Declaration, PREFLIGHT, TEMPLATE as AUTHOR_TEMPLATE, author_info, cover_letter, endmatter
from uk_pub_q2_supplement import GLOSSARY, supplement


PATTERN = re.compile(r"<<([a-z_,]+)>>")
EXHIBIT = re.compile(r"\[\[(tab|fig):([a-z0-9_]+)\]\]")
INLINE = re.compile(PATTERN.pattern + "|" + EXHIBIT.pattern)
INTERNAL_VERSION = re.compile(r"\b(?:v[0-3](?!\.\d)|CPU sprint|handoff)\b", re.I)
LABEL = {"tab": "Table", "fig": "Figure"}
SUBHEADINGS = {*METHOD_HEADINGS, *RESULT_HEADINGS}
TEMPLATE = SOURCE.parents[2] / "latex"
CLASS_FILES = ("sn-jnl.cls", "sn-mathphys.bst")
URL_FILES = ("xurl.sty", "xurl-LICENSE.txt")
WEB = re.compile(r"https://[a-zA-Z0-9./_-]+[a-zA-Z0-9/]")
ACCENTS = {"\u00f8": r"{\o}", "\u00d8": r"{\O}", "\u00e6": r"{\ae}", "\u00c6": r"{\AE}",
           "\u00e5": r"{\aa}", "\u00c5": r"{\AA}", "\u00e8": r"{\`e}", "\u00e9": r"{\'e}",
           "\u0161": r"{\v{s}}", "\u0107": r"{\'c}"}


def citations(sections):
    return list(dict.fromkeys(
        key for _, items in sections for text in items if isinstance(text, str)
        for m in PATTERN.finditer(text) for key in m[1].split(",")))


def exhibit_numbers(sections):
    labels = {}
    for kind, cls, field in (("tab", Table, "key"), ("fig", Figure, "stem")):
        items = (block for _, blocks in sections for block in blocks if isinstance(block, cls))
        for i, block in enumerate(items, 1):
            key = (kind, getattr(block, field))
            if not key[1] or key in labels:
                raise ValueError(f"Missing or duplicate exhibit label: {key}")
            labels[key] = i
    mentions = {m.groups() for _, blocks in sections for b in blocks if isinstance(b, str)
                for m in EXHIBIT.finditer(b)}
    if mentions != labels.keys():
        raise ValueError(f"Unmatched exhibit labels: {mentions.symmetric_difference(labels)}")
    return labels


def tex(value):
    replacements = {
        "\\": r"\textbackslash{}", "%": r"\%", "$": r"\$", "&": r"\&", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}", "<": r"\textless{}", ">": r"\textgreater{}",
    }
    return "".join(replacements.get(c, ACCENTS.get(c, c)) for c in str(value)).replace(
        "degC", r"\textdegree{}C")


def display(value):
    return str(value).replace("degC", "\N{DEGREE SIGN}C")


def cited_tex(value):
    def linked(text):
        parts = WEB.split(text)
        urls = WEB.findall(text)
        return "".join(tex(part) + (r"\url{" + urls[i] + "}" if i < len(urls) else "") for i, part in enumerate(parts))

    result, end = [], 0
    for m in INLINE.finditer(value):
        token = "\\cite{" + m[1] + "}" if m[1] else LABEL[m[2]] + r"~\ref{" + m[2] + ":" + m[3] + "}"
        result.extend((linked(value[end:m.start()]), token))
        end = m.end()
    return "".join(result) + linked(value[end:])


def cited_word(value, index, exhibits=None):
    def substitute(match):
        if match[1]:
            return "[" + ", ".join(str(index[k]) for k in match[1].split(",")) + "]"
        return f"{LABEL[match[2]]} {(exhibits or {})[match[2], match[3]]}"

    return INLINE.sub(substitute, value)


def ascii_write(path, text):
    path.write_text(text, encoding="ascii", newline="\n")
    return path


def bib_string(s):
    escaped = re.sub(r"([%&#_])", r"\\\1", str(s))
    return "".join(ACCENTS.get(c, c) for c in escaped)


def bibtex(refs):
    output = []
    for item in refs:
        kind = item["entry_type"]
        venue_field = {"article": "journal", "inproceedings": "booktitle", "misc": "howpublished"}[kind]
        fields = {"author": item["author"], "title": "{" + item["title"] + "}", "year": item["year"],
                  venue_field: item.get("booktitle", item["venue"]), "doi": item.get("doi", ""),
                  "volume": item.get("volume", ""), "number": item.get("issue", ""), "pages": item.get("pages", "")}
        if not item.get("doi"):
            fields["url"] = item["url"]
        body = ",\n".join(f"  {key} = {{{bib_string(value)}}}" for key, value in fields.items() if value)
        output.append(f"@{kind}{{{item['key']},\n{body}\n}}")
    return "\n\n".join(output) + "\n"


def column_layout(block):
    widths, numbers = [], []
    for index, values in enumerate(zip(*block.rows, strict=True)):
        words = [str(x) for x in values]
        number = all(re.match(r"^(?:[-+]?\d|\[|NA$)", x) for x in words)
        lengths = sorted(map(len, words))
        text = lengths[round(.9*(len(lengths)-1))]
        header = block.columns[index]
        longest = max(map(len, header.split()))
        widths.append(max(5.5, min(31, max(len(header)*.90, longest*1.22, text) + 1.2)))
        numbers.append(number)
    if block.key == "related":
        widths = [1.08, 1.05, 1.08, .88, .91, 1.0]
    total = sum(widths)
    size = len(widths)
    scaled = [round(size * x / total, 2) for x in widths]
    widest = max(range(size), key=lambda i: scaled[i])
    scaled[widest] = round(scaled[widest] + (size - sum(scaled)), 2)
    return [x / size for x in scaled], numbers


def table_cell_tex(block, value):
    rendered = tex(value)
    if block.key == "transfer":
        return re.sub(r" (\[[-0-9., ]+\])", r"\\par\\mbox{\1}", rendered)
    return rendered


def table_tex(block, floating=True):
    widths, numbers = column_layout(block)
    size = len(block.columns)
    spec = "@{}" + "".join(
        r">{\hsize=" + f"{size*w:.2f}" + r"\hsize\linewidth=\hsize" +
        (r"\raggedleft" if num else r"\raggedright") + r"\arraybackslash}X"
        for w, num in zip(widths, numbers)) + "@{}"
    body = [" & ".join(table_cell_tex(block, cell) for cell in row) + r" \\" for row in block.rows]
    head = " & ".join(r"\textbf{" + tex(cell) + "}" for cell in block.columns) + r" \\"
    if floating:
        first = (r"\begin{table}[!htbp]", r"\caption{" + tex(block.caption) + "}",
                 r"\label{tab:" + block.key + "}", r"\centering\footnotesize")
    else:
        first = (r"\par\begingroup", r"\footnotesize", r"\renewcommand{\arraystretch}{1.21}")
    note = (r"\par\smallskip{\raggedright " + tex(block.note) + r"\par}",) if block.note else ()
    return "\n".join((
        *first, r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule", head, r"\midrule",
        *body, r"\bottomrule", r"\end{tabularx}", *note, r"\end{table}" if floating else r"\par\endgroup",
    ))


def latex_authors(info):
    if info["review_mode"] == "double_blind":
        return [r"\author[1]{\fnm{Anonymized} \sur{authors}}",
                r"\affil[1]{\orgname{Author information withheld for review}}"]
    affiliations = list(dict.fromkeys(a["affiliation"] for a in info["authors"]))
    lines = []
    for author in info["authors"]:
        mark = "*" if author.get("corresponding") else ""
        index = affiliations.index(author["affiliation"]) + 1
        first = r"\fnm{" + tex(author["given"]) + "}"
        last = r"\sur{" + tex(author["family"]) + "}"
        name = last + r"\ " + first if author.get("display_name") == f"{author['family']} {author['given']}" else first + " " + last
        if author.get("orcid"):
            name += r"\enspace\authororcid{" + author["orcid"] + "}"
        lines.append(r"\author" + mark + f"[{index}]" + "{" + name + "}")
        if author.get("email"):
            lines.append(r"\email{" + tex(author["email"]) + "}")
    lines.extend(r"\affil[" + str(i) + r"]{\orgname{" + tex(name) + "}}"
                 for i, name in enumerate(affiliations, 1))
    return lines


def latex_document(abstract, sections, info):
    body = [
        r"\RequirePackage{fix-cm}",
        r"\documentclass[pdflatex,sn-mathphys,Numbered]{sn-jnl}",
        r"\usepackage{graphicx}", r"\usepackage{booktabs}", r"\usepackage{tabularx}", r"\usepackage{amsmath}",
        r"\usepackage{manyfoot}", r"\usepackage{xcolor}", r"\usepackage{xurl}",
        r"\providecommand{\burl}[1]{\url{#1}}",
        r"\DeclareMathSizes{12.045}{12}{8}{5}",
        r"\newcommand{\authororcid}[1]{\href{https://orcid.org/#1}{\mbox{\normalfont\small ORCID #1}}}",
        r"\urlstyle{same}", r"\raggedbottom",
        r"\makeatletter\def\toclevel@subparagraph{2}\makeatother",
        r"\begin{document}", r"\title{" + tex(TITLE) + "}",
        *latex_authors(info),
        r"\abstract{" + tex(abstract) + "}", r"\keywords{" + tex(", ".join(KEYWORDS)) + "}", r"\maketitle",
    ]
    for name, blocks in sections:
        if name == "Declarations":
            body.append(r"\backmatter")
        heading = r"\subsection" if name in SUBHEADINGS else r"\section"
        body.append(heading + "{" + tex(name) + "}")
        for block in blocks:
            if isinstance(block, Table):
                body.append(table_tex(block))
            elif isinstance(block, Figure):
                body.extend((r"\begin{figure}[!htbp]", r"\centering",
                             r"\includegraphics[width=\linewidth,height=.71\textheight,keepaspectratio]{figures/" + block.stem + ".pdf}",
                             r"\caption{" + tex(block.caption) + "}", r"\label{fig:" + block.stem + "}",
                             r"\end{figure}"))
            elif isinstance(block, Equation):
                body.append("\\begin{equation}\n" + block.tex + "\n\\end{equation}")
            elif isinstance(block, Declaration):
                body.extend((r"\bmhead{" + tex(block.name) + "}", cited_tex(block.text)))
            else:
                body.append(cited_tex(block))
    body.extend((r"\begingroup\sloppy\raggedright", r"\setlength{\emergencystretch}{3em}",
                 r"\setlength{\bibsep}{.6em}",
                 r"\bibliography{references}", r"\endgroup", r"\end{document}"))
    return "\n\n".join(body) + "\n"


def style_word(doc, landscape=False):
    page = doc.sections[0]
    page.page_width, page.page_height = (Inches(11), Inches(8.5)) if landscape else (Inches(8.5), Inches(11))
    page.left_margin = page.right_margin = page.top_margin = page.bottom_margin = Inches(.55 if landscape else 1)
    for name, size in [("Normal", 12), ("Title", 18), ("Heading 1", 15), ("Heading 2", 12), ("Caption", 10)]:
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Times New Roman", Pt(size), RGBColor.from_string("000000")
        fonts = style.element.get_or_add_rPr().rFonts
        for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "csTheme"):
            fonts.attrib.pop(qn("w:" + key), None)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.space_before = Pt(0 if name == "Normal" else 8)
        style.paragraph_format.line_spacing = 2.0 if name == "Normal" and not landscape else 1.10
    doc.styles["Heading 1"].paragraph_format.keep_with_next = True
    doc.styles["Heading 2"].paragraph_format.keep_with_next = True
    if not landscape:
        numbering = OxmlElement("w:lnNumType")
        for key, value in {"countBy": "1", "start": "1", "restart": "continuous", "distance": "240"}.items():
            numbering.set(qn("w:" + key), value)
        page._sectPr.insert_element_before(numbering, "w:pgNumType", "w:cols", "w:docGrid")
    for border in doc.styles["Title"].element.xpath("./w:pPr/w:pBdr/w:bottom"):
        border.set(qn("w:val"), "nil")
    foot = page.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    foot._p.append(field)


def table_word(doc, block, index=None, note=None):
    note = block.note if note is None else note
    if index is not None:
        cap = doc.add_paragraph(f"Table {index}. {display(block.caption)}", style="Caption")
        cap.paragraph_format.keep_with_next = True
    table = doc.add_table(rows=1, cols=len(block.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    if index is None:
        margins = OxmlElement("w:tblCellMar")
        for side in ("left", "right"):
            bound = OxmlElement("w:" + side)
            bound.set(qn("w:w"), "48")
            bound.set(qn("w:type"), "dxa")
            margins.append(bound)
        table._tbl.tblPr.insert_element_before(margins, "w:tblLook")
    page = doc.sections[0]
    fraction, numbers = column_layout(block)
    usable = page.page_width.inches - page.left_margin.inches - page.right_margin.inches
    width = [usable * x for x in fraction]
    for j, col in enumerate(table.columns):
        col.width = Inches(width[j])
    trpr = table.rows[0]._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:tblHeader"))
    for i, values in enumerate([block.columns, *block.rows]):
        row = table.rows[0] if i == 0 else table.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for j, value in enumerate(values):
            cell = row.cells[j]
            cell.width = Inches(width[j])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = p.paragraph_format.space_before = Pt(1.4 if index is None else 3)
            p.paragraph_format.line_spacing = 1.0
            if i == 0 or (index is not None and i < len(block.rows)) or (note and i == len(block.rows)):
                p.paragraph_format.keep_with_next = True
            if numbers[j]:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(display(value))
            r.bold = i == 0
            r.font.size = Pt(9)
    if note:
        p = doc.add_paragraph(display(note))
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.keep_together = True
        p.runs[0].font.size = Pt(10)


def add_hyperlink(p, text, target, internal=False):
    element = OxmlElement("w:hyperlink")
    if internal:
        element.set(qn("w:anchor"), target)
    else:
        element.set(qn("r:id"), p.part.relate_to(target, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
    run = p.add_run(text)
    run.underline = True
    run.font.color.rgb = RGBColor.from_string("234E73")
    element.append(deepcopy(run._r))
    p._p.remove(run._r)
    p._p.append(element)


def word_bookmark(paragraph, name, index):
    start, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    start.set(qn("w:name"), name)
    for tag in (start, end):
        tag.set(qn("w:id"), str(index))
    paragraph._p.insert(1, start)
    paragraph._p.append(end)


def native_equations(sections):
    formulas = [item.tex for _, blocks in sections for item in blocks if isinstance(item, Equation)]
    source = "\n\n".join(f"$$\n{formula}\n$$" for formula in formulas)
    with TemporaryDirectory(prefix="q2_equations_") as work:
        output = Path(work) / "equations.docx"
        result = subprocess.run(["pandoc", "--from=markdown", "--to=docx", "--output", str(output)],
                                input=source, capture_output=True, encoding="utf-8")
        if result.returncode:
            raise RuntimeError(f"Pandoc equation conversion failed: {result.stderr.strip()}")
        math = Document(output).element.xpath(".//m:oMath")
    if len(math) != len(formulas):
        raise ValueError("Pandoc failed to convert all manuscript equations to Word math")
    return iter(math)


def word_document(root, abstract, sections, refs, info):
    doc = Document()
    style_word(doc)
    doc.core_properties.title = TITLE
    doc.core_properties.author = ""
    doc.core_properties.subject = "Research manuscript for peer review"
    doc.add_paragraph(TITLE, style="Title")
    if info["review_mode"] == "single_blind":
        authors = info["authors"]
        names = [a.get("display_name") or (a["given"] + " " + a["family"]) for a in authors]
        doc.core_properties.author = ", ".join(names)
        doc.add_paragraph(", ".join(names))
        for affiliation in dict.fromkeys(a["affiliation"] for a in authors):
            doc.add_paragraph(affiliation)
        for author in authors:
            if author.get("corresponding"):
                doc.add_paragraph("Correspondence: " + author["email"])
            if author.get("orcid"):
                p = doc.add_paragraph("ORCID ")
                add_hyperlink(p, author["orcid"], "https://orcid.org/" + author["orcid"])
    doc.add_heading("Abstract", 1)
    doc.add_paragraph(display(abstract))
    doc.add_paragraph("Keywords - " + ", ".join(KEYWORDS))
    index = {m["key"]: i for i, m in enumerate(refs, 1)}
    exhibits = exhibit_numbers(sections)
    math = native_equations(sections)
    tables, figures, equations = 0, 0, 0
    for name, blocks in sections:
        doc.add_heading(name, 2 if name in SUBHEADINGS else 1)
        for block in blocks:
            if isinstance(block, Table):
                tables += 1
                table_word(doc, block, tables)
            elif isinstance(block, Figure):
                figures += 1
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(6)
                p.paragraph_format.line_spacing = 1.0
                run = p.add_run()
                run.add_picture(str(root / "figures" / (block.stem + ".png")), width=Inches(6.35))
                p.paragraph_format.keep_with_next = True
                doc.add_paragraph(f"Figure {figures}. {display(block.caption)}", style="Caption")
            elif isinstance(block, Equation):
                equations += 1
                p = doc.add_paragraph()
                tabs = p.paragraph_format.tab_stops
                tabs.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
                tabs.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
                p.add_run("\t")
                p._p.append(deepcopy(next(math)))
                p.add_run(f"\t({equations})")
            elif isinstance(block, Declaration):
                doc.add_heading(block.name, 2)
                p = doc.add_paragraph()
                text = display(block.text)
                last = 0
                for match in WEB.finditer(text):
                    p.add_run(text[last:match.start()])
                    add_hyperlink(p, match[0], match[0])
                    last = match.end()
                p.add_run(text[last:])
            else:
                doc.add_paragraph(display(cited_word(block, index, exhibits)))
    doc.add_heading("References", 1)
    for i, item in enumerate(refs, 1):
        names = [name.strip("{}").split(", ", 1) for name in item["author"].split(" and ")]
        authors = ", ".join(
            parts[0] + (" " + "".join(word[0] + "." for word in parts[1].split()) if len(parts) == 2 else "")
            for parts in names)
        details = item["venue"]
        if item.get("volume"):
            details += f" {item['volume']}" + (f"({item['issue']})" if item.get("issue") else "")
        if item.get("pages"):
            details += ", " + item["pages"].replace("--", "-")
        p = doc.add_paragraph(f"{i}. {authors} ({item['year']}). {item['title']}. {details}. ")
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_together = True
        p.paragraph_format.left_indent = Inches(.25)
        p.paragraph_format.first_line_indent = Inches(-.25)
        add_hyperlink(p, item.get("doi", "Archive link"), item["url"])
        for run in p.runs:
            run.font.size = Pt(10.5)
        for child in p._p.xpath("./w:hyperlink/w:r"):
            s = OxmlElement("w:sz")
            s.set(qn("w:val"), "21")
            child.get_or_add_rPr().append(s)
    path = root / "manuscript" / "transformer_temperature.docx"
    doc.save(path)
    return path


def supplement_exports(output, project, pages):
    title = "Supplementary material"
    doc = Document()
    style_word(doc, landscape=True)
    doc.core_properties.title = title
    doc.core_properties.author = ""
    doc.add_paragraph(title, "Title")
    doc.add_paragraph(TITLE)
    body = [
        r"\documentclass[10pt]{article}",
        r"\usepackage[letterpaper,landscape,margin=.55in]{geometry}",
        r"\usepackage{booktabs,tabularx}", r"\usepackage{amsmath}", r"\usepackage[hidelinks]{hyperref}",
        r"\parindent=0pt", r"\raggedbottom", r"\begin{document}",
        r"\section*{" + tex(title) + "}", tex(TITLE) + r"\par\medskip",
    ]
    for para in GLOSSARY:
        doc.add_paragraph(display(para))
        body.append(tex(para) + r"\par\medskip")
    doc.add_heading("Table index", 1)
    body.append(r"\subsection*{Table index}")
    index = {}
    for i, page in enumerate(pages, 2):
        index.setdefault(re.sub(r" \(\d+ of \d+\)$", "", page.title), i)
    entries = [(f"{name}, page {first}", f"supp_{first}") for name, first in index.items()]
    body.append(r"\begin{tabularx}{\linewidth}{@{}XX@{}}")
    for i in range(0, len(entries), 2):
        cells = entries[i:i+2]
        p = doc.add_paragraph()
        p.paragraph_format.tab_stops.add_tab_stop(Inches(4.95))
        p.paragraph_format.space_after = Pt(1.8)
        if len(cells) == 2:
            add_hyperlink(p, *cells[0], internal=True)
            p.add_run("\t")
            add_hyperlink(p, *cells[1], internal=True)
        else:
            add_hyperlink(p, *cells[0], internal=True)
        for child in p._p.xpath("./w:hyperlink/w:r"):
            size = OxmlElement("w:sz")
            size.set(qn("w:val"), "20")
            child.get_or_add_rPr().append(size)
        links = [r"\hyperlink{" + anchor + "}{" + tex(label) + "}" for label, anchor in cells]
        body.append(" & ".join(links + [""]*(2-len(links))) + r" \\")
    body.append(r"\end{tabularx}")
    for i, page in enumerate(pages, 2):
        doc.add_page_break()
        heading = doc.add_heading(page.title, 1)
        anchor = f"supp_{i}"
        word_bookmark(heading, anchor, i)
        table_word(doc, page.table, note=page.note)
        body.extend([r"\newpage", r"\hypertarget{" + anchor + r"}{}\section*{" + tex(page.title) + "}",
                     table_tex(page.table, floating=False), r"\smallskip{\small " + tex(page.note) + r"\par}"])
    word = output / "manuscript" / "supplement.docx"
    doc.save(word)
    body.append(r"\end{document}")
    return [word, ascii_write(project / "supplement.tex", "\n\n".join(body) + "\n")]


def cover_letter_word(path, text):
    doc = Document()
    page = doc.sections[0]
    page.page_width, page.page_height = Inches(8.5), Inches(11)
    page.left_margin = page.right_margin = page.top_margin = page.bottom_margin = Inches(1)
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Times New Roman", Pt(12)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.15
    for block in text.strip().split("\n\n"):
        doc.add_paragraph(block)
    doc.save(path)
    return path


def run(output, metadata=None):
    abstract, sections = article(output)
    published_metadata = output / "manuscript" / "author_metadata.json"
    if metadata is None and published_metadata.is_file():
        metadata = published_metadata
    info = author_info(metadata)
    results_index = next(i for i, (heading, _) in enumerate(sections) if heading == "Results")
    ai = ("AI-assisted preparation", (info.get("ai_disclosure", "").strip() or AI_DRAFT,))
    sections = (*sections[:results_index], ai, *sections[results_index:])
    sections = (*sections, *endmatter(info))
    inventory = {r["key"]: r for r in read_json(output / "audit" / "literature_audit.json")["references"]}
    order = citations(sections)
    if set(order) != set(inventory):
        raise ValueError(f"Unmatched reference keys: {set(order).symmetric_difference(inventory)}")
    refs = [dict(inventory[key]) for key in order]
    for item in refs:
        for field in ("author", "title", "venue"):
            item[field] = unescape(item[field])
        item["pages"] = re.sub(r"(?<=\d)-(?=\d)", "--", item["pages"])
        item["venue"] = re.sub(r"\bv([34])\b", r"\g<1>", item["venue"])
        item["title"] = re.sub(r"\(v([34])\)", r"(release \1)", item["title"])
    project = output / "manuscript" / "springer"
    assets = project / "figures"
    assets.mkdir(parents=True, exist_ok=True)
    files = [word_document(output, abstract, sections, refs, info)]
    source = latex_document(abstract, sections, info)
    if INTERNAL_VERSION.search(source):
        raise ValueError("Internal version naming in manuscript")
    files.extend([ascii_write(project / "main.tex", source), ascii_write(project / "references.bib", bibtex(refs))])
    pages = supplement(output)
    files.extend(supplement_exports(output, project, pages))
    for name in CLASS_FILES:
        files.append(Path(shutil.copyfile(TEMPLATE / name, project / name)))
    for name in URL_FILES:
        files.append(Path(shutil.copyfile(SOURCE / "tex" / name, project / name)))
    figure_order = []
    for _, blocks in sections:
        for item in blocks:
            if isinstance(item, Figure):
                name = item.stem + ".pdf"
                files.append(Path(shutil.copyfile(output / "figures" / name, assets / name)))
                figure_order.append(name)
    figure_list = "".join(f"   Figure {i}: {name}\n" for i, name in enumerate(figure_order, 1))
    files.append(ascii_write(output / "manuscript" / "submission_preflight.txt", PREFLIGHT + figure_list))
    letter_text = cover_letter(info)
    files.append(ascii_write(output / "manuscript" / "cover_letter_jeas.txt", letter_text))
    files.append(cover_letter_word(output / "manuscript" / "cover_letter_jeas.docx", letter_text))
    files.append(ascii_write(output / "manuscript" / "author_metadata_template.json",
                             json.dumps(AUTHOR_TEMPLATE, indent=2) + "\n"))
    if metadata and metadata.resolve() == published_metadata.resolve():
        files.append(published_metadata)
    record(output, "manuscript", files, [Path(__file__).name, "uk_pub_q2_article.py",
                                         "uk_pub_q2_submission.py", "uk_pub_q2_supplement.py"],
           parents=("statistics", "figures", "sources", "provenance", "held_extension", "editor_audit", "neural", "alarms"),
           inputs=[*(TEMPLATE / name for name in CLASS_FILES), *(SOURCE / "tex" / name for name in URL_FILES),
                   *([metadata] if metadata and published_metadata not in files else [])],
           design={"source": "Single table-driven text for Word and Springer Nature LaTeX.",
                   "review_mode": info["review_mode"], "supplement_table_pages": len(pages)})
    print(f"Saved {len(files)} manuscript and source files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--author-info", type=Path)
    args = parser.parse_args()
    run(args.output, args.author_info)
