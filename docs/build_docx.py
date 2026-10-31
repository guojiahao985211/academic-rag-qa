"""把 docs/design_doc.md 转换为 Word 文档（毕业设计可提交格式）。

支持：标题(#~####)、无序/有序列表、围栏代码块、表格、引用(>)、加粗(**)。
用法：python docs/build_docx.py
依赖：pip install python-docx
"""
from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, RGBColor

SRC = Path(__file__).resolve().parent / "design_doc.md"
OUT = Path(__file__).resolve().parent / "毕业设计_设计与实现.docx"

CODE_FONT = "Courier New"
CODE_SIZE = 9


def add_inline_runs(paragraph, text: str):
    """按 **加粗** 标记拆分并写入 run。"""
    parts = re.split(r"(\*\*.+?\*\*)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            run.bold = True
        else:
            paragraph.add_run(part)


def is_table_sep(line: str) -> bool:
    s = line.strip().strip("|")
    return bool(s) and set(s.replace("|", "").replace(":", "").replace("-", "").replace(" ", "")) == set()


def parse_table(rows: list[str]):
    def split_row(line: str):
        line = line.strip()
        if line.startswith("|"):
            line = line[1:]
        if line.endswith("|"):
            line = line[:-1]
        return [c.strip() for c in line.split("|")]

    header = split_row(rows[0])
    data = [split_row(r) for r in rows[2:]]  # rows[1] 是分隔行
    return header, data


def build():
    md = SRC.read_text(encoding="utf-8").splitlines()
    doc = Document()

    # 基础字体
    style = doc.styles["Normal"]
    style.font.name = "宋体"
    style.font.size = Pt(11)

    i = 0
    n = len(md)
    while i < n:
        line = md[i]
        stripped = line.strip()

        # 代码块
        if stripped.startswith("```"):
            i += 1
            code_lines = []
            while i < n and not md[i].strip().startswith("```"):
                code_lines.append(md[i])
                i += 1
            i += 1  # 跳过结束 ```
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(12)
            for j, cl in enumerate(code_lines):
                run = p.add_run(cl)
                run.font.name = CODE_FONT
                run.font.size = Pt(CODE_SIZE)
                if j != len(code_lines) - 1:
                    run.add_break()
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m:
            level = len(m.group(1))
            h = doc.add_heading(m.group(2), level=level)
            i += 1
            continue

        # 引用
        if stripped.startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(12)
            add_inline_runs(p, stripped.lstrip("> ").strip())
            i += 1
            continue

        # 表格
        if "|" in stripped and i + 1 < n and is_table_sep(md[i + 1]):
            rows = [stripped]
            j = i + 1
            while j < n and "|" in md[j]:
                rows.append(md[j].strip())
                j += 1
            header, data = parse_table(rows)
            table = doc.add_table(rows=1, cols=len(header))
            table.style = "Light Grid Accent 1"
            hdr = table.rows[0].cells
            for k, htext in enumerate(header):
                hdr[k].text = ""
                add_inline_runs(hdr[k].paragraphs[0], htext)
            for row in data:
                cells = table.add_row().cells
                for k, ctext in enumerate(row):
                    cells[k].text = ""
                    add_inline_runs(cells[k].paragraphs[0], ctext)
            i = j
            continue

        # 无序列表
        if re.match(r"^[-*]\s+", stripped):
            p = doc.add_paragraph(style="List Bullet")
            add_inline_runs(p, re.sub(r"^[-*]\s+", "", stripped))
            i += 1
            continue

        # 有序列表
        if re.match(r"^\d+\.\s+", stripped):
            p = doc.add_paragraph(style="List Number")
            add_inline_runs(p, re.sub(r"^\d+\.\s+", "", stripped))
            i += 1
            continue

        # 空行
        if stripped == "":
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        add_inline_runs(p, stripped)
        i += 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"✅ 已生成 Word 文档：{OUT}")


if __name__ == "__main__":
    build()
