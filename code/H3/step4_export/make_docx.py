"""H3 step 4: render the writeup to the two .docx files the group uses.

H1 ships `h1_writeup_text_only.docx` and `h1_writeup_with_images.docx`. That
pairing mirrors the submission requirement: the graded PDF carries the figures,
and a second identical PDF with the images stripped proves the six-page limit
was met without them. H3 produces the same pair from the same markdown source,
so the two can never drift apart.

In the images version, each figure is placed directly after the paragraph that
discusses it and is followed by a numbered caption, matching H1's layout.

Run with the project venv, which has python-docx:
    .venv/bin/python code/H3/step4_export/make_docx.py
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_LINE_SPACING
from docx.shared import Cm, Inches, Pt

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "h3_writeup.md"
FIGDIR = ROOT / "figures" / "H3"

# figure -> (file, caption, the paragraph opener it follows)
FIGURES = [
    ("h3_fig1_conditioned_win_rate.png",
     "Figure 1. White win rate against opening clock use, conditioned on speed class and rating "
     "band. Even-rated games, holdout half.",
     "**The clock predicts where the moves do not.**"),
    ("h3_fig2_channel_decomposition.png",
     "Figure 2. Competing-risks decomposition: board outcomes in blues, flag outcomes in oranges. "
     "Termination is part of the outcome, never a conditioning variable.",
     "**The reason is not the one we expected.**"),
    ("h3_fig3_clock_vs_moves.png",
     "Figure 3. The opening clock against H1's opening moves, on the same axes.",
     "**The reason is not the one we expected.**"),
    ("h3_fig4_increment_experiment.png",
     "Figure 4. The increment comparison band by band, after propensity-score matching.",
     "**A prediction that could have failed.**"),
]

INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)")


def add_runs(par, text: str) -> None:
    """Render **bold**, `code` and *italic* as runs."""
    for piece in INLINE.split(text):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**"):
            par.add_run(piece[2:-2]).bold = True
        elif piece.startswith("`") and piece.endswith("`"):
            r = par.add_run(piece[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9)
        elif piece.startswith("*") and piece.endswith("*"):
            par.add_run(piece[1:-1]).italic = True
        else:
            par.add_run(piece)


# Word's "Narrow" preset: 1.27 cm on every side. Set here rather than applied by
# hand in Word, so a regenerated file never reverts to the 2.54 cm default. The
# six-page limit is on the whole group document, so the margins have to match
# across all three sections -- H1 and H2 should use the same preset.
NARROW_MARGIN_CM = 1.27


def _tighten(doc) -> None:
    """Strip the Word template's generous default spacing.

    python-docx starts from Word's default template, which puts 10.08 pt after
    every paragraph and sets line spacing to 1.08. On a section this size that
    alone costs the better part of a page, so the layout is set explicitly here
    rather than left to the template. Body text stays at 11 pt, which is normal
    for a report; the saving comes from spacing, not from shrinking the type.
    """
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    pf = normal.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(4)
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE

    for name, before, after, size in [
        ("Title", 0, 4, 18), ("Heading 1", 8, 3, 13), ("Heading 2", 6, 2, 11.5)
    ]:
        try:
            st = doc.styles[name]
        except KeyError:
            continue
        st.font.size = Pt(size)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE


def build(with_images: bool, out: Path) -> None:
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(NARROW_MARGIN_CM)
        section.bottom_margin = Cm(NARROW_MARGIN_CM)
        section.left_margin = Cm(NARROW_MARGIN_CM)
        section.right_margin = Cm(NARROW_MARGIN_CM)
    _tighten(doc)
    text = SRC.read_text(encoding="utf-8")

    # Collapse hard-wrapped lines into paragraphs; drop the internal draft note.
    blocks, buf = [], []
    for line in text.splitlines():
        if not line.strip():
            if buf:
                blocks.append(" ".join(buf)); buf = []
            continue
        if line.startswith("#"):
            if buf:
                blocks.append(" ".join(buf)); buf = []
            blocks.append(line)
        else:
            buf.append(line.strip())
    if buf:
        blocks.append(" ".join(buf))

    # Drop the internal draft note, which is hard-wrapped across several lines
    # and so must be filtered after the blocks are assembled, not before.
    blocks = [b for b in blocks if not b.lstrip().startswith("*Draft section")]

    placed = set()
    for b in blocks:
        if b.startswith("### "):
            doc.add_heading(b[4:], level=2)
        elif b.startswith("## "):
            doc.add_heading(b[3:], level=1)
        elif b.startswith("# "):
            doc.add_heading(b[2:], level=0)
        else:
            add_runs(doc.add_paragraph(), b)
            if with_images:
                for i, (fn, cap, anchor) in enumerate(FIGURES):
                    if i in placed or not b.startswith(anchor):
                        continue
                    p = FIGDIR / fn
                    if p.exists():
                        doc.add_picture(str(p), width=Inches(7.2))
                        c = doc.add_paragraph()
                        r = c.add_run(cap); r.italic = True; r.font.size = Pt(8.5)
                        placed.add(i)
    if with_images and len(placed) != len(FIGURES):
        missing = [FIGURES[i][0] for i in range(len(FIGURES)) if i not in placed]
        raise SystemExit(
            "Figure anchors no longer match the writeup text, so these would have been "
            f"dropped silently: {missing}. Update the anchors in FIGURES.")
    doc.save(out)
    n_img = len(placed) if with_images else 0
    words = sum(len(p.text.split()) for p in doc.paragraphs)
    print(f"  wrote {out.name:34s} paragraphs={len(doc.paragraphs):3d}  "
          f"images={n_img}  words={words}")


if __name__ == "__main__":
    if not SRC.exists():
        sys.exit(f"cannot find {SRC}")
    build(False, ROOT / "h3_writeup_text_only.docx")
    build(True, ROOT / "h3_writeup_with_images.docx")
