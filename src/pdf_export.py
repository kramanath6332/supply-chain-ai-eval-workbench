"""Pure-stdlib multi-page PDF 1.4 generator for conversation decision reports.

Produces clean US Letter (612 x 792 pt) reports with standard Type1 Helvetica
fonts, automatic page breaks, aligned summary tables, cited public sources, and
page footers — zero external PDF dependencies required.
"""

from __future__ import annotations

import re
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

PAGE_WIDTH = 612
PAGE_HEIGHT = 792
MARGIN_X = 54
MARGIN_TOP = 54
MARGIN_BOTTOM = 68
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN_X

_UNICODE_REPLACEMENTS = (
    ("\u2014", "--"),
    ("\u2013", "-"),
    ("\u2022", "*"),
    ("\u00b7", "|"),
    ("\u2018", "'"),
    ("\u2019", "'"),
    ("\u201c", '"'),
    ("\u201d", '"'),
    ("\u2192", "->"),
    ("\u00d7", "x"),
    ("\u2264", "<="),
    ("\u2265", ">="),
    ("\u00a0", " "),
)


def _ascii_clean(text: str) -> str:
    s = str(text or "")
    for src, dst in _UNICODE_REPLACEMENTS:
        s = s.replace(src, dst)
    # Strip markdown bold, italic & inline code markers for cleaner PDF prose
    s = re.sub(r"\*\*([^*\n]+?)\*\*", r"\1", s)
    s = re.sub(r"(?<!\*)\*([^*\n]+?)\*(?!\*)", r"\1", s)
    s = re.sub(r"`([^`\n]+?)`", r"\1", s)
    out = []
    for ch in s:
        code = ord(ch)
        if code in (9, 10, 13) or (32 <= code <= 126):
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def _pdf_escape(text: str) -> str:
    cleaned = _ascii_clean(text).replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return cleaned.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_lines(text: str, width_chars: int = 86) -> List[str]:
    out: List[str] = []
    for raw_line in _ascii_clean(text).replace("\r\n", "\n").split("\n"):
        stripped = raw_line.rstrip()
        if not stripped:
            out.append("")
            continue
        indent = ""
        m = re.match(r"^(\s*(?:[-*]|\d+\.)\s+)", stripped)
        if m:
            indent = " " * min(len(m.group(1)), 4)
        wrapped = textwrap.wrap(
            stripped,
            width=width_chars,
            subsequent_indent=indent,
            break_long_words=True,
            break_on_hyphens=False,
        )
        out.extend(wrapped or [""])
    return out


class _PdfBuilder:
    def __init__(self) -> None:
        self.pages: List[List[str]] = []
        self._ops: List[str] = []
        self.y = PAGE_HEIGHT - MARGIN_TOP
        self._new_page()

    def _new_page(self) -> None:
        if self._ops:
            self.pages.append(self._ops)
        self._ops = []
        self.y = PAGE_HEIGHT - MARGIN_TOP

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < MARGIN_BOTTOM:
            self._new_page()

    def draw_text(
        self,
        text: str,
        x: float = MARGIN_X,
        font: str = "F1",
        size: float = 9.5,
        color: Tuple[float, float, float] = (0.06, 0.09, 0.16),
    ) -> None:
        r, g, b = color
        esc = _pdf_escape(text)
        self._ops.append(
            f"{r:.2f} {g:.2f} {b:.2f} rg BT /{font} {size:.1f} Tf 1 0 0 1 {x:.1f} {self.y:.1f} Tm ({esc}) Tj ET"
        )

    def draw_line(
        self,
        x1: float = MARGIN_X,
        x2: float = PAGE_WIDTH - MARGIN_X,
        width: float = 0.6,
        color: Tuple[float, float, float] = (0.82, 0.85, 0.89),
    ) -> None:
        r, g, b = color
        self._ops.append(
            f"{r:.2f} {g:.2f} {b:.2f} RG {width:.2f} w {x1:.1f} {self.y:.1f} m {x2:.1f} {self.y:.1f} l S"
        )

    def draw_rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        fill_color: Tuple[float, float, float],
    ) -> None:
        r, g, b = fill_color
        self._ops.append(f"{r:.2f} {g:.2f} {b:.2f} rg {x:.1f} {y:.1f} {w:.1f} {h:.1f} re f")

    def finalize_bytes(self) -> bytes:
        if self._ops:
            self.pages.append(self._ops)
            self._ops = []

        total = len(self.pages)
        page_streams: List[str] = []
        for idx, ops in enumerate(self.pages, start=1):
            footer_ops = list(ops)
            footer_y = 36.0
            footer_ops.append(
                f"0.85 0.87 0.90 RG 0.50 w {MARGIN_X:.1f} {footer_y + 12:.1f} m {PAGE_WIDTH - MARGIN_X:.1f} {footer_y + 12:.1f} l S"
            )
            left = _pdf_escape("Supply-Chain AI Workbench  |  Public Data & Verified Model Outputs")
            right = _pdf_escape(f"Page {idx} of {total}")
            footer_ops.append(
                f"0.39 0.45 0.55 rg BT /F1 8.0 Tf 1 0 0 1 {MARGIN_X:.1f} {footer_y:.1f} Tm ({left}) Tj ET"
            )
            footer_ops.append(
                f"0.39 0.45 0.55 rg BT /F1 8.0 Tf 1 0 0 1 {PAGE_WIDTH - MARGIN_X - 52:.1f} {footer_y:.1f} Tm ({right}) Tj ET"
            )
            page_streams.append("\n".join(footer_ops))

        objects: List[bytes] = []

        def add_obj(body: bytes) -> int:
            objects.append(body)
            return len(objects)

        # Reserve font objects
        f1_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
        f2_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

        page_ids: List[int] = []
        pages_placeholder_id = add_obj(b"")

        for stream_txt in page_streams:
            stream_bytes = stream_txt.encode("latin-1", errors="replace")
            content_id = add_obj(
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"\nendstream"
            )
            page_id = add_obj(
                (
                    f"<< /Type /Page /Parent {pages_placeholder_id} 0 R "
                    f"/MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
                    f"/Resources << /Font << /F1 {f1_id} 0 R /F2 {f2_id} 0 R >> >> "
                    f"/Contents {content_id} 0 R >>"
                ).encode("ascii")
            )
            page_ids.append(page_id)

        kids = " ".join(f"{pid} 0 R" for pid in page_ids)
        objects[pages_placeholder_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
        catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_placeholder_id} 0 R >>".encode("ascii"))

        buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: List[int] = [0]
        for obj_num, body in enumerate(objects, start=1):
            offsets.append(len(buf))
            buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
            buf.extend(body)
            buf.extend(b"\nendobj\n")

        xref_pos = len(buf)
        buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
        buf.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        buf.extend(
            (
                f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(buf)


def build_conversation_pdf(
    title: str,
    session_id: str,
    turns: List[Dict[str, Any]],
    generated_utc: Optional[str] = None,
) -> bytes:
    """Render a conversation session into a clean, multi-page PDF 1.4 report."""
    ts = generated_utc or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf = _PdfBuilder()

    # Document Header Banner
    pdf.draw_rect(MARGIN_X, pdf.y - 48, CONTENT_WIDTH, 56, fill_color=(0.06, 0.09, 0.16))
    pdf.y -= 16
    pdf.draw_text(title or "Supply-Chain AI Workbench -- Verified Decision Report", x=MARGIN_X + 14, font="F2", size=13.5, color=(1.0, 1.0, 1.0))
    pdf.y -= 16
    pdf.draw_text(
        f"Session: {session_id or 'web-session'}   |   Generated: {ts}   |   Turns: {len(turns)}",
        x=MARGIN_X + 14,
        font="F1",
        size=8.5,
        color=(0.80, 0.84, 0.90),
    )
    pdf.y -= 12
    pdf.draw_text(
        "Public data: U.S. Census MRTS, BLS PPI/OEWS, USITC HTS Ch. 61/62, UCI #597 (non-proprietary, MIT)",
        x=MARGIN_X + 14,
        font="F1",
        size=7.5,
        color=(0.68, 0.74, 0.82),
    )
    pdf.y -= 28

    for idx, turn in enumerate(turns, start=1):
        role = str(turn.get("role") or "User")
        status_label = str(turn.get("status_label") or "Verified")
        turn_ts = str(turn.get("timestamp") or "")
        prompt = str(turn.get("prompt") or "")
        answer = str(turn.get("answer") or "")
        headers = list(turn.get("table_headers") or [])
        rows = list(turn.get("table_rows") or [])
        sources = list(turn.get("sources") or [])

        pdf.ensure_space(80)
        pdf.draw_rect(MARGIN_X, pdf.y - 16, CONTENT_WIDTH, 22, fill_color=(0.94, 0.95, 0.97))
        pdf.y -= 9
        meta = f"Turn {idx}   |   Role: {role}   |   Status: {status_label}"
        if turn_ts:
            meta += f"   |   {turn_ts}"
        pdf.draw_text(meta, x=MARGIN_X + 8, font="F2", size=8.5, color=(0.15, 0.23, 0.35))
        pdf.y -= 22

        # Question
        pdf.ensure_space(28)
        pdf.draw_text("Question", x=MARGIN_X, font="F2", size=9.0, color=(0.11, 0.31, 0.85))
        pdf.y -= 13
        for line in _wrap_lines(prompt, width_chars=90):
            pdf.ensure_space(13)
            pdf.draw_text(line, x=MARGIN_X + 6, font="F1", size=9.5)
            pdf.y -= 13
        pdf.y -= 6

        # Verified Response
        pdf.ensure_space(28)
        pdf.draw_text("Verified Response", x=MARGIN_X, font="F2", size=9.0, color=(0.02, 0.49, 0.34))
        pdf.y -= 13
        for line in _wrap_lines(answer, width_chars=90):
            pdf.ensure_space(13)
            if line:
                pdf.draw_text(line, x=MARGIN_X + 6, font="F1", size=9.2)
            pdf.y -= 12.5
        pdf.y -= 4

        # Optional Summary Table
        if headers and rows:
            pdf.ensure_space(36 + min(len(rows), 4) * 14)
            pdf.draw_text("Summary Table", x=MARGIN_X, font="F2", size=8.8, color=(0.15, 0.23, 0.35))
            pdf.y -= 14
            ncols = len(headers)
            col_w = CONTENT_WIDTH / max(ncols, 1)
            pdf.draw_rect(MARGIN_X, pdf.y - 10, CONTENT_WIDTH, 16, fill_color=(0.93, 0.96, 1.0))
            pdf.y -= 6
            for ci, h in enumerate(headers):
                max_ch = max(10, int(col_w / 5.2))
                pdf.draw_text(str(h)[:max_ch], x=MARGIN_X + ci * col_w + 4, font="F2", size=7.8, color=(0.10, 0.17, 0.30))
            pdf.y -= 13
            for r_idx, row in enumerate(rows[:20]):
                pdf.ensure_space(15)
                if r_idx % 2 == 1:
                    pdf.draw_rect(MARGIN_X, pdf.y - 4, CONTENT_WIDTH, 13, fill_color=(0.97, 0.98, 0.99))
                for ci in range(ncols):
                    cell = str(row[ci]) if ci < len(row) else ""
                    max_ch = max(10, int(col_w / 4.8))
                    pdf.draw_text(cell[:max_ch], x=MARGIN_X + ci * col_w + 4, font="F1", size=7.8, color=(0.15, 0.20, 0.28))
                pdf.y -= 13
            pdf.y -= 6

        # Optional Cited Sources
        if sources:
            pdf.ensure_space(28)
            pdf.draw_text("Cited Public Sources", x=MARGIN_X, font="F2", size=8.8, color=(0.15, 0.23, 0.35))
            pdf.y -= 13
            for src in sources[:8]:
                if isinstance(src, dict):
                    label = str(src.get("label") or src.get("title") or "Source")
                    s_url = str(src.get("url") or "")
                    txt = f"* {label}" + (f" -- {s_url}" if s_url else "")
                else:
                    txt = f"* {src}"
                for line in _wrap_lines(txt, width_chars=94):
                    pdf.ensure_space(12)
                    pdf.draw_text(line, x=MARGIN_X + 6, font="F1", size=8.0, color=(0.25, 0.35, 0.50))
                    pdf.y -= 11
            pdf.y -= 4

        pdf.y -= 4
        pdf.draw_line()
        pdf.y -= 14

    return pdf.finalize_bytes()
