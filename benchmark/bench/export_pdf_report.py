"""Generate BENCHMARK_INPUT_OUTPUT_REPORT.pdf from summary.json and benchmark_latest.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

BENCH_DIR = Path(__file__).resolve().parents[1]
SUMMARY_PATH = BENCH_DIR / "results" / "summary.json"
CSV_PATH = BENCH_DIR / "results" / "benchmark_latest.csv"
BENCH_JSONL = BENCH_DIR / "data" / "benchmark_50.jsonl"
PDF_OUT = BENCH_DIR / "results" / "BENCHMARK_INPUT_OUTPUT_REPORT.pdf"
PDF_ALL_OUT = BENCH_DIR / "results" / "BENCHMARK_ALL_300_INPUT_OUTPUT_REPORT.pdf"
SYSTEM_ORDER = (
    "neuroroute",
    "no_verifier",
    "no_escalation",
    "always_large_with_pipeline",
    "always_large",
    "always_small",
)


def _register_fonts() -> tuple[str, str]:
    regular = Path(r"C:\Windows\Fonts\segoeui.ttf")
    bold = Path(r"C:\Windows\Fonts\segoeuib.ttf")
    if regular.exists() and bold.exists():
        pdfmetrics.registerFont(TTFont("AppSans", str(regular)))
        pdfmetrics.registerFont(TTFont("AppSans-Bold", str(bold)))
        pdfmetrics.registerFontFamily("AppSans", normal="AppSans", bold="AppSans-Bold")
        return "AppSans", "AppSans-Bold"
    return "Helvetica", "Helvetica-Bold"


def _clean_text(text: str) -> str:
    replacements = {
        "\u202f": " ",
        "\u00a0": " ",
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
        "\u00b7": "|",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_pdf() -> Path:
    font_reg, font_bold = _register_fonts()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    refs = {
        row["id"]: row.get("reference", "")
        for row in (
            json.loads(line)
            for line in BENCH_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    with CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("system") == "neuroroute"]

    doc = SimpleDocTemplate(
        str(PDF_OUT),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleClean", parent=styles["Title"], fontName=font_bold, fontSize=18, leading=22)
    normal_style = ParagraphStyle("NormalClean", parent=styles["Normal"], fontName=font_reg, fontSize=9.5, leading=13)
    body = ParagraphStyle("BodySmall", parent=styles["Normal"], fontName=font_reg, fontSize=8.5, leading=11.5)
    mono = ParagraphStyle("MonoSmall", parent=styles["Normal"], fontName=font_reg, fontSize=8.5, leading=11, textColor=colors.HexColor("#334155"))
    h2 = ParagraphStyle("H2Clean", parent=styles["Heading2"], fontName=font_bold, spaceBefore=12, spaceAfter=6)

    story = [
        Paragraph("NeuroRoute - 50-Query Benchmark Input & Output Report", title_style),
        Paragraph(
            f"Generated from latest live benchmark run (total_queries={summary.get('total_queries', 50)}).",
            normal_style,
        ),
        Spacer(1, 12),
        Paragraph("1. System Summary", h2),
    ]

    sys_data = [["System", "Accuracy", "Errors", "Total Cost (USD)", "p50 (ms)", "p95 (ms)"]]
    for name in (
        "neuroroute",
        "no_verifier",
        "no_escalation",
        "always_large_with_pipeline",
        "always_large",
        "always_small",
    ):
        m = (summary.get("systems") or {}).get(name)
        if not m:
            continue
        sys_data.append(
            [
                name,
                f"{m['accuracy'] * 100:.1f}%",
                str(m["errors"]),
                f"${m['total_cost_usd']:.6f}",
                f"{m['p50_latency_ms']:.0f}",
                f"{m['p95_latency_ms']:.0f}",
            ]
        )

    sys_table = Table(sys_data, repeatRows=1)
    sys_table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), font_bold),
                ("FONTNAME", (0, 1), (-1, -1), font_reg),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#101319")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ]
        )
    )
    story.extend([sys_table, Spacer(1, 14), Paragraph("2. All 50 Test Cases (NeuroRoute Input & Output)", h2)])

    for r in rows:
        qid = _clean_text(r.get("id", ""))
        cat = _clean_text(r.get("category", ""))
        passed = r.get("correct") == "1"
        status_txt = "PASS" if passed else "MISS"
        color = "#15803D" if passed else "#B91C1C"
        header = (
            f"<b>#{escape(qid)}</b> [{escape(cat)}] | "
            f"<font color='{color}'><b>{status_txt}</b></font> | "
            f"Path {escape(_clean_text(r.get('path_taken', '')))} | "
            f"{escape(_clean_text(r.get('model', '')))} | "
            f"{float(r.get('latency_ms') or 0):.0f} ms | "
            f"${float(r.get('cost_usd') or 0):.6f}"
        )
        story.append(Paragraph(header, body))
        story.append(Paragraph(f"<b>Input:</b> {escape(_clean_text(r.get('query', '')))}", body))
        story.append(Paragraph(f"<b>Expected Ref:</b> {escape(_clean_text(str(refs.get(qid, ''))))}", mono))
        ans = _clean_text((r.get("answer") or "").strip())
        if len(ans) > 650:
            ans = ans[:650] + " ... [truncated]"
        story.append(Paragraph(f"<b>Output:</b> {escape(ans)}", body))
        story.append(Spacer(1, 8))

    doc.build(story)
    return PDF_OUT


def generate_all_300_pdf() -> Path:
    font_reg, font_bold = _register_fonts()
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    bench_items = [
        json.loads(line)
        for line in BENCH_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    grouped: dict[str, dict[str, dict[str, str]]] = {}
    with CSV_PATH.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            qid = r.get("id", "")
            sys_name = r.get("system", "")
            grouped.setdefault(qid, {})[sys_name] = r

    doc = SimpleDocTemplate(
        str(PDF_ALL_OUT),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleAll", parent=styles["Title"], fontName=font_bold, fontSize=18, leading=22)
    normal_style = ParagraphStyle("NormalAll", parent=styles["Normal"], fontName=font_reg, fontSize=9.5, leading=13)
    body = ParagraphStyle("BodyAll", parent=styles["Normal"], fontName=font_reg, fontSize=8.2, leading=11)
    mono = ParagraphStyle("MonoAll", parent=styles["Normal"], fontName=font_reg, fontSize=8.2, leading=10.5, textColor=colors.HexColor("#334155"))
    h2 = ParagraphStyle("H2All", parent=styles["Heading2"], fontName=font_bold, spaceBefore=12, spaceAfter=6)

    story = [
        Paragraph("NeuroRoute - Full 50x6 (300 Runs) Benchmark Input & Output Report", title_style),
        Paragraph(
            f"All 6 systems across all {summary.get('total_queries', 50)} queries from benchmark_latest.csv.",
            normal_style,
        ),
        Spacer(1, 10),
    ]

    for item in bench_items:
        qid = _clean_text(str(item.get("id", "")))
        cat = _clean_text(str(item.get("category", "")))
        query = _clean_text(str(item.get("query", "")))
        ref = _clean_text(str(item.get("reference", "")))
        story.append(Paragraph(f"#{escape(qid)} [{escape(cat)}] - {escape(query)}", h2))
        story.append(Paragraph(f"<b>Expected Ref:</b> {escape(ref)}", mono))

        by_sys = grouped.get(qid, {})
        for sys_name in SYSTEM_ORDER:
            r = by_sys.get(sys_name)
            if not r:
                continue
            passed = r.get("correct") == "1"
            status_txt = "PASS" if passed else "MISS"
            color = "#15803D" if passed else "#B91C1C"
            ans = _clean_text((r.get("answer") or "").strip())
            if len(ans) > 350:
                ans = ans[:350] + " ... [truncated]"
            line = (
                f"<b>{escape(sys_name)}</b> | "
                f"<font color='{color}'><b>{status_txt}</b></font> | "
                f"Path {escape(_clean_text(r.get('path_taken', '')))} | "
                f"{escape(_clean_text(r.get('model', '')))} | "
                f"{float(r.get('latency_ms') or 0):.0f} ms | "
                f"${float(r.get('cost_usd') or 0):.6f}<br/>"
                f"<i>Output:</i> {escape(ans)}"
            )
            story.append(Paragraph(line, body))
        story.append(Spacer(1, 8))

    doc.build(story)
    return PDF_ALL_OUT


if __name__ == "__main__":
    out = generate_pdf()
    print(f"Generated: {out} ({out.stat().st_size} bytes)")
    out_all = generate_all_300_pdf()
    print(f"Generated: {out_all} ({out_all.stat().st_size} bytes)")
