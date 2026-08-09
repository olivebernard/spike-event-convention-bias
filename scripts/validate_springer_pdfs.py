"""Semantic and font QA for the canonical Springer manuscript package."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pypdf import PdfReader

EXPECTED_AUTHOR = "G. Blake Pierpoint; Olivier Bernard; Yichen Liu"
EXPECTED_TITLES = {
    "sn-manuscript": (
        "Event conventions and finite sampling shape spike-time measurements "
        "in fixed neuronal trajectories"
    ),
    "online-resource": (
        "Online Resource 1: Event conventions and finite sampling shape "
        "spike-time measurements in fixed neuronal trajectories"
    ),
}
ALLOWED_FIGURE_WIDTHS_MM = (84.0, 174.0)


class PdfQaError(RuntimeError):
    """Raised when a Springer PDF fails a semantic or font invariant."""


@dataclass(frozen=True)
class FontRecord:
    base_font: str
    subtype: str
    embedded: bool


def _sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _resolve(value: Any) -> Any:
    return value.get_object() if hasattr(value, "get_object") else value


def _font_descriptor(font: Any) -> Any | None:
    font = _resolve(font)
    if str(font.get("/Subtype", "")) == "/Type0":
        descendants = _resolve(font.get("/DescendantFonts", []))
        if not descendants:
            return None
        return _resolve(_resolve(descendants[0]).get("/FontDescriptor"))
    descriptor = font.get("/FontDescriptor")
    return None if descriptor is None else _resolve(descriptor)


def _font_record(font: Any) -> FontRecord:
    font = _resolve(font)
    subtype = str(font.get("/Subtype", ""))
    base_font = str(font.get("/BaseFont", font.get("/Name", "unknown")))
    descriptor = _font_descriptor(font)
    embedded = subtype == "/Type3" or bool(
        descriptor
        and any(key in descriptor for key in ("/FontFile", "/FontFile2", "/FontFile3"))
    )
    return FontRecord(base_font=base_font, subtype=subtype, embedded=embedded)


def _collect_fonts(resources: Any, records: dict[tuple[str, str], FontRecord]) -> None:
    resources = _resolve(resources)
    if not resources:
        return
    fonts = _resolve(resources.get("/Font", {}))
    for font in fonts.values():
        record = _font_record(font)
        records[(record.base_font, record.subtype)] = record
    xobjects = _resolve(resources.get("/XObject", {}))
    for xobject in xobjects.values():
        resolved = _resolve(xobject)
        if str(resolved.get("/Subtype", "")) == "/Form":
            _collect_fonts(resolved.get("/Resources"), records)


def _inspect_pdf(path: Path, *, forbid_type3: bool = False) -> dict[str, Any]:
    reader = PdfReader(path)
    fonts: dict[tuple[str, str], FontRecord] = {}
    text_pages: list[str] = []
    for page in reader.pages:
        text_pages.append((page.extract_text() or "").replace("\r\n", "\n"))
        _collect_fonts(page.get("/Resources"), fonts)
    ordered_fonts = sorted(fonts.values(), key=lambda item: (item.base_font, item.subtype))
    type3 = [item.base_font for item in ordered_fonts if item.subtype == "/Type3"]
    unembedded = [item.base_font for item in ordered_fonts if not item.embedded]
    if forbid_type3 and type3:
        raise PdfQaError(f"{path.name} contains Type 3 fonts: {type3}")
    if unembedded:
        raise PdfQaError(f"{path.name} contains unembedded fonts: {unembedded}")
    text = "\n\f\n".join(text_pages)
    metadata = reader.metadata or {}
    return {
        "file": path.name,
        "pages": len(reader.pages),
        "text_sha256": _sha256(text.encode("utf-8")),
        "title": str(metadata.get("/Title", "")),
        "author": str(metadata.get("/Author", "")),
        "fonts": [
            {
                "base_font": item.base_font,
                "subtype": item.subtype,
                "embedded": item.embedded,
            }
            for item in ordered_fonts
        ],
        "type3_fonts": type3,
    }


def _figure_width_mm(path: Path) -> float:
    page = PdfReader(path).pages[0]
    return float(page.mediabox.width) * 25.4 / 72.0


def validate(
    first_dir: Path,
    second_dir: Path,
    documents: tuple[str, ...],
    figures: tuple[Path, ...],
) -> dict[str, Any]:
    document_reports: dict[str, Any] = {}
    for stem in documents:
        first = _inspect_pdf(first_dir / f"{stem}.pdf")
        second = _inspect_pdf(second_dir / f"{stem}.pdf")
        if first["text_sha256"] != second["text_sha256"]:
            raise PdfQaError(f"extracted text differs between repeat builds for {stem}")
        expected_title = EXPECTED_TITLES.get(stem)
        if expected_title and first["title"] != expected_title:
            raise PdfQaError(
                f"unexpected PDF title for {stem}: {first['title']!r}"
            )
        if first["author"] != EXPECTED_AUTHOR:
            raise PdfQaError(f"unexpected PDF author for {stem}: {first['author']!r}")
        document_reports[stem] = {
            "pages": first["pages"],
            "text_sha256": first["text_sha256"],
            "repeat_text_identical": True,
            "title": first["title"],
            "author": first["author"],
            "fonts": first["fonts"],
        }

    figure_reports: dict[str, Any] = {}
    for path in figures:
        report = _inspect_pdf(path, forbid_type3=True)
        width_mm = _figure_width_mm(path)
        if min(abs(width_mm - allowed) for allowed in ALLOWED_FIGURE_WIDTHS_MM) > 0.25:
            raise PdfQaError(
                f"{path.name} width {width_mm:.3f} mm is not 84 or 174 mm"
            )
        font_names = {item["base_font"].lower() for item in report["fonts"]}
        if not any("arial" in name for name in font_names):
            raise PdfQaError(f"{path.name} does not contain an embedded Arial font")
        figure_reports[path.name] = {
            "width_mm": round(width_mm, 3),
            "fonts": report["fonts"],
        }

    return {
        "schema_version": 1,
        "status": "PASS",
        "documents": document_reports,
        "figures": figure_reports,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-dir", type=Path, required=True)
    parser.add_argument("--second-dir", type=Path, required=True)
    parser.add_argument("--document", action="append", default=[])
    parser.add_argument("--figure", action="append", type=Path, default=[])
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args(argv)
    documents = tuple(args.document or ("sn-manuscript", "online-resource"))
    report = validate(
        args.first_dir.resolve(),
        args.second_dir.resolve(),
        documents,
        tuple(path.resolve() for path in args.figure),
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
