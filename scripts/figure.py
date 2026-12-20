"""Render one cell for every Russian answer with reasoning disabled."""

import argparse
import json
import xml.etree.ElementTree as ET
from html import escape
from pathlib import Path

if __package__:
    from .measurements import PROFILES, SIZES, checked
else:
    from measurements import PROFILES, SIZES, checked

DOCS = Path(__file__).resolve().parents[1] / "docs"
LABELS = {
    "stock": ("ScriptGuard", "stock"),
    "combined": ("dgscriptguard", "with ScriptGuard"),
    "standalone": ("dgscriptguard", "standalone"),
}
INK = "#143043"
MUTED = "#496174"
LINE = "#d6e0e5"
CORAL = "#b93e25"
MINT = "#a8dbd2"


def render(data):
    profiles = checked(data)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="376" '
        'viewBox="0 0 1200 376" role="img" aria-labelledby="title description">',
        '<title id="title">CJK in Russian answers with ScriptGuard and dgscriptguard</title>',
        '<desc id="description">Eight topics per input size. A dot marks CJK in the visible '
        "answer. A dark underline marks a reply that did not stop normally.</desc>",
        '<rect width="1200" height="376" rx="14" fill="#ffffff"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def rect(x, y, w, h, fill, r=0):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>')

    def label(x, y, text, n=20, color=INK, bold=True, anchor="start"):
        weight = 700 if bold else 400
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{n}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}">{escape(text)}</text>'
        )

    def cell(x, y, has_cjk, stopped):
        rect(x, y, 21, 21, CORAL if has_cjk else MINT, 4)
        if has_cjk:
            svg.append(f'<circle cx="{x + 10.5}" cy="{y + 10.5}" r="3.5" fill="#ffffff"/>')
        if not stopped:
            rect(x, y + 25, 21, 4, INK, 1)

    label(30, 46, "Qwen4   /   Russian answers", 27)
    label(1168, 45, "Reasoning off    ·    4,096 token limit", 21, MUTED, False, "end")
    label(31, 96, "Configuration", 19, MUTED)
    for i, size in enumerate(SIZES):
        label(370 + i * 232, 96, f"{size}K", 20, MUTED, True, "middle")
    label(1018, 96, "With CJK", 19, MUTED, True, "middle")
    label(1130, 96, "Stopped", 19, MUTED, True, "middle")
    rect(30, 111, 1140, 2, LINE)
    for i, name in enumerate(PROFILES):
        y = 131 + 60 * i
        rows = [r for r in profiles[name]["natural"] if r["default"] == 0]
        product, mode = LABELS[name]
        label(31, y + 12, product, 22)
        label(31, y + 34, mode, 18, MUTED, False)
        for r in rows:
            x = 272 + 232 * SIZES.index(r["size_k"]) + 25 * r["run"]
            cell(x, y, r["cjk"], r["stopped"])
        for x, key in ((1018, "cjk"), (1130, "stopped")):
            n = sum(bool(r[key]) for r in rows)
            label(x, y + 19, f"{n}/{len(rows)}", 23, INK, True, "middle")
    rect(30, 302, 1140, 2, LINE)
    cell(31, 326, True, True)
    label(65, 344, "Visible CJK", 19, INK, False)
    cell(266, 326, False, True)
    label(300, 344, "No visible CJK", 19, INK, False)
    cell(542, 326, False, False)
    label(576, 344, "No normal stop", 19, INK, False)
    label(1167, 344, "1 cell = 1 answer", 19, MUTED, False, "end")
    svg.extend(["</g>", "</svg>", ""])
    payload = "\n".join(svg).encode("utf-8")
    ET.fromstring(payload)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    payload = render(json.loads((DOCS / "measurements.json").read_bytes()))
    path = DOCS / "russian-answers.svg"
    if args.check:
        if path.read_bytes() != payload:
            raise ValueError("Chart does not match the measurements")
        print("Verified Russian answer chart")
    else:
        path.write_bytes(payload)


if __name__ == "__main__":
    main()
