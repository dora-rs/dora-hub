"""Draw the first checked scan using only the Python standard library."""

import csv
import json
import sys
from pathlib import Path


def draw(folder):
    metrics = json.loads((folder / "dataflow-metrics.json").read_text())
    first = next(item for item in metrics if item["seq"] == 0)
    with (folder / "rotation.csv").open() as stream:
        rows = [list(map(float, row)) for row in csv.reader(stream)]
    if len(rows) != first["n"] or not (folder / "dataflow.yml.ok").is_file():
        raise ValueError("incomplete dataflow")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="670">',
        '<rect width="100%" height="100%" fill="#f5f8fa"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#173550">',
        '<text x="56" y="43" font-size="26" font-weight="bold">Rotation compensation · synthetic corner</text>',
        '<text x="56" y="76" font-size="17">+90°/s about Z   ·   100 ms scan   ·   200 Hz IMU   ·   XY at scan start</text>',
        '<path d="M887 67h52" stroke="#233d60" stroke-width="8" stroke-dasharray="10 6"/>',
        '<text x="949" y="73" font-size="17">Ground truth</text>',
    ]
    for x0, color, label, index in [
        (90, "#d44b16", "Before", 2),
        (680, "#008772", "After", 4),
    ]:
        rmse = first["rmse_" + label.lower()]
        svg.extend([
            f'<circle cx="{x0+6}" cy="115" r="6" fill="{color}"/>',
            f'<text x="{x0+23}" y="121" font-size="18" font-weight="bold">{label}   ·   RMSE {rmse:.5g} m</text>',
            f'<rect x="{x0}" y="148" width="448" height="448" fill="white"/>',
            f'<text x="{x0+201}" y="652" font-size="17">X (m)</text>',
            f'<text transform="translate({x0-51},395) rotate(-90)" font-size="17">Y (m)</text>',
        ])
        for tick in range(2, 19, 2):
            x = x0 + (tick - 2) * 28
            y = 596 - (tick - 2) * 28
            svg.extend([
                f'<path d="M{x} 148v448 M{x0} {y}h448" stroke="#d4e2ec"/>',
                f'<text x="{x}" y="619" font-size="14" text-anchor="middle">{tick}</text>',
                f'<text x="{x0-10}" y="{y+5}" font-size="14" text-anchor="end">{tick}</text>',
            ])
        for field in (0, index):
            style = ('stroke="#233d60" stroke-width="8" stroke-dasharray="10 6"'
                     if not field else f'stroke="{color}" stroke-width="3"')
            for wall in (0, 1):
                points = " ".join(
                    f"{x0+(r[field]-2)*28:.3f},{596-(r[field+1]-2)*28:.3f}"
                    for r in rows[wall::2]
                )
                svg.append(f'<polyline points="{points}" fill="none" {style}/>')
    svg.append("</g></svg>")
    (folder / "rotation.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
