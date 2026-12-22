#!/usr/bin/env python3
"""Generate a self-contained HTML progression & dataset-readiness report from runs/history.jsonl.

Uses theme CSS variables so it renders cleanly both standalone in a browser and
embedded inside T3 Code (html_preview / html_render).

Usage:
    uv run python plot_progress.py
"""
import argparse
from collections import Counter
import html
import json
import os
import sys

from dataset_utils import CLASSES, TARGETS, load_manifest

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TRAINING_DIR, "data")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.csv")
RUNS_DIR = os.path.join(TRAINING_DIR, "runs")
HISTORY_PATH = os.path.join(RUNS_DIR, "history.jsonl")
DEFAULT_OUT = os.path.join(RUNS_DIR, "progress.html")


def load_history(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_progression_svg(runs):
    width, height = 680, 230
    pad_l, pad_r, pad_t, pad_b = 48, 52, 24, 44
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    n = len(runs)
    max_imgs = max((r["n_train"] + r["n_val"] for r in runs), default=100)
    max_imgs_axis = max(500, ((max_imgs // 100) + 1) * 100)

    def x_for(i):
        if n == 1:
            return pad_l + plot_w / 2
        step = plot_w / max(1, n)
        return pad_l + step * (i + 0.5)

    def y_pct(pct):
        # Zoom y-axis to [50%, 100%] unless any score is below 55%
        lo = 0.0 if any((r.get("macro_f1", 1.0) * 100 < 55) for r in runs) else 50.0
        clamped = max(lo, min(100.0, pct))
        return pad_t + plot_h * (1.0 - (clamped - lo) / (100.0 - lo))

    def y_imgs(count):
        return pad_t + plot_h * (1.0 - min(count, max_imgs_axis) / max_imgs_axis)

    lo_pct = 0.0 if any((r.get("macro_f1", 1.0) * 100 < 55) for r in runs) else 50.0
    ticks = [lo_pct, lo_pct + (100 - lo_pct) * 0.5, 100.0]

    parts = [f'<svg viewBox="0 0 {width} {height}" style="width:100%;height:{height}px;display:block" role="img" aria-label="Training progression">']
    for t in ticks:
        y = y_pct(t)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{width - pad_r}" y2="{y:.1f}" stroke="var(--border)" stroke-dasharray="3,3"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" fill="var(--muted-foreground)" font-size="11">{t:.0f}%</text>')

    # Right axis labels (dataset size)
    for frac in (0.0, 0.5, 1.0):
        val = int(max_imgs_axis * frac)
        y = y_imgs(val)
        parts.append(f'<text x="{width - pad_r + 8}" y="{y + 4:.1f}" text-anchor="start" fill="var(--muted-foreground)" font-size="11">{val}</text>')

    bar_w = min(56, plot_w / max(2, n * 2.2))
    acc_pts, f1_pts, night_pts = [], [], []

    for i, r in enumerate(runs):
        cx = x_for(i)
        total_imgs = r["n_train"] + r["n_val"]
        by = y_imgs(total_imgs)
        bh = pad_t + plot_h - by
        parts.append(
            f'<rect x="{cx - bar_w/2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
            f'rx="4" fill="var(--chart-3)" opacity="0.28"/>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{by - 5:.1f}" text-anchor="middle" fill="var(--muted-foreground)" font-size="10">{total_imgs} imgs</text>'
        )

        acc = r["accuracy"] * 100
        f1 = r["macro_f1"] * 100
        acc_pts.append((cx, y_pct(acc), acc))
        f1_pts.append((cx, y_pct(f1), f1))
        if r.get("night_neither_acc") is not None:
            ne = r["night_neither_acc"] * 100
            night_pts.append((cx, y_pct(ne), ne))

        label = r.get("note") or f"Run {i + 1}"
        if len(label) > 20:
            label = label[:19] + "…"
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 22}" text-anchor="middle" fill="var(--foreground)" font-size="11" font-weight="600">Run {i + 1}</text>'
        )
        parts.append(
            f'<text x="{cx:.1f}" y="{height - 8}" text-anchor="middle" fill="var(--muted-foreground)" font-size="10">{html.escape(label)}</text>'
        )

    def draw_series(pts, color, dash="", offset_y=-9):
        if len(pts) >= 2:
            d = " ".join(f"{'M' if j == 0 else 'L'} {x:.1f} {y:.1f}" for j, (x, y, _) in enumerate(pts))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.5"{da}/>')
        for x, y, val in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="var(--card)" stroke-width="1.5"/>')
            parts.append(f'<text x="{x:.1f}" y="{y + offset_y:.1f}" text-anchor="middle" fill="{color}" font-size="11" font-weight="700">{val:.1f}%</text>')

    draw_series(acc_pts, "var(--chart-1)", offset_y=-10)
    draw_series(f1_pts, "var(--chart-2)", dash="5,3", offset_y=16)
    if night_pts:
        draw_series(night_pts, "var(--chart-4)", offset_y=-10)

    parts.append("</svg>")
    return "\n".join(parts)


def build_html(runs, manifest_rows):
    counts = Counter()
    days_by_bucket = {}
    unlabeled_night = 0
    for r in manifest_rows:
        lbl = r.get("label") or "unlabeled"
        lighting = r.get("lighting") or "day"
        if lbl in CLASSES:
            key = (lbl, lighting)
            counts[key] += 1
            days_by_bucket.setdefault(key, set()).add(r.get("date", ""))
        elif lighting == "night" and lbl == "unlabeled":
            unlabeled_night += 1

    latest = runs[-1] if runs else None
    first = runs[0] if runs else None
    delta_f1 = ((latest["macro_f1"] - first["macro_f1"]) * 100) if latest and first and len(runs) > 1 else None
    delta_str = f"+{delta_f1:.1f} pts vs Run 1" if delta_f1 is not None and delta_f1 >= 0 else (f"{delta_f1:.1f} pts vs Run 1" if delta_f1 is not None else "Baseline")

    bucket_rows_html = []
    for (lbl, lighting), (min_t, prod_t) in TARGETS.items():
        n = counts[(lbl, lighting)]
        d = len(days_by_bucket.get((lbl, lighting), set()))
        pct = min(100.0, (n / prod_t) * 100.0)
        if n >= prod_t:
            badge_cls, status = "badge-ok", "STRONG"
            bar_color = "var(--success)"
        elif n >= min_t:
            badge_cls, status = "badge-warn", "VIABLE"
            bar_color = "var(--warning)"
        else:
            badge_cls, status = "badge-need", "NEED DATA"
            bar_color = "var(--chart-1)"
        extra = f" (+{unlabeled_night} unlabeled synced)" if lbl == "neither" and lighting == "night" and unlabeled_night else ""
        bucket_rows_html.append(f"""
        <div class="bucket-row">
          <div class="bucket-head">
            <span><strong>{lbl}</strong> <span class="muted">({lighting})</span>{extra}</span>
            <span><span class="mono">{n} / {prod_t}</span> <span class="muted">({d} days)</span> <span class="badge {badge_cls}">{status}</span></span>
          </div>
          <div class="track"><div class="fill" style="width:{pct:.1f}%;background:{bar_color}"></div></div>
        </div>""")

    table_rows = []
    for idx, r in enumerate(runs, 1):
        day_s = f"{r['day_accuracy']*100:.1f}%" if r.get("day_accuracy") is not None else "—"
        night_s = f"{r['night_accuracy']*100:.1f}%" if r.get("night_accuracy") is not None else "—"
        empty_s = f"{r['night_neither_acc']*100:.1f}%" if r.get("night_neither_acc") is not None else "—"
        table_rows.append(
            f"<tr><td class='mono'>Run {idx}</td><td>{html.escape(r.get('note') or r['run_id'])}</td>"
            f"<td class='mono'>{r['n_train']} / {r['n_val']}</td>"
            f"<td class='mono'><strong>{r['accuracy']*100:.1f}%</strong></td>"
            f"<td class='mono'><strong>{r['macro_f1']*100:.1f}%</strong></td>"
            f"<td class='mono'>{day_s}</td><td class='mono'>{night_s}</td><td class='mono'>{empty_s}</td></tr>"
        )

    svg = build_progression_svg(runs) if runs else "<p class='muted'>No training runs recorded yet.</p>"
    latest_acc = f"{latest['accuracy']*100:.1f}%" if latest else "—"
    latest_f1 = f"{latest['macro_f1']*100:.1f}%" if latest else "—"
    latest_pool = str(latest["n_train"] + latest["n_val"]) if latest else "0"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Cat Finder Training Progression</title>
<style>
  :root {{
    color-scheme: light dark;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    color: var(--foreground, #111);
    line-height: 1.4;
  }}
  .stack {{ display: flex; flex-direction: column; gap: 12px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; }}
  .card {{
    background: var(--card, rgba(128,128,128,0.08));
    border: 1px solid var(--border, rgba(128,128,128,0.2));
    border-radius: var(--radius, 10px);
    padding: 16px;
  }}
  .kpi-label {{ font-size: 12px; color: var(--muted-foreground, #666); }}
  .kpi-val {{ font-size: 24px; font-weight: 700; margin-top: 2px; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted-foreground, #666); margin-top: 2px; }}
  .section-title {{ font-size: 14px; font-weight: 700; margin: 0 0 8px 0; }}
  .legend {{ display: flex; gap: 14px; flex-wrap: wrap; font-size: 12px; color: var(--muted-foreground, #666); margin-bottom: 6px; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; vertical-align: middle; }}
  .muted {{ color: var(--muted-foreground, #666); }}
  .mono {{ font-family: var(--font-mono, ui-monospace, monospace); font-size: 12px; }}
  .bucket-row {{ margin-bottom: 10px; }}
  .bucket-row:last-child {{ margin-bottom: 0; }}
  .bucket-head {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 13px; margin-bottom: 4px; gap: 8px; flex-wrap: wrap; }}
  .track {{ height: 8px; border-radius: 999px; background: var(--secondary, rgba(128,128,128,0.18)); overflow: hidden; }}
  .fill {{ height: 100%; border-radius: 999px; }}
  .badge {{ font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 999px; margin-left: 4px; }}
  .badge-ok {{ background: var(--accent-surface, rgba(34,197,94,0.16)); color: var(--success, #16a34a); }}
  .badge-warn {{ background: var(--warning-surface, rgba(234,179,8,0.16)); color: var(--warning, #ca8a04); }}
  .badge-need {{ background: var(--destructive-surface, rgba(239,68,68,0.14)); color: var(--destructive, #dc2626); }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border, rgba(128,128,128,0.2)); white-space: nowrap; }}
  th {{ color: var(--muted-foreground, #666); font-weight: 600; }}
  @media (max-width: 500px) {{ .kpis {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="stack">
  <div class="kpis">
    <div class="card">
      <div class="kpi-label">Latest Val Accuracy</div>
      <div class="kpi-val">{latest_acc}</div>
      <div class="kpi-sub">FP32 &amp; Sony MCT INT8 matched</div>
    </div>
    <div class="card">
      <div class="kpi-label">Latest Macro-F1</div>
      <div class="kpi-val">{latest_f1}</div>
      <div class="kpi-sub">{delta_str}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Trainable Dataset</div>
      <div class="kpi-val">{latest_pool}</div>
      <div class="kpi-sub">{len(runs)} run(s) logged</div>
    </div>
  </div>

  <div class="card">
    <div class="section-title">Model Progression vs. Dataset Growth</div>
    <div class="legend">
      <span><span class="dot" style="background:var(--chart-1)"></span>Val Accuracy (%)</span>
      <span><span class="dot" style="background:var(--chart-2)"></span>Macro-F1 (%)</span>
      <span><span class="dot" style="background:var(--chart-3);opacity:0.45"></span>Trainable Images (right axis)</span>
    </div>
    {svg}
  </div>

  <div class="card">
    <div class="section-title">Dataset Readiness by Class &amp; Lighting</div>
    {"".join(bucket_rows_html)}
  </div>

  <div class="card">
    <div class="section-title">Run History</div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Run</th><th>Note</th><th>Train / Val</th><th>Acc</th><th>Macro-F1</th><th>Day</th><th>Night</th><th>Night Empty</th></tr></thead>
        <tbody>{"".join(table_rows)}</tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Render HTML progression dashboard from runs/history.jsonl.")
    parser.add_argument("--history", default=HISTORY_PATH)
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    runs = load_history(args.history)
    manifest_rows = load_manifest(args.manifest)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(build_html(runs, manifest_rows))
    print(f"Wrote progression dashboard: {args.out} ({len(runs)} runs)")


if __name__ == "__main__":
    sys.exit(main())
