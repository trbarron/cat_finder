#!/usr/bin/env python3
"""Lightweight local keyboard label reviewer for training/data/manifest.csv.

Zero external dependencies. Open http://127.0.0.1:8765 and use keys:
  1 = neither   2 = checo   3 = tuni   4 = skip   Enter/Space = accept auto-label   z = undo

Usage:
    uv run python review_labels.py --filter unverified
    uv run python review_labels.py --filter night
"""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import urllib.parse

from dataset_utils import CLASSES, load_manifest, save_manifest

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TRAINING_DIR, "data")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.csv")

HTML_PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>Cat Finder Label Reviewer</title>
<style>
  body { font-family: system-ui, sans-serif; background: #111; color: #eee; margin: 0; padding: 20px; display: flex; flex-direction: column; align-items: center; }
  .bar { width: 100%; max-width: 760px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; color: #aaa; font-size: 14px; }
  .card { background: #1c1c1e; border-radius: 12px; padding: 16px; max-width: 760px; width: 100%; text-align: center; box-shadow: 0 4px 24px rgba(0,0,0,.4); }
  img { max-width: 100%; max-height: 520px; border-radius: 8px; background: #000; }
  .meta { margin: 12px 0; font-family: ui-monospace, monospace; font-size: 13px; color: #bbb; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #333; color: #fff; margin: 0 4px; }
  .btns { display: flex; gap: 10px; justify-content: center; flex-wrap: wrap; margin-top: 12px; }
  button { padding: 10px 18px; border-radius: 8px; border: none; font-size: 15px; font-weight: 600; cursor: pointer; color: #fff; }
  .b-neither { background: #4b5563; }
  .b-checo { background: #2563eb; }
  .b-tuni { background: #d97706; }
  .b-skip { background: #7f1d1d; }
  .b-undo { background: #374151; }
  .hint { margin-top: 12px; font-size: 13px; color: #888; }
</style>
</head>
<body>
  <div class="bar">
    <strong style="color:#fff">Cat Finder Label Reviewer</strong>
    <span id="progress">Loading...</span>
  </div>
  <div class="card" id="card">
    <img id="photo" src="" alt="sample" />
    <div class="meta" id="meta"></div>
    <div class="btns">
      <button class="b-neither" onclick="label('neither')">[1] neither</button>
      <button class="b-checo" onclick="label('checo')">[2] checo</button>
      <button class="b-tuni" onclick="label('tuni')">[3] tuni</button>
      <button class="b-skip" onclick="label('skip')">[4] skip / bad</button>
      <button class="b-undo" onclick="undo()">[z] undo</button>
    </div>
    <div class="hint">Keys: 1=neither · 2=checo · 3=tuni · 4=skip · Enter/Space=accept auto-label · z=undo</div>
  </div>
<script>
let current = null;
async function loadNext() {
  const res = await fetch('/api/next');
  const data = await res.json();
  document.getElementById('progress').textContent = `Remaining: ${data.remaining} | Verified: ${data.verified}/${data.total}`;
  if (!data.item) {
    current = null;
    document.getElementById('card').innerHTML = '<h2>All matching images reviewed!</h2><p>You can close this tab and run <code>uv run python train.py</code>.</p>';
    return;
  }
  current = data.item;
  document.getElementById('photo').src = '/img/' + encodeURIComponent(current.rel_path);
  document.getElementById('meta').innerHTML =
    `${current.filename} <span class="badge">${current.lighting}</span>` +
    `<span class="badge">${current.source}</span>` +
    `<span class="badge">auto: ${current.auto_label || 'none'}</span>` +
    `<span class="badge">cur: ${current.label || 'unlabeled'}</span>`;
}
async function label(lbl) {
  if (!current) return;
  await fetch('/api/label', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({filename: current.filename, label: lbl})
  });
  await loadNext();
}
async function undo() {
  await fetch('/api/undo', {method: 'POST'});
  await loadNext();
}
document.addEventListener('keydown', (e) => {
  if (e.key === '1') label('neither');
  else if (e.key === '2') label('checo');
  else if (e.key === '3') label('tuni');
  else if (e.key === '4') label('skip');
  else if (e.key === 'z' || e.key === 'Z') undo();
  else if ((e.key === 'Enter' || e.key === ' ') && current && ['neither','checo','tuni'].includes(current.auto_label)) {
    e.preventDefault();
    label(current.auto_label);
  }
});
loadNext();
</script>
</body>
</html>
"""


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, obj, code=200):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/api/next":
                queue = state["filter_fn"](state["rows"])
                verified = sum(1 for r in state["rows"] if str(r.get("verified", "")).lower() == "true")
                self._send_json({
                    "item": queue[0] if queue else None,
                    "remaining": len(queue),
                    "verified": verified,
                    "total": len(state["rows"]),
                })
                return

            if self.path.startswith("/img/"):
                rel = urllib.parse.unquote(self.path[5:])
                full = os.path.realpath(os.path.join(DATA_DIR, rel))
                if not full.startswith(os.path.realpath(DATA_DIR) + os.sep) or not os.path.isfile(full):
                    self.send_error(404)
                    return
                with open(full, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self.send_error(404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/label":
                fname = payload.get("filename")
                lbl = payload.get("label")
                if lbl not in (*CLASSES, "skip"):
                    self._send_json({"error": "invalid label"}, 400)
                    return
                for row in state["rows"]:
                    if row["filename"] == fname:
                        state["history"].append((fname, row.get("label", ""), row.get("verified", "false")))
                        row["label"] = lbl
                        row["verified"] = "true"
                        save_manifest(MANIFEST_PATH, state["rows"])
                        break
                self._send_json({"ok": True})
                return

            if self.path == "/api/undo":
                if state["history"]:
                    fname, old_lbl, old_ver = state["history"].pop()
                    for row in state["rows"]:
                        if row["filename"] == fname:
                            row["label"] = old_lbl
                            row["verified"] = old_ver
                            save_manifest(MANIFEST_PATH, state["rows"])
                            break
                self._send_json({"ok": True})
                return

            self.send_error(404)

    return Handler


def build_filter(mode):
    if mode == "night":
        return lambda rows: [r for r in rows if r.get("lighting") == "night" and str(r.get("verified", "")).lower() != "true"]
    if mode == "unmatched":
        return lambda rows: [r for r in rows if r.get("label") in ("", "unlabeled", "none") and str(r.get("verified", "")).lower() != "true"]
    if mode == "all":
        return lambda rows: [r for r in rows if r.get("label") != "skip"]
    return lambda rows: [r for r in rows if str(r.get("verified", "")).lower() != "true"]


def main():
    parser = argparse.ArgumentParser(description="Review and verify Cat Finder dataset labels locally.")
    parser.add_argument("--filter", default="unverified", choices=("unverified", "night", "unmatched", "all"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    rows = load_manifest(MANIFEST_PATH)
    if not rows:
        raise SystemExit(f"No rows found in {MANIFEST_PATH}. Run collect_dataset.py first.")

    state = {"rows": rows, "history": [], "filter_fn": build_filter(args.filter)}
    server = HTTPServer((args.host, args.port), make_handler(state))
    print(f"Label reviewer listening at http://{args.host}:{args.port} (filter={args.filter}, remaining={len(state['filter_fn'](rows))})")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
