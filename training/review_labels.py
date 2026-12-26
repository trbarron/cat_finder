#!/usr/bin/env python3
"""Fast local web UI to review and clean Cat Finder dataset labels in manifest.csv.

Zero external dependencies (Python stdlib only). Supports two modes:
  - Grid mode (fastest for auto-labeled buckets): scan 24 thumbnails at once,
    click any outlier to relabel, then press [A] to verify the whole page.
  - Single mode (best for night/unmatched photos): full-size view with keys
    1=neither, 2=checo, 3=tuni, 4=skip, Enter/Space=accept auto-label, z=undo.

Usage:
    cd training
    uv run python review_labels.py                     # localhost:8765
    uv run python review_labels.py --host 0.0.0.0      # open from MacBook / LAN
"""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import socket
import urllib.parse

from dataset_utils import CLASSES, load_manifest, save_manifest

TRAINING_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(TRAINING_DIR, "data")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest.csv")
VALID_REVIEW_LABELS = (*CLASSES, "skip")

HTML_PAGE = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cat Finder Fast Label Reviewer</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: #0f1115; color: #e5e7eb; margin: 0; padding: 16px; }
  .wrap { max-width: 1240px; margin: 0 auto; }
  .topbar { display: flex; flex-wrap: wrap; gap: 10px; justify-content: space-between; align-items: center; margin-bottom: 14px; background: #181b22; padding: 12px 16px; border-radius: 10px; border: 1px solid #2a2f3a; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  select, button { padding: 8px 12px; border-radius: 7px; border: 1px solid #333a47; background: #232834; color: #fff; font-size: 13px; font-weight: 600; cursor: pointer; }
  button:hover { filter: brightness(1.12); }
  .btn-active { background: #2563eb; border-color: #3b82f6; }
  .btn-approve { background: #15803d; border-color: #22c55e; }
  .btn-neither { background: #4b5563; border-color: #6b7280; }
  .btn-checo { background: #2563eb; border-color: #3b82f6; }
  .btn-tuni { background: #d97706; border-color: #f59e0b; }
  .btn-skip { background: #991b1b; border-color: #dc2626; }
  .stats { font-size: 13px; color: #9ca3af; font-family: ui-monospace, monospace; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
  .tile { background: #181b22; border: 2px solid #2a2f3a; border-radius: 10px; overflow: hidden; display: flex; flex-direction: column; }
  .tile.lbl-checo { border-color: #2563eb; }
  .tile.lbl-tuni { border-color: #d97706; }
  .tile.lbl-neither { border-color: #6b7280; }
  .tile.lbl-skip { border-color: #dc2626; opacity: 0.55; }
  .tile img { width: 100%; height: 165px; object-fit: cover; background: #000; display: block; cursor: pointer; }
  .tile-body { padding: 8px; display: flex; flex-direction: column; gap: 6px; }
  .tile-meta { font-size: 11px; color: #9ca3af; font-family: ui-monospace, monospace; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .pills { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; }
  .pill { padding: 5px 2px; font-size: 11px; border-radius: 5px; border: 1px solid #333a47; background: #232834; color: #d1d5db; }
  .pill.on-neither { background: #4b5563; color: #fff; border-color: #9ca3af; }
  .pill.on-checo { background: #2563eb; color: #fff; border-color: #60a5fa; }
  .pill.on-tuni { background: #d97706; color: #fff; border-color: #fbbf24; }
  .pill.on-skip { background: #991b1b; color: #fff; border-color: #f87171; }
  .single-card { background: #181b22; border: 1px solid #2a2f3a; border-radius: 12px; padding: 16px; max-width: 780px; margin: 0 auto; text-align: center; }
  .single-card img { max-width: 100%; max-height: 520px; border-radius: 8px; background: #000; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; background: #2b313f; color: #fff; margin: 0 4px; font-size: 12px; }
  .hint { text-align: center; font-size: 12px; color: #9ca3af; margin-top: 12px; }
  .empty { text-align: center; padding: 48px 16px; color: #9ca3af; background: #181b22; border-radius: 12px; border: 1px solid #2a2f3a; }
  .banner { display: none; margin-bottom: 12px; padding: 10px 14px; border-radius: 8px; font-size: 13px; font-weight: 600; }
  .banner.ok { display: block; background: #14532d; border: 1px solid #22c55e; color: #dcfce7; }
  .banner.err { display: block; background: #7f1d1d; border: 1px solid #ef4444; color: #fee2e2; }
</style>
</head>
<body>
<div class="wrap">
  <div id="banner" class="banner"></div>
  <div class="topbar">
    <div class="controls">
      <strong style="font-size:15px;margin-right:6px">Cat Finder Reviewer</strong>
      <select id="filterSel" onchange="setFilter(this.value)">
        <option value="unverified">All unverified</option>
        <option value="auto_checo">Unverified: auto checo</option>
        <option value="auto_tuni">Unverified: auto tuni</option>
        <option value="night">Unverified: night</option>
        <option value="day_neither">Unverified: day neither</option>
        <option value="unmatched">Unverified: unmatched</option>
        <option value="dark_none">Unverified: dark (none)</option>
        <option value="all">All (re-review)</option>
      </select>
      <button id="btnGrid" class="btn-active" onclick="setMode('grid')">Grid (24)</button>
      <button id="btnSingle" onclick="setMode('single')">Single</button>
      <button class="btn-approve" id="btnApprovePage" onclick="approvePage()">[A] Verify page</button>
      <button onclick="undo()">[Z] Undo</button>
    </div>
    <div class="stats" id="stats">Loading…</div>
  </div>
  <div id="content"></div>
  <div class="hint" id="hint"></div>
</div>
<script>
let mode = 'grid';
let filter = '__INITIAL_FILTER__';
let pageItems = [];
let pendingOverrides = {};
let bannerTimer = null;

document.getElementById('filterSel').value = filter;

function showBanner(msg, isError) {
  const el = document.getElementById('banner');
  el.textContent = msg;
  el.className = 'banner ' + (isError ? 'err' : 'ok');
  if (bannerTimer) clearTimeout(bannerTimer);
  if (!isError) {
    bannerTimer = setTimeout(() => { el.className = 'banner'; }, 2500);
  }
}

function updateApproveButton() {
  const btn = document.getElementById('btnApprovePage');
  const changed = Object.keys(pendingOverrides).length;
  btn.textContent = changed > 0 ? `[A] Verify page (${changed} edited)` : '[A] Verify page';
}

function setMode(m) {
  mode = m;
  document.getElementById('btnGrid').className = m === 'grid' ? 'btn-active' : '';
  document.getElementById('btnSingle').className = m === 'single' ? 'btn-active' : '';
  document.getElementById('btnApprovePage').style.display = m === 'grid' ? '' : 'none';
  load();
}

function setFilter(f) {
  filter = f;
  pendingOverrides = {};
  updateApproveButton();
  load();
}

async function load() {
  const limit = mode === 'grid' ? 24 : 1;
  let data;
  try {
    const res = await fetch(`/api/batch?filter=${encodeURIComponent(filter)}&limit=${limit}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    data = await res.json();
  } catch (err) {
    showBanner(`Connection error: reviewer server unreachable (${err.message}). Edits will not save until it is restarted.`, true);
    return;
  }
  pageItems = data.items || [];
  pendingOverrides = {};
  updateApproveButton();
  document.getElementById('stats').textContent =
    `Remaining: ${data.remaining} | Verified: ${data.verified}/${data.total} (neither:${data.counts.neither||0} checo:${data.counts.checo||0} tuni:${data.counts.tuni||0} skip:${data.counts.skip||0})`;

  const el = document.getElementById('content');
  if (!pageItems.length) {
    el.innerHTML = `<div class="empty"><h2>All images in "${filter}" reviewed!</h2><p>Pick another filter above, or close this tab and run <code>uv run python train.py</code>.</p></div>`;
    document.getElementById('hint').textContent = '';
    return;
  }

  if (mode === 'grid') {
    el.innerHTML = '<div class="grid">' + pageItems.map((it, idx) => {
      const cur = effectiveLabel(it);
      return `
        <div class="tile lbl-${cur}" id="tile-${idx}">
          <img src="/img/${encodeURIComponent(it.rel_path)}" loading="lazy" onclick="cycleTile(${idx})" title="Click to cycle label" />
          <div class="tile-body">
            <div class="tile-meta" title="${it.filename}">${it.date} ${it.hour}:xx · ${it.lighting} · auto:${it.auto_label||'?'}</div>
            <div class="pills">
              ${['neither','checo','tuni','skip'].map(lbl =>
                `<button class="pill ${cur===lbl ? 'on-'+lbl : ''}" onclick="setTile(${idx},'${lbl}')">${lbl}</button>`
              ).join('')}
            </div>
          </div>
        </div>`;
    }).join('') + '</div>';
    document.getElementById('hint').textContent =
      'Grid mode: spot any mislabeled outlier and click its label button (or click photo to cycle), then press [A] to verify all 24 on this page at once.';
  } else {
    const it = pageItems[0];
    el.innerHTML = `
      <div class="single-card">
        <img src="/img/${encodeURIComponent(it.rel_path)}" />
        <div style="margin:12px 0;font-family:ui-monospace,monospace;font-size:13px">
          ${it.filename}
          <span class="badge">${it.lighting}</span>
          <span class="badge">${it.source}</span>
          <span class="badge">auto: ${it.auto_label||'none'}</span>
          <span class="badge">cur: ${it.label||'unlabeled'}</span>
        </div>
        <div class="controls" style="justify-content:center">
          <button class="btn-neither" onclick="labelSingle('neither')">[1] neither</button>
          <button class="btn-checo" onclick="labelSingle('checo')">[2] checo</button>
          <button class="btn-tuni" onclick="labelSingle('tuni')">[3] tuni</button>
          <button class="btn-skip" onclick="labelSingle('skip')">[4] skip</button>
        </div>
      </div>`;
    document.getElementById('hint').textContent =
      'Single mode keys: 1=neither · 2=checo · 3=tuni · 4=skip · Enter/Space=accept auto-label · z=undo';
  }
}

function effectiveLabel(it) {
  if (pendingOverrides[it.filename]) return pendingOverrides[it.filename];
  if (['neither','checo','tuni','skip'].includes(it.label)) return it.label;
  if (['neither','checo','tuni'].includes(it.auto_label)) return it.auto_label;
  return it.lighting === 'night' ? 'neither' : 'skip';
}

function setTile(idx, lbl) {
  const it = pageItems[idx];
  pendingOverrides[it.filename] = lbl;
  const tile = document.getElementById('tile-' + idx);
  tile.className = 'tile lbl-' + lbl;
  tile.querySelectorAll('.pill').forEach((btn, i) => {
    const name = ['neither','checo','tuni','skip'][i];
    btn.className = 'pill' + (name === lbl ? ' on-' + name : '');
  });
  updateApproveButton();
}

function cycleTile(idx) {
  const order = ['neither','checo','tuni','skip'];
  const cur = effectiveLabel(pageItems[idx]);
  setTile(idx, order[(order.indexOf(cur) + 1) % order.length]);
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {})
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return await res.json();
}

async function approvePage() {
  if (!pageItems.length) return;
  const updates = pageItems.map(it => ({filename: it.filename, label: effectiveLabel(it)}));
  try {
    const result = await postJson('/api/batch_label', {updates});
    showBanner(`Saved ${result.applied} verified labels to manifest.csv`, false);
    await load();
  } catch (err) {
    showBanner(`Save FAILED — nothing was written (${err.message}). Check if review_labels.py is still running.`, true);
  }
}

async function labelSingle(lbl) {
  if (!pageItems.length) return;
  try {
    await postJson('/api/batch_label', {updates: [{filename: pageItems[0].filename, label: lbl}]});
    showBanner(`Saved "${lbl}" to manifest.csv`, false);
    await load();
  } catch (err) {
    showBanner(`Save FAILED — nothing was written (${err.message}).`, true);
  }
}

async function undo() {
  try {
    const result = await postJson('/api/undo', {});
    showBanner(result.restored ? `Undid ${result.restored} label(s)` : 'Nothing to undo', false);
    await load();
  } catch (err) {
    showBanner(`Undo FAILED (${err.message}).`, true);
  }
}

document.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT') return;
  if (e.key === 'z' || e.key === 'Z') { undo(); return; }
  if (mode === 'grid') {
    if (e.key === 'a' || e.key === 'A') { e.preventDefault(); approvePage(); }
    return;
  }
  if (!pageItems.length) return;
  if (e.key === '1') labelSingle('neither');
  else if (e.key === '2') labelSingle('checo');
  else if (e.key === '3') labelSingle('tuni');
  else if (e.key === '4') labelSingle('skip');
  else if ((e.key === 'Enter' || e.key === ' ') && ['neither','checo','tuni'].includes(pageItems[0].auto_label)) {
    e.preventDefault();
    labelSingle(pageItems[0].auto_label);
  }
});

load();
</script>
</body>
</html>
"""


def filter_rows(rows, mode):
    def unverified(r):
        return str(r.get("verified", "")).lower() != "true"

    if mode == "auto_checo":
        return [r for r in rows if unverified(r) and r.get("auto_label") == "checo"]
    if mode == "auto_tuni":
        return [r for r in rows if unverified(r) and r.get("auto_label") == "tuni"]
    if mode == "night":
        return [r for r in rows if unverified(r) and r.get("lighting") == "night"]
    if mode == "day_neither":
        return [r for r in rows if unverified(r) and r.get("lighting") == "day" and r.get("auto_label") == "neither"]
    if mode == "unmatched":
        return [r for r in rows if unverified(r) and r.get("label") in ("", "unlabeled")]
    if mode == "dark_none":
        return [r for r in rows if unverified(r) and r.get("auto_label") == "none"]
    if mode == "all":
        return [r for r in rows if r.get("label") != "skip"]
    return [r for r in rows if unverified(r)]


def apply_batch_updates(rows, history, updates):
    """Apply [{filename, label}] updates in place, pushing an undo snapshot onto history."""
    by_name = {r["filename"]: r for r in rows}
    snapshot = []
    applied = 0
    for upd in updates:
        fname = upd.get("filename")
        lbl = upd.get("label")
        if lbl not in VALID_REVIEW_LABELS or fname not in by_name:
            continue
        row = by_name[fname]
        snapshot.append((fname, row.get("label", ""), row.get("verified", "false")))
        row["label"] = lbl
        row["verified"] = "true"
        applied += 1
    if snapshot:
        history.append(snapshot)
    return applied


def undo_last_batch(rows, history):
    if not history:
        return 0
    by_name = {r["filename"]: r for r in rows}
    snapshot = history.pop()
    restored = 0
    for fname, old_lbl, old_ver in snapshot:
        if fname in by_name:
            by_name[fname]["label"] = old_lbl
            by_name[fname]["verified"] = old_ver
            restored += 1
    return restored


def reload_if_changed(state, manifest_path):
    """Reload manifest rows if another process (e.g. collect_dataset.py) updated the file."""
    try:
        mtime = os.path.getmtime(manifest_path)
    except OSError:
        return False
    if state.get("mtime") != mtime:
        state["rows"] = load_manifest(manifest_path)
        state["mtime"] = mtime
        return True
    return False


def make_handler(state, initial_filter="unverified", data_dir=DATA_DIR, manifest_path=MANIFEST_PATH):
    page_bytes = HTML_PAGE.replace("__INITIAL_FILTER__", initial_filter).encode("utf-8")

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
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if parsed.path == "/api/batch":
                reload_if_changed(state, manifest_path)
                qs = urllib.parse.parse_qs(parsed.query)
                fmode = qs.get("filter", ["unverified"])[0]
                limit = max(1, min(60, int(qs.get("limit", ["24"])[0])))
                queue = filter_rows(state["rows"], fmode)
                verified_rows = [r for r in state["rows"] if str(r.get("verified", "")).lower() == "true"]
                counts = Counter(r.get("label", "") for r in verified_rows)
                self._send_json({
                    "items": queue[:limit],
                    "remaining": len(queue),
                    "verified": len(verified_rows),
                    "total": len(state["rows"]),
                    "counts": dict(counts),
                })
                return

            if parsed.path.startswith("/img/"):
                rel = urllib.parse.unquote(parsed.path[5:])
                full = os.path.realpath(os.path.join(data_dir, rel))
                if not full.startswith(os.path.realpath(data_dir) + os.sep) or not os.path.isfile(full):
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
            if self.path == "/api/batch_label":
                reload_if_changed(state, manifest_path)
                updates = payload.get("updates", [])
                applied = apply_batch_updates(state["rows"], state["history"], updates)
                if applied:
                    save_manifest(manifest_path, state["rows"])
                    state["mtime"] = os.path.getmtime(manifest_path)
                self._send_json({"ok": True, "applied": applied})
                return

            if self.path == "/api/undo":
                reload_if_changed(state, manifest_path)
                restored = undo_last_batch(state["rows"], state["history"])
                if restored:
                    save_manifest(manifest_path, state["rows"])
                    state["mtime"] = os.path.getmtime(manifest_path)
                self._send_json({"ok": True, "restored": restored})
                return

            self.send_error(404)

    return Handler


def _local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


def main():
    parser = argparse.ArgumentParser(description="Fast local web UI to review and clean Cat Finder labels.")
    parser.add_argument(
        "--filter", default="auto_checo",
        choices=("unverified", "auto_checo", "auto_tuni", "night", "day_neither", "unmatched", "dark_none", "all"),
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (use 0.0.0.0 to access from MacBook/LAN)")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    rows = load_manifest(MANIFEST_PATH)
    if not rows:
        raise SystemExit(f"No rows found in {MANIFEST_PATH}. Run collect_dataset.py first.")

    state = {"rows": rows, "history": [], "mtime": os.path.getmtime(MANIFEST_PATH)}
    server = HTTPServer((args.host, args.port), make_handler(state, initial_filter=args.filter))
    print(f"Label reviewer running at http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        ip = _local_ip()
        if ip:
            print(f"LAN URL (open from MacBook): http://{ip}:{args.port}")
    print(f"Loaded {len(rows)} manifest rows (unverified={len(filter_rows(rows, 'unverified'))}). Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
