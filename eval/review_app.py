r"""Local zero-dependency interactive browser checklist for Silver -> Gold human verification.

Solves the VS Code Markdown Preview read-only checkbox limitation: click checkboxes,
inspect verbatim Docling tables/chunks side-by-side, open arXiv PDFs, edit items inline,
and automatically persist `verified_by_human` to `eval/golden_dataset.jsonl` & `eval/review_sheet.md`.

Usage:
    .\backend\.venv\Scripts\python.exe eval\review_app.py
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.build_dataset import (  # noqa: E402
    CARBON_AUDIT_CHANGES,
    DATASET_PATH,
    REVIEW_SHEET_PATH,
    render_review_sheet,
)
from eval.metrics import _fact_matches_text, _normalize_numeric_text  # noqa: E402

DOCLING_DIR = ROOT_DIR / "data" / "parsed" / "docling"
PORT = 8765


def load_items() -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in DATASET_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_items(items: list[dict[str, Any]]) -> None:
    with DATASET_PATH.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    REVIEW_SHEET_PATH.write_text(render_review_sheet(items), encoding="utf-8")


def find_docling_evidence(item: dict[str, Any], limit: int = 5) -> list[dict[str, Any]]:
    """Extract highest-overlap tables/text elements from local Docling JSONs for fast human checking."""
    exp_ids = item.get("expected_arxiv_ids") or []
    facts = item.get("expected_facts") or []
    if not exp_ids:
        return [
            {
                "arxiv_id": "CORPUS-WIDE",
                "type": "trap",
                "page": "-",
                "section": "Unanswerable Trap",
                "matched": [],
                "content": item.get("source_quote", "Out-of-corpus / unreported metric trap."),
            }
        ]

    scored: list[tuple[int, int, dict[str, Any]]] = []
    for aid in exp_ids:
        path = DOCLING_DIR / f"{aid}.json"
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        for elem in doc.get("elements", []):
            raw = (elem.get("content") or "").strip()
            cap = (elem.get("caption") or "").strip()
            combined = f"{cap}\n{raw}".strip() if cap else raw
            if not combined:
                continue
            norm = _normalize_numeric_text(combined)
            matched = [f for f in facts if _fact_matches_text(f, norm)]
            if not matched:
                continue
            is_table_bonus = 1 if (item.get("requires_table") and elem.get("type") == "table") else 0
            scored.append(
                (
                    len(matched),
                    is_table_bonus,
                    {
                        "arxiv_id": aid,
                        "type": elem.get("type", "text"),
                        "page": elem.get("page", "?"),
                        "section": elem.get("section", "Unknown"),
                        "matched": matched,
                        "content": combined[:3500],
                    },
                )
            )
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [row[2] for row in scored[:limit]]


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="utf-8">
<title>ArXivMind Gold Benchmark Reviewer (80 Q)</title>
<style>
  * { box-sizing: border-box; }
  body { font-family: Inter, -apple-system, BlinkMacSystemFont, sans-serif; margin: 0; background: #fff; color: #171a20; }
  header { position: sticky; top: 0; z-index: 10; background: #fff; border-bottom: 1px solid #eee; padding: 14px 24px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center; justify-content: space-between; }
  h1 { font-size: 16px; font-weight: 500; margin: 0; }
  .progress { font-size: 13px; color: #393c41; background: #f4f4f4; padding: 6px 12px; border-radius: 4px; }
  .progress strong { color: #3e6ae1; }
  .toolbar { padding: 12px 24px; background: #f4f4f4; border-bottom: 1px solid #eee; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .btn { border: 1px solid #d0d1d2; background: #fff; color: #171a20; padding: 6px 12px; border-radius: 4px; cursor: pointer; font-size: 12px; font-weight: 500; }
  .btn.active { background: #171a20; color: #fff; border-color: #171a20; }
  .btn.primary { background: #3e6ae1; color: #fff; border-color: #3e6ae1; }
  input.search { margin-left: auto; padding: 6px 10px; border: 1px solid #d0d1d2; border-radius: 4px; font-size: 12px; width: 240px; }
  main { max-width: 1120px; margin: 0 auto; padding: 20px 24px 60px; display: flex; flex-direction: column; gap: 12px; }
  .card { border: 1px solid #eee; border-radius: 8px; padding: 16px; background: #fff; }
  .card.verified { border-color: #3e6ae1; background: #fafcff; }
  .row { display: flex; gap: 12px; align-items: flex-start; }
  .chk { width: 20px; height: 20px; margin-top: 2px; cursor: pointer; accent-color: #3e6ae1; flex-shrink: 0; }
  .meta { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 6px; font-size: 12px; }
  .tag { padding: 2px 8px; border-radius: 4px; background: #f4f4f4; color: #393c41; font-weight: 500; }
  .tag.crit { background: #fee2e2; color: #991b1b; }
  .tag.warn { background: #fef3c7; color: #92400e; }
  .tag.pass { background: #f4f4f4; color: #5c5e62; }
  .q { font-size: 15px; font-weight: 500; margin: 4px 0 8px; line-height: 1.45; }
  .gt { font-size: 13px; color: #393c41; line-height: 1.5; margin-bottom: 6px; }
  .sub { font-size: 12px; color: #5c5e62; margin-top: 4px; }
  .note { font-size: 12px; color: #3e6ae1; background: #f4f7ff; padding: 6px 10px; border-radius: 4px; margin: 6px 0; }
  .actions { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  .evidence { margin-top: 10px; background: #f4f4f4; border-radius: 4px; padding: 10px; font-size: 12px; display: none; }
  .evidence pre { white-space: pre-wrap; word-break: break-word; background: #fff; padding: 8px; border: 1px solid #eee; border-radius: 4px; max-height: 260px; overflow: auto; font-size: 11px; }
  .editbox { margin-top: 10px; padding: 10px; background: #f4f4f4; border-radius: 4px; display: none; }
  .editbox textarea, .editbox input { width: 100%; padding: 6px; margin: 4px 0 8px; border: 1px solid #d0d1d2; border-radius: 4px; font-size: 12px; font-family: inherit; }
  a { color: #3e6ae1; text-decoration: none; }
  a:hover { text-decoration: underline; }
</style>
</head>
<body>
<header>
  <h1>ArXivMind — Human Verification Checklist (Silver &rarr; Gold)</h1>
  <div class="progress">Verified: <strong id="vcount">0 / 80</strong> (tự động lưu vào <code>golden_dataset.jsonl</code> &amp; <code>review_sheet.md</code>)</div>
</header>
<div class="toolbar">
  <button class="btn active" data-filter="all">Tất cả (80)</button>
  <button class="btn" data-filter="unverified">Chưa duyệt</button>
  <button class="btn" data-filter="crit">Fixed CRITICAL (4)</button>
  <button class="btn" data-filter="warn">Fixed WARN (27)</button>
  <button class="btn" data-filter="pass">Carbon PASS (49)</button>
  <button class="btn" data-filter="table_numeric">Table QA (20)</button>
  <button class="btn" data-filter="cross_paper">Cross-Paper (20)</button>
  <button class="btn" data-filter="unanswerable_trap">Trap (20)</button>
  <input class="search" id="search" placeholder="Tìm theo ID, arXiv ID, từ khóa...">
</div>
<main id="list"></main>
<script>
let ITEMS = [];
let FILTER = "all";
let QUERY = "";

async function load() {
  const res = await fetch("/api/items");
  ITEMS = await res.json();
  render();
}

function esc(s) {
  return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function matchesFilter(it) {
  if (FILTER === "unverified" && it.verified_by_human) return false;
  if (FILTER === "crit" && it.carbon_badge !== "Fixed (CRITICAL)") return false;
  if (FILTER === "warn" && it.carbon_badge !== "Fixed (WARN)") return false;
  if (FILTER === "pass" && it.carbon_badge !== "PASS") return false;
  if (["table_numeric","cross_paper","unanswerable_trap"].includes(FILTER) && it.category !== FILTER) return false;
  if (QUERY) {
    const hay = (it.id + " " + it.question + " " + it.ground_truth + " " + (it.expected_arxiv_ids||[]).join(" ")).toLowerCase();
    if (!hay.includes(QUERY)) return false;
  }
  return true;
}

function render() {
  const verified = ITEMS.filter(x => x.verified_by_human).length;
  document.getElementById("vcount").textContent = verified + " / " + ITEMS.length;
  const list = document.getElementById("list");
  list.innerHTML = "";
  for (const it of ITEMS.filter(matchesFilter)) {
    const badgeCls = it.carbon_badge.includes("CRITICAL") ? "crit" : (it.carbon_badge.includes("WARN") ? "warn" : "pass");
    const pdfLinks = (it.expected_arxiv_ids || []).length
      ? it.expected_arxiv_ids.map(a => `<a href="https://arxiv.org/pdf/${esc(a)}" target="_blank">arXiv:${esc(a)}</a>`).join(" &middot; ")
      : "<em>None (Abstain)</em>";
    const card = document.createElement("div");
    card.className = "card" + (it.verified_by_human ? " verified" : "");
    card.innerHTML = `
      <div class="row">
        <input type="checkbox" class="chk" ${it.verified_by_human ? "checked" : ""} onchange="toggle('${it.id}', this.checked)">
        <div style="flex:1;min-width:0">
          <div class="meta">
            <strong>${esc(it.id)}</strong>
            <span class="tag">${esc(it.category)}</span>
            <span class="tag">${esc(it.language)}</span>
            <span class="tag ${badgeCls}">${esc(it.carbon_badge)}</span>
            <span>${pdfLinks}</span>
          </div>
          <div class="q">${esc(it.question)}</div>
          <div class="gt"><strong>Ground Truth:</strong> ${esc(it.ground_truth)}</div>
          <div class="sub"><strong>Expected facts:</strong> <code>${esc((it.expected_facts||[]).join(", ") || "(none)")}</code></div>
          <div class="sub"><strong>Source:</strong> ${esc(it.source_quote)}</div>
          ${it.carbon_note ? `<div class="note"><strong>Carbon fix:</strong> ${esc(it.carbon_note)}</div>` : ""}
          <div class="actions">
            <button class="btn" onclick="showEvidence('${it.id}', this)">Xem bằng chứng Docling gốc</button>
            <button class="btn" onclick="toggleEdit('${it.id}')">Sửa câu hỏi / GT</button>
          </div>
          <div class="evidence" id="ev-${it.id}"></div>
          <div class="editbox" id="ed-${it.id}">
            <label>Question</label><textarea id="eq-${it.id}" rows="2">${esc(it.question)}</textarea>
            <label>Ground Truth</label><textarea id="egt-${it.id}" rows="3">${esc(it.ground_truth)}</textarea>
            <label>Expected Facts (phân tách bằng dấu chấm phẩy <code>;</code>)</label>
            <input id="ef-${it.id}" value="${esc((it.expected_facts||[]).join("; "))}">
            <button class="btn primary" onclick="saveEdit('${it.id}')">Lưu chỉnh sửa</button>
          </div>
        </div>
      </div>`;
    list.appendChild(card);
  }
}

async function toggle(id, val) {
  await fetch("/api/toggle", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({id, verified_by_human: val}) });
  const it = ITEMS.find(x => x.id === id);
  if (it) it.verified_by_human = val;
  render();
}

async function showEvidence(id, btn) {
  const box = document.getElementById("ev-" + id);
  if (box.style.display === "block") { box.style.display = "none"; return; }
  box.style.display = "block";
  box.innerHTML = "Đang trích Docling JSON...";
  const res = await fetch("/api/evidence?id=" + encodeURIComponent(id));
  const chunks = await res.json();
  if (!chunks.length) { box.innerHTML = "Không tìm thấy chunk khớp trong data/parsed/docling/."; return; }
  box.innerHTML = chunks.map(c =>
    `<div><strong>arXiv:${esc(c.arxiv_id)}</strong> | ${esc(c.type)} | p.${esc(c.page)} | ${esc(c.section)} | matched: <code>${esc((c.matched||[]).join(", "))}</code><pre>${esc(c.content)}</pre></div>`
  ).join("");
}

function toggleEdit(id) {
  const box = document.getElementById("ed-" + id);
  box.style.display = box.style.display === "block" ? "none" : "block";
}

async function saveEdit(id) {
  const question = document.getElementById("eq-" + id).value.trim();
  const ground_truth = document.getElementById("egt-" + id).value.trim();
  const rawFacts = document.getElementById("ef-" + id).value.trim();
  const expected_facts = rawFacts ? rawFacts.split(";").map(s => s.trim()).filter(Boolean) : [];
  await fetch("/api/update", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({id, question, ground_truth, expected_facts})
  });
  await load();
}

document.querySelectorAll(".toolbar .btn").forEach(b => {
  b.onclick = () => {
    document.querySelectorAll(".toolbar .btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    FILTER = b.dataset.filter;
    render();
  };
});
document.getElementById("search").oninput = e => { QUERY = e.target.value.trim().toLowerCase(); render(); };
load();
</script>
</body>
</html>
"""


class ReviewHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep terminal clean

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/items":
            items = load_items()
            enriched = []
            for it in items:
                badge, note = CARBON_AUDIT_CHANGES.get(it["id"], ("PASS", ""))
                enriched.append({**it, "carbon_badge": badge, "carbon_note": note})
            self._send_json(enriched)
            return

        if parsed.path == "/api/evidence":
            qs = urllib.parse.parse_qs(parsed.query)
            target_id = (qs.get("id") or [""])[0]
            items = load_items()
            match = next((x for x in items if x["id"] == target_id), None)
            if not match:
                self._send_json([], HTTPStatus.NOT_FOUND)
                return
            self._send_json(find_docling_evidence(match))
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        items = load_items()
        target = next((x for x in items if x["id"] == body.get("id")), None)
        if not target:
            self._send_json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            return

        if self.path == "/api/toggle":
            target["verified_by_human"] = bool(body.get("verified_by_human"))
            save_items(items)
            self._send_json({"ok": True, "id": target["id"], "verified_by_human": target["verified_by_human"]})
            return

        if self.path == "/api/update":
            if body.get("question"):
                target["question"] = str(body["question"])
            if body.get("ground_truth"):
                target["ground_truth"] = str(body["ground_truth"])
            if "expected_facts" in body and isinstance(body["expected_facts"], list):
                target["expected_facts"] = [str(x) for x in body["expected_facts"]]
            save_items(items)
            self._send_json({"ok": True, "id": target["id"]})
            return

        self.send_error(HTTPStatus.NOT_FOUND)


def main() -> int:
    server = HTTPServer(("127.0.0.1", PORT), ReviewHandler)
    url = f"http://127.0.0.1:{PORT}"
    print(f"ArXivMind Gold Reviewer running at {url} (Ctrl+C to stop)")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped reviewer server.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
