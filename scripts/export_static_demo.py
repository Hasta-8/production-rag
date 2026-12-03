"""Export the hosted demo's data to demo/hosted/ (served as static/ next to the UI on GitHub Pages).

uv run python scripts/export_static_demo.py

The hosted demo has no API behind it: the UI (built with VITE_STATIC=1) plays the recorded
preset runs in demo/replays/ and opens the cited pages from the PDFs copied here. Only papers
whose licence allows redistribution are copied (the same rule as /v1/documents/{id}/file),
and CREDITS.md lists each with its authors and licence. Rerun after recording new replays.
"""

import json
import re
import shutil
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
REPLAYS = ROOT / "demo" / "replays"
OUT = ROOT / "demo" / "hosted"
REDISTRIBUTABLE = {"open", "noncommercial"}
ACCENTS = {'\\"': "\u0308", "\\'": "\u0301"}  # combining diaeresis, acute


def plain(text: str) -> str:
    """arXiv metadata keeps TeX accents (R\\"uckl\\'e); turn them into letters (Rücklé)."""
    text = re.sub(r"""\\(["'])\{?(\w)\}?""", lambda m: m[2] + ACCENTS["\\" + m[1]], text)
    return unicodedata.normalize("NFC", text)


def main() -> None:
    presets = yaml.safe_load((ROOT / "demo" / "presets.yaml").read_text())["presets"]
    papers = {
        f"{p['arxiv_id']}{p['version']}.pdf": p
        for p in yaml.safe_load((ROOT / "corpus" / "manifest.yaml").read_text())["papers"]
    }
    replays = {p.stem: json.loads(p.read_text()) for p in sorted(REPLAYS.glob("*.json"))}
    versions = {r["index_version"] for r in replays.values()}
    if len(versions) != 1:
        raise SystemExit(f"replays come from different index versions: {versions}")
    (version,) = versions
    index = json.loads((ROOT / "indexes" / version / "index.json").read_text())
    docs = index["documents"]

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "replays").mkdir(parents=True)
    (OUT / "papers").mkdir()

    # The recorded runs, as /v1/demo/replays/{id} serves them (the index they were recorded
    # on is the one described in ready.json, so none is stale).
    for preset_id, rec in replays.items():
        rec = {**rec, "stale": False, "stale_reason": None}
        (OUT / "replays" / f"{preset_id}.json").write_text(json.dumps(rec, ensure_ascii=False))

    rows = [
        {**p, "replay": p["id"] in replays}
        for p in presets
        if p.get("verified") is not False and p["id"] in replays
    ]
    (OUT / "presets.json").write_text(json.dumps({"presets": rows, "demo_mode": True}, indent=2))

    models = sorted({r["model"] for r in replays.values()})
    ready = {
        "status": "ready",
        "documents": len(docs),
        "chunks": sum(d["chunks"] for d in docs.values()),
        "index_version": version,
        "models": {"primary": ", ".join(models), "fallback": None},
        "demo_mode": True,
    }
    (OUT / "ready.json").write_text(json.dumps(ready, indent=2))

    # Every PDF a recorded answer or comparison links to.
    cited = sorted(
        {
            doc_id
            for p in REPLAYS.glob("*.json")
            for doc_id in re.findall(r"/v1/documents/([0-9a-f]+)/file", p.read_text())
        }
    )
    credits = [
        "# Papers in this demo",
        "",
        "The recorded answers cite these papers. Each is redistributed unchanged,",
        "from arXiv, under its licence.",
        "",
    ]
    for doc_id in cited:
        source = docs[doc_id]["source"]
        paper = papers[source]
        if paper["licence_class"] not in REDISTRIBUTABLE:
            raise SystemExit(f"{source} ({paper['licence_class']}) may not be redistributed")
        shutil.copyfile(ROOT / "corpus" / "pdfs" / source, OUT / "papers" / f"{doc_id}.pdf")
        credits.append(
            f"- **{plain(paper['title'])}**, {plain(paper['authors'])} ({paper['year']}). "
            f"arXiv:{paper['arxiv_id']}{paper['version']}, "
            f"https://arxiv.org/abs/{paper['arxiv_id']}{paper['version']}. "
            f"Licence: {paper['licence_url']}"
        )
    (OUT / "CREDITS.md").write_text("\n".join(credits) + "\n")

    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    counts = f"{len(replays)} replays, {len(rows)} presets, {len(cited)} papers"
    print(f"demo/hosted: {counts}, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
