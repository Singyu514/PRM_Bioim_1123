"""Is the hand-in complete? Run it in the root of your repository before the last push:

    python3 check_handin.py               # everything, including predict on the smoke file
    python3 check_handin.py --no-run      # without running setup and predict (quick)

It checks only what the brief requires and the formats - nothing about how good your work is:
the two commands in the README, predict on the twelve smoke images, data_table.csv,
expected.csv, the hyperparameter search, the report, and that everything is committed and
pushed. Standard library only. The teachers run the same checks on every repository at 17:00.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

EXPORT = Path("/data/export")
DECISIONS = {"refer", "no_refer", "ungradable"}
METRICS = ["patient_sensitivity", "patient_specificity", "patient_ppv"]
UNUSED = {"unused", "not used", "not_used", "excluded", "removed", "dropped", "none", "-"}
REPORT_SECTIONS = ["intended use", "data", "method", "hyperparameter", "results", "limitations", "reproducibility"]
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


def section(readme: str, title: str) -> str | None:
    m = re.search(rf"^##\s+{title}\b.*?$(.*?)(?=^##\s|\Z)", readme, re.S | re.M | re.I)
    return m.group(1) if m else None


def first_command(block: str | None) -> str | None:
    if block is None:
        return None
    m = re.search(r"```(?:bash|sh|shell|console)?\s*\n(.*?)```", block, re.S)
    if not m:
        return None
    lines = [ln.strip() for ln in m.group(1).splitlines()]
    lines = [re.sub(r"\s+#.*$", "", ln.lstrip("$ ")).strip() for ln in lines if ln and not ln.startswith("#")]
    return lines[0] if lines else None


def commands(repo: Path) -> dict:
    """The setup and predict commands of the README; predict with {images} {metadata} {out}."""
    p = repo / "README.md"
    if not p.exists():
        return {"setup": None, "predict": None, "template": None, "search": None}
    readme = p.read_text(encoding="utf-8", errors="replace")
    setup, predict = first_command(section(readme, "Setup")), first_command(section(readme, "Predict"))
    template = None
    if predict:
        holes = re.findall(r"<[^<>]+>", predict)
        if len(holes) == 3:
            template = predict
            for h, name in zip(holes, ("{images}", "{metadata}", "{out}")):
                template = template.replace(h, name, 1)
    return {"setup": setup, "predict": predict, "template": template,
            "search": first_command(section(readme, "Hyperparameter search"))}


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []

    def add(self, ok: bool | None, what: str, detail: str = ""):
        self.rows.append(("ok" if ok else ("!!" if ok is None else "NO"), what, detail))

    @property
    def problems(self) -> int:
        return sum(r[0] == "NO" for r in self.rows)

    def text(self) -> str:
        out = [f"  [{s:2s}] {w}" + (f" - {d}" if d else "") for s, w, d in self.rows]
        n = self.problems
        out.append(f"\n{'READY: nothing required is missing' if n == 0 else f'{n} problem(s) to fix before 17:00'}"
                   + (" (!! = a warning, worth a look)" if any(r[0] == "!!" for r in self.rows) else ""))
        return "\n".join(out)


def read_csv(p: Path) -> list[dict]:
    with p.open(newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def check_readme(repo: Path, rep: Report) -> dict:
    cmd = commands(repo)
    rep.add(cmd["setup"] is not None, "README: the Setup command", cmd["setup"] or "no `## Setup` section with a code block")
    rep.add(cmd["template"] is not None, "README: the Predict command",
            cmd["predict"] if cmd["template"] else "no `## Predict` section with one command and three <...> paths")
    return cmd


def check_predictions(out: Path, smoke: list[str], rep: Report):
    if not out.exists():
        rep.add(False, "predict on the smoke file", "no output file written")
        return
    try:
        rows = read_csv(out)
    except Exception as e:  # noqa: BLE001
        rep.add(False, "predict on the smoke file", f"cannot read the output: {e}")
        return
    bad = []
    if not rows or not {"image", "decision", "p_refer"} <= set(rows[0]):
        bad.append("the columns must be image,decision,p_refer")
    if sorted(r.get("image", "") for r in rows) != sorted(smoke):
        bad.append(f"{len(rows)} rows for {len(smoke)} images, or other image paths")
    dec = {r.get("decision", "") for r in rows} - DECISIONS
    if dec:
        bad.append(f"unknown decisions {sorted(dec)}")
    for r in rows:
        p = r.get("p_refer", "")
        try:
            if p and not 0 <= float(p) <= 1:
                bad.append(f"p_refer {p} outside 0-1")
                break
        except ValueError:
            bad.append(f"p_refer {p!r} is not a number")
            break
    rep.add(not bad, "predict on the smoke file", "; ".join(bad) or f"{len(rows)} rows, decisions valid")


def run_smoke(repo: Path, export: Path, cmd: dict, rep: Report, timeout: int):
    smoke_meta = export / "smoke_metadata.csv"
    if not smoke_meta.exists() or not cmd["template"]:
        rep.add(None, "predict on the smoke file", "skipped (no smoke file or no predict command)")
        return
    smoke = [r["image"] for r in read_csv(smoke_meta)]
    if cmd["setup"]:
        s = subprocess.run(cmd["setup"], shell=True, cwd=repo, capture_output=True, text=True, timeout=timeout)
        if s.returncode != 0:
            tail = (s.stderr or s.stdout).strip().splitlines()
            rep.add(False, "the Setup command runs", f"exit code {s.returncode}: {tail[-1] if tail else ''}")
            return
        rep.add(True, "the Setup command runs")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "smoke.csv"
        q = shlex.quote if os.name == "posix" else (lambda x: f'"{x}"')
        c = cmd["template"].format(images=q(str(export / "images")), metadata=q(str(smoke_meta)), out=q(str(out)))
        try:
            p = subprocess.run(c, shell=True, cwd=repo, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            rep.add(False, "predict on the smoke file", f"longer than {timeout} s")
            return
        if p.returncode != 0:
            tail = (p.stderr or p.stdout).strip().splitlines()
            rep.add(False, "predict on the smoke file", f"exit code {p.returncode}: {tail[-1] if tail else ''}")
            return
        check_predictions(out, smoke, rep)


def check_data_table(repo: Path, export: Path, rep: Report):
    p = repo / "data_table.csv"
    if not p.exists():
        rep.add(False, "data_table.csv", "missing")
        return
    try:
        rows = read_csv(p)
    except Exception as e:  # noqa: BLE001
        rep.add(False, "data_table.csv", f"cannot read: {e}")
        return
    if not rows:
        rep.add(False, "data_table.csv", "no rows (still the empty template?)")
        return
    cols = {"image", "label", "part", "reason"} - set(rows[0])
    if cols:
        rep.add(False, "data_table.csv", f"missing columns {sorted(cols)}")
        return
    bad = []
    meta = export / "metadata.csv"
    images = [r["image"] for r in rows]
    if meta.exists():
        allimg = {r["image"] for r in read_csv(meta)}
        missing, unknown = len(allimg - set(images)), len(set(images) - allimg)
        if missing or unknown:
            bad.append(f"{missing} images of the export missing, {unknown} paths not in the export")
    if len(images) != len(set(images)):
        bad.append(f"{len(images) - len(set(images))} repeated rows")
    no_reason = sum(1 for r in rows if r["part"].lower() in UNUSED and not r["reason"])
    if no_reason:
        bad.append(f"{no_reason} unused images without a reason")
    parts = sorted({r["part"] for r in rows if r["part"].lower() not in UNUSED})
    rep.add(not bad, "data_table.csv", "; ".join(bad) or f"{len(rows)} rows, parts {parts}")


def check_expected(repo: Path, rep: Report):
    p = repo / "expected.csv"
    if not p.exists():
        rep.add(False, "expected.csv", "missing")
        return
    rows = {r.get("metric", ""): r for r in read_csv(p)}
    bad, wide = [], []
    for m in METRICS:
        r = rows.get(m)
        try:
            est, lo, hi = (float(r[k]) for k in ("estimate", "low", "high"))
        except (TypeError, KeyError, ValueError):
            bad.append(f"{m} not filled in")
            continue
        if not lo <= est <= hi:
            bad.append(f"{m}: the estimate is not inside its interval")
        if hi - lo > 0.30 + 1e-9:
            wide.append(m)
    rep.add(not bad, "expected.csv", "; ".join(bad) or "three metrics with intervals")
    if wide and not bad:
        rep.add(None, "expected.csv intervals", f"wider than 0.30 (worth no point): {', '.join(wide)}")


def check_search(repo: Path, cmd: dict, rep: Report):
    p = repo / "hpo" / "trials.csv"
    n = 0
    if p.exists():
        try:
            n = len(read_csv(p))
        except Exception:  # noqa: BLE001
            n = 0
    rep.add(n > 0, "hpo/trials.csv", f"{n} trials" if n else "missing or empty")
    rep.add(cmd.get("search") is not None, "README: the command that reruns the search",
            cmd.get("search") or "no `## Hyperparameter search` section with a code block")


def check_report(repo: Path, rep: Report):
    """report.md, report.pdf or report.html; the sections of the template are checked in md and html."""
    found = [repo / f"report.{x}" for x in ("md", "html", "pdf") if (repo / f"report.{x}").exists()]
    if not found:
        rep.add(False, "the report", "no report.md, report.pdf or report.html in the root")
        return
    p = found[0]
    if p.suffix == ".pdf":
        rep.add(True, "the report", "report.pdf (sections not checked in a PDF)")
        return
    text = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix == ".html":
        heads = " ".join(re.findall(r"<h[1-6][^>]*>(.*?)</h[1-6]>", text, re.S | re.I))
        heads = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", "", heads)).lower()
        body = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.S | re.I)
        words = len(re.findall(r"\w+", re.sub(r"<[^>]+>", " ", body)))
    else:
        heads = " ".join(re.findall(r"^#+\s*(.+)$", text, re.M)).lower()
        words = len(re.findall(r"\w+", text))
    missing = [s for s in REPORT_SECTIONS if s not in heads]
    rep.add(not missing, f"{p.name}: the sections of the template",
            f"missing: {', '.join(missing)}" if missing else f"{words} words")
    if words > 2400:
        rep.add(None, p.name, f"{words} words - probably more than the four pages for the board")
    if "<name>" in text or "&lt;name&gt;" in text or words < 600:
        rep.add(None, p.name, "still looks like the template" if ("<name>" in text or "&lt;name&gt;" in text)
                else f"only {words} words")


def check_git(repo: Path, rep: Report):
    def git(*a):
        return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True)
    if git("rev-parse", "--git-dir").returncode != 0:
        rep.add(None, "git", "not a git repository - skipped")
        return
    dirty = [ln for ln in git("status", "--porcelain").stdout.splitlines() if ln.strip()]
    rep.add(not dirty, "everything committed", f"{len(dirty)} changed or untracked files: {dirty[0][3:]} ..." if dirty else "")
    git("fetch", "-q")
    ahead = git("rev-list", "--count", "@{u}..HEAD")
    if ahead.returncode != 0:
        rep.add(False, "everything pushed", "no upstream branch: git push -u origin HEAD")
    else:
        n = int(ahead.stdout.strip() or 0)
        rep.add(n == 0, "everything pushed", f"{n} commit(s) not pushed: git push" if n else "")
    total = int(git("rev-list", "--count", "HEAD").stdout.strip() or 0)
    if total - 1 < 3:     # the first commit is the skeleton
        rep.add(None, "commits during the session",
                f"only {max(total - 1, 0)} commit(s) after the skeleton - commit as you work; "
                "one commit at the end gets 0 points")
    files = git("ls-files", "-z").stdout.split("\0")
    big = [f for f in files if f and (repo / f).exists() and (repo / f).stat().st_size > 100 * 1024 * 1024]
    imgs = [f for f in files if f.lower().endswith(IMAGE_EXT) and not f.startswith("figures/")]
    rep.add(not big, "no file over 100 MB in the repository", ", ".join(big))
    rep.add(not imgs, "no photographs in the repository (only figures/)", f"{len(imgs)} images, e.g. {imgs[0]}" if imgs else "")


def check(repo: Path, export: Path = EXPORT, run: bool = True, git: bool = True, timeout: int = 1800) -> Report:
    rep = Report()
    cmd = check_readme(repo, rep)
    if run:
        run_smoke(repo, export, cmd, rep, timeout)
    check_data_table(repo, export, rep)
    check_expected(repo, rep)
    check_search(repo, cmd, rep)
    check_report(repo, rep)
    if git:
        check_git(repo, rep)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-run", action="store_true", help="do not run setup and predict")
    ap.add_argument("--export", type=Path, default=EXPORT)
    a = ap.parse_args()
    repo = Path.cwd()
    print(f"Checking the hand-in in {repo}\n")
    rep = check(repo, a.export, run=not a.no_run)
    print(rep.text())
    sys.exit(1 if rep.problems else 0)


if __name__ == "__main__":
    main()
