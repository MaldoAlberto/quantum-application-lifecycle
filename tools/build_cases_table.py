"""Rebuild the cases table in the top-level README from cases/**/verdict.json (stdlib only).

Run from anywhere:  python tools/build_cases_table.py
The table is written between the markers <!-- CASES:START --> and <!-- CASES:END -->.
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
START, END = "<!-- CASES:START -->", "<!-- CASES:END -->"
REQUIRED = ["case_id", "domain", "title", "last_tested", "instance", "layers", "horizons"]


def load_cases():
    cases = []
    for path in sorted((ROOT / "cases").glob("**/verdict.json")):
        with open(path, encoding="utf-8") as fh:
            v = json.load(fh)
        missing = [k for k in REQUIRED if k not in v]
        if missing:
            sys.exit(f"{path.relative_to(ROOT)}: missing keys {missing}")
        v["_dir"] = path.parent.relative_to(ROOT).as_posix()
        cases.append(v)
    return cases


def row(v):
    verdicts = {h["horizon"]: h["verdict"] for h in v["horizons"]}
    case_name = v["case_id"].split("/", 1)[-1]
    return (f"| {v['domain']} | [{case_name}]({v['_dir']}/) | {v['instance']['qubits']} "
            f"| {verdicts.get('today', '?')} | {verdicts.get('near-future', '?')} "
            f"| {verdicts.get('later', '?')} | {v['last_tested']} |")


def main():
    cases = load_cases()
    lines = ["| Domain | Case | Qubits | Today (NISQ) | Near future (early FT) | Later (full FT) | Last tested |",
             "|--------|------|--------|--------------|------------------------|-----------------|-------------|"]
    lines += [row(v) for v in cases]
    text = README.read_text(encoding="utf-8")
    if START not in text or END not in text:
        sys.exit(f"README.md: markers {START} / {END} not found")
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    README.write_text(head + START + "\n" + "\n".join(lines) + "\n" + END + tail, encoding="utf-8")
    print(f"wrote {len(cases)} case(s) to README.md")


if __name__ == "__main__":
    main()
