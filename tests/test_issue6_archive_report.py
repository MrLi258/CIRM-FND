"""CPU-only presentation checks against the saved Issue 6 evidence."""
import json
from pathlib import Path

import pytest

from issue6_post.archive_report import render_saved


ROOT = Path(__file__).resolve().parents[1] / "reports/issue-6"


@pytest.fixture(scope="module")
def report():
    return render_saved()


def test_all_domain_probe_marks_match_individual_records(report):
    records = [json.loads(line) for line in (ROOT / "postprocess/probes/results.jsonl").read_bytes().splitlines()]
    slots = {r["slot_id"]: r for r in records}
    assert len(slots) == len(records) == 480
    assert all(r["evaluable"] for r in records)
    assert {r["slot_id"] for r in records if not r["converged"]} == {
        "en3_covid__R0__mlp_domain__c__y0", "en3_covid__R3__mlp_domain__z__y1",
    }
    for fold in ("weibo21_disasters", "en3_covid"):
        section = report.split(f"## {fold}\n", 1)[1].split("\n## ", 1)[0]
        for cell in ("R0", "R1", "R2", "R3"):
            for representation in ("c", "e_all", "z"):
                prefix = f"| {cell} | {representation} | "
                row, = [line for line in section.splitlines() if line.startswith(prefix)]
                values = row[len(prefix):].split(" | ")
                for kind, offset in (("linear_domain", 0), ("mlp_domain", 3)):
                    pair = [slots["__".join((fold, cell, kind, representation, label))] for label in ("y0", "y1")]
                    flags = [p["evaluable"] and p["converged"] for p in pair]
                    assert [v.endswith("*") for v in values[offset:offset + 3]] == [
                        not flags[0], not flags[1], not all(flags),
                    ]


def test_frozen_verdicts_in_report(report):
    for fold, expected in (
        ("weibo21_disasters", ("not_supported", "not_supported", "exploratory_support")),
        ("en3_covid", ("inconclusive",) * 3),
    ):
        section = report.split(f"## {fold}\n", 1)[1].split("\n## ", 1)[0]
        headings = [s for s in section.splitlines() if s.startswith("### ")]
        assert headings == [f"### {pair} · {status}" for pair, status in
                            zip(("R1 → R2", "R2 → R3", "R0 → R3"), expected, strict=True)]


def test_report_rebuild_is_byte_reproducible(report):
    assert render_saved() == report
    assert report.encode("utf-8") == (ROOT / "final/report.md").read_bytes()
