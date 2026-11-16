import json, shutil, subprocess, sys, tempfile
from pathlib import Path
from build_model_atlas import tracked, signature

ROOT = Path(__file__).resolve().parents[1]
original = signature(ROOT)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for rel in tracked(ROOT) + ["tools/model-atlas/adapter-baseline.json"]:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)

    def build():
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/build_model_atlas.py"),
                "--root",
                str(root),
            ],
            check=True,
            capture_output=True,
        )
        return json.loads(
            (root / "docs/architecture/interactive/model.json").read_text(
                encoding="utf-8"
            )
        )

    base = build()
    trace = base["runtime"]["有有效配对"]
    assert len(trace["ops"]) > len(base["runtime"]["无有效配对"]["ops"])
    assert trace["grl_probe"] == [-1.0, -1.0]
    assert trace["tensors"][trace["roots"]["domain_specific"]]["producer"]
    assert all(
        t["producer"] is None or t["producer"] in {o["id"] for o in trace["ops"]}
        for t in trace["tensors"].values()
    )
    p = root / "common/modules.py"
    text = p.read_text(encoding="utf-8")
    p.write_text(
        text.replace("(h * a.unsqueeze(-1)).sum(1)", "(h * a.unsqueeze(-1)).amax(1)"),
        encoding="utf-8",
    )
    changed = build()
    assert changed["status"] == "review_required" and changed["runtime"]
    assert any(
        o["op"] == "aten.amax.default" and o["source"]["function"] == "mean_pool"
        for o in changed["runtime"]["有有效配对"]["ops"]
    )
    p.write_text(text, encoding="utf-8")
    p = root / "CIRM-FND/loss.py"
    text = p.read_text(encoding="utf-8")
    p.write_text(
        text.replace(
            '    stats["total"] = loss',
            '    stats["new_term"] = aux["u"].square().mean()\n    loss = loss + 0.05 * stats["new_term"]\n    stats["total"] = loss',
        ),
        encoding="utf-8",
    )
    changed = build()
    assert "new_term" in changed["runtime"]["有有效配对"]["roots"]
assert signature(ROOT) == original
(ROOT / "reports/model_atlas/runtime_tests.json").write_text(
    json.dumps(
        {
            "passed": True,
            "checks": [
                "two branches",
                "GRL backward probe",
                "tensor producers",
                "sum to max auto graph update",
                "new loss auto discovery",
                "semantic change retains factual trace",
                "formal sources unchanged",
            ],
        },
        indent=2,
    ),
    encoding="utf-8",
)
print("PASS runtime mutation/lineage tests")
