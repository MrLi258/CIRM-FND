"""Isolated-copy regression tests. Never edit research source or use real data/GPU."""

import json, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path
from build_model_atlas import tracked, signature, atom

ROOT = Path(__file__).resolve().parents[1]
RESULTS = []


def check(name, condition):
    assert condition, name
    RESULTS.append(name)
    print("PASS", name, flush=True)


def main():
    original = signature(ROOT)
    with tempfile.TemporaryDirectory(prefix="cirm-atlas-test-") as folder:
        root = Path(folder)
        for rel in tracked(ROOT) + ["tools/model-atlas/adapter-baseline.json"]:
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / rel, dst)

        def run():
            p = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts/build_model_atlas.py"),
                    "--root",
                    str(root),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            return json.loads(
                (root / "docs/architecture/interactive/model.json").read_text(
                    encoding="utf-8"
                )
            )

        model = root / "CIRM-FND/model.py"
        loss = root / "CIRM-FND/loss.py"
        model_text = model.read_text(encoding="utf-8")
        loss_text = loss.read_text(encoding="utf-8")
        base = run()
        check(
            "baseline CPU probe",
            base["status"] == "verified"
            and base["probe"]["optimizer_steps"] == 0
            and base["probe"]["device"] == "cpu",
        )
        connections = {x["id"]: set(x["connected"]) for x in base["losses"]}
        check(
            "six loss gradient paths",
            connections
            == {
                "cls": {"mask_net", "router", "experts", "classifier"},
                "domain_specific": {"mask_net", "specific"},
                "domain_adv": {"mask_net", "invariant"},
                "route": {"mask_net", "router"},
                "prediction": {"mask_net", "router", "experts", "classifier"},
                "specialization": {"mask_net", "router"},
            },
        )
        model.write_text(
            model_text.replace("mlp(h, 128, 5)", "mlp(h, 128, 3)").replace(
                "range(5)", "range(3)"
            ),
            encoding="utf-8",
        )
        changed = run()
        check(
            "expert count and tensor shapes automatically update",
            changed["status"] == "verified"
            and changed["experts"] == 3
            and changed["shapes"]["g"] == [4, 3]
            and changed["shapes"]["e"] == [4, 3, 320],
        )
        model.write_text(model_text + "\n# test comment\n", encoding="utf-8")
        commented = run()
        check(
            "comment rebuild keeps semantic approval",
            commented["status"] == "verified"
            and commented["signature"] != base["signature"],
        )
        model.write_text(
            model_text.replace("hc = mask * h", "hc = (mask * h) * 0.9"),
            encoding="utf-8",
        )
        changed = run()
        check(
            "forward semantics require review", changed["status"] == "review_required"
        )
        model.write_text(model_text, encoding="utf-8")
        loss.write_text(loss_text + "\nnew_objective_version = 2\n", encoding="utf-8")
        check("loss semantics require review", run()["status"] == "review_required")
        loss.write_text(loss_text, encoding="utf-8")
        added = root / "CIRM-FND/new_module.py"
        added.write_text("class NewModule: pass\n", encoding="utf-8")
        check("new module file is detected", run()["status"] == "review_required")
        added.unlink()
        model.write_text(
            model_text.replace("mlp(h, 128, 5)", "mlp(h, 128, 3)"), encoding="utf-8"
        )
        failed = run()
        check(
            "shape errors invalidate snapshot",
            failed["status"] == "failed" and "error" in failed,
        )
        model.write_text(model_text, encoding="utf-8")
        server = subprocess.Popen(
            [
                sys.executable,
                "-B",
                str(ROOT / "scripts/serve_model_atlas.py"),
                "--root",
                str(root),
                "--port",
                "8877",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        def status():
            with urllib.request.urlopen(
                "http://127.0.0.1:8877/api/status", timeout=3
            ) as response:
                return json.load(response)

        def wait(predicate):
            end = time.monotonic() + 90
            while time.monotonic() < end:
                try:
                    s = status()
                    if predicate(s):
                        return s
                except OSError:
                    pass
                time.sleep(0.2)
            raise TimeoutError("watcher did not reach expected state")

        try:
            first = wait(
                lambda s: s["model_status"] == "verified"
                and not s["building"]
                and not s["stale"]
            )
            duplicate = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "scripts/serve_model_atlas.py"),
                    "--root",
                    str(root),
                    "--port",
                    "8877",
                ],
                capture_output=True,
                timeout=10,
            )
            check(
                "duplicate watcher cannot bind occupied port",
                duplicate.returncode != 0 and status()["watching"],
            )
            model.write_text(
                model_text.replace("mlp(h, 128, 5)", "mlp(h, 128, 3)").replace(
                    "range(5)", "range(3)"
                ),
                encoding="utf-8",
            )
            check("live watcher immediately reports stale", status()["stale"])
            fresh = wait(
                lambda s: s["generated_signature"] != first["generated_signature"]
                and s["model_status"] == "verified"
                and not s["stale"]
                and not s["building"]
            )
            with urllib.request.urlopen("http://127.0.0.1:8877/api/model") as response:
                live = json.load(response)
            check(
                "live watcher rebuilds in fresh process",
                live["experts"] == 3 and fresh["watching"],
            )
            try:
                urllib.request.urlopen(
                    "http://127.0.0.1:8877/api/source?path=../../secret"
                )
            except urllib.error.HTTPError as error:
                check("source endpoint rejects traversal", error.code == 403)
        finally:
            server.terminate()
            server.wait(timeout=10)
    check("research sources unchanged", signature(ROOT) == original)
    atom(
        ROOT / "reports/model_atlas/backend_tests.json",
        {"passed": len(RESULTS), "tests": RESULTS, "source_signature": original},
    )


if __name__ == "__main__":
    main()
