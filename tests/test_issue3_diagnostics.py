"""Synthetic CPU checks only; these are not fitted CIRM mechanism results."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from cirm_attempts import diagnostics as dg
from cirm_attempts.analysis import four_cell_differences, mechanism_screen, write_analysis


class DiagnosticChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.protocol = json.loads((Path(__file__).resolve().parents[1] / "reports/issue-3/probe_protocol.json").read_text())

    def tearDown(self):
        self.temp.cleanup()

    def sample(self, prefix, n=40):
        rng = np.random.default_rng(2021)
        y = np.arange(n) % 2
        d = np.arange(n) // 2 % 2
        arrays = {k: np.c_[d + rng.normal(0, .1, n), rng.normal(size=n)].astype(np.float32)
                  for k in dg.REPRESENTATIONS}
        arrays.update(sample_id=np.array([f"{prefix}-{i}" for i in range(n)]), y=y, d=d,
                      domain=np.array([f"d-{v}" for v in d]), length=np.full(n, 3),
                      role=np.array(["probe_tune" if i % 4 == 0 else "probe_fit" for i in range(n)]))
        # Ensure every domain and label cell is present in both probe partitions.
        arrays["role"] = np.where(np.arange(n) // 4 % 4 == 0, "probe_tune", "probe_fit")
        experts = rng.normal(size=(n, 5)).astype(np.float32)
        gates = np.full((n, 5), .2, dtype=np.float32)
        arrays.update(expert_logits=experts, g=gates, final_logit=(experts * gates).sum(1, keepdims=True))
        for k in range(5):
            arrays[f"expert_logit_{k}"] = experts[:, k:k + 1]
        return arrays

    def test_selection_invariant_to_order_and_cap(self):
        records = [dict(sample_id=f"s{i}", domain=f"d{i % 2}", class_id=i // 2 % 2) for i in range(800)]
        a, ar = dg.select_probe_records(records)
        b, br = dg.select_probe_records(list(reversed(records)))
        self.assertEqual(a, b)
        self.assertEqual(ar, br)
        self.assertEqual(len(a), 512)
        self.assertEqual(list(ar.values()).count("probe_tune"), 128)

    def test_cache_identity_and_target_rejection(self):
        arrays = self.sample("train")
        meta = dict(split="source_train", identity={"checkpoint_role": "best"}, domain_mapping={"d-0": 0, "d-1": 1})
        path = self.root / "cache.npz"
        first = dg.write_cache(path, arrays, meta)
        self.assertEqual(first, dg.write_cache(path, arrays, meta))
        read, _ = dg.load_cache(path)
        np.testing.assert_array_equal(read["c"], arrays["c"])
        with self.assertRaises(ValueError):
            dg.write_cache(self.root / "target.npz", arrays, dict(meta, split="target_test"))
        with self.assertRaises(RuntimeError):
            dg.write_cache(path, arrays, dict(meta, split="source_val"))

    def test_storage_reservation_precedes_artifact_creation(self):
        arrays = self.sample("train")
        path = self.root / "over_budget.npz"
        reservations = []
        def guard(extra=0):
            reservations.append(extra)
            raise RuntimeError("synthetic storage cap")
        with self.assertRaises(RuntimeError):
            dg.write_cache(path, arrays, {"split": "source_train"}, guard)
        self.assertGreater(reservations[0], sum(x.nbytes for x in arrays.values()))
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix(".npz.tmp").exists())

    def test_actual_adapter_cache_extraction_cpu(self):
        from types import SimpleNamespace
        from cirm_attempts.components import CIRMHead
        from finetune_fulltext.encoding import Documents
        class SyntheticEncoder(torch.nn.Module):
            special = 2
            def forward(self, ids):
                return Documents([torch.arange((len(x) + 2) * 8, dtype=torch.float32).reshape(-1, 8) / 50 for x in ids])
        model = torch.nn.Module()
        model.head = CIRMHead("cirm_mask_uncond_v1", num_domains=2, h=8)
        model.encoder = SyntheticEncoder()
        model.train()
        records = [dict(sample_id=f"sample-{i}", domain=f"d-{i % 2}", class_id=i % 2) for i in range(4)]
        data = SimpleNamespace(records=records, ids=[[1] * n for n in (1, 7, 3, 12)], mapping={"d-0": 0, "d-1": 1})
        identity = dict(run_id="synthetic", variant_id="cirm_mask_uncond_v1", checkpoint_role="best",
                        checkpoint_sha256="0" * 64, execution_code_ref="synthetic-test-only")
        path = self.root / "extracted.npz"
        before = {k: v.clone() for k, v in model.state_dict().items()}
        dg.extract_source_cache(model, data, path, "source_val", identity, token_budget=8)
        cache, meta = dg.load_cache(path)
        self.assertTrue(model.training)
        self.assertEqual(cache["sample_id"].tolist(), [r["sample_id"] for r in records])
        self.assertEqual(cache["hc_summary"].shape, (4, 16))
        self.assertEqual(cache["e_concat"].shape, (4, 1600))
        self.assertEqual(meta["contract"]["device"], "cpu")
        self.assertTrue(all(torch.equal(v, model.state_dict()[k]) for k, v in before.items()))
        dg.expert_diagnostics(cache)

    def test_protocol_lock_rejects_drift_without_any_fit(self):
        identity = dict(run_id="synthetic", variant_id="cirm_dual_uncond_v1", checkpoint_role="best",
                        checkpoint_sha256="0" * 64, execution_code_ref="synthetic-test-only")
        paths = []
        for split, prefix in (("source_train", "train"), ("source_val", "val")):
            path = self.root / f"{split}.npz"
            dg.write_cache(path, self.sample(prefix), dict(split=split, identity=identity,
                           domain_mapping={"d-0": 0, "d-1": 1, "missing": 2}))
            paths.append(path)
        protocol_path = self.root / "protocol.json"
        dg.write_json(protocol_path, self.protocol)
        report = dg.run_cached_diagnostics(*paths, self.root / "results", protocol_path)
        self.assertEqual(report["probe_ok"], 0)
        self.assertEqual(report["probe_rows"], 51)
        self.protocol["linear"]["max_iter"] = 1
        dg.write_json(protocol_path, self.protocol)
        with self.assertRaises(ValueError):
            dg.run_cached_diagnostics(*paths, self.root / "results", protocol_path)

    def test_linear_once_and_missing_domain(self):
        train, val = self.sample("train"), self.sample("val")
        args = (train, val, "c", "all", "linear", self.protocol, {"synthetic": True}, self.root / "fits")
        result = dg.fit_probe_once(*args, expected_domains=[0, 1])
        self.assertEqual(result["status"], "ok")
        self.assertGreater(result["balanced_accuracy"], .95)
        self.assertEqual(result, dg.fit_probe_once(*args, expected_domains=[0, 1]))
        missing = dg.fit_probe_once(train, val, "u", "all", "linear", self.protocol,
                                   {"synthetic": True}, self.root / "fits", expected_domains=[0, 1, 2])
        self.assertEqual(missing["status"], "unavailable")
        self.assertEqual(missing["missing"]["validation"], [2])

    def test_mlp_bounded_and_single_class_unavailable(self):
        train, val = self.sample("train"), self.sample("val")
        result = dg.fit_probe_once(train, val, "c", "y=0", "mlp", self.protocol,
                                   {"synthetic": True}, self.root / "mlp", expected_domains=[0, 1])
        self.assertEqual(result["status"], "ok")
        self.assertLessEqual(result["epochs"], 100)
        val["y"][:] = 0
        missing = dg.fit_probe_once(train, val, "z", "y=1", "mlp", self.protocol,
                                    {"synthetic": True}, self.root / "mlp", expected_domains=[0, 1])
        self.assertEqual(missing["status"], "unavailable")
        self.assertNotIn("balanced_accuracy", missing)

    def test_experts_oracle_and_degenerate_correlation(self):
        cache = self.sample("val")
        rows, pairs, routing = dg.expert_diagnostics(cache)
        self.assertEqual(len(rows), 14)
        self.assertEqual(len(pairs), 10)
        self.assertTrue(rows[-1]["uses_true_y_to_route"])
        self.assertAlmostEqual(sum(routing["mean_gate"]), 1, places=5)
        cache["expert_logits"][:] = 0
        cache["final_logit"][:] = 0
        rows, _, _ = dg.expert_diagnostics(cache)
        self.assertIsNone(rows[0]["logit_correlation"])

    def test_missing_results_are_not_scores(self):
        from cirm_attempts.analysis import VARIANTS
        records = [dict(run_id=f"{dataset}_{code}", variant_id=variant, dataset=dataset,
                        target_domain=target, status="not_run", reason="waiting_for_resource")
                   for dataset, target in (("weibo21", "disasters"), ("en3", "covid"))
                   for code, variant in VARIANTS.items()]
        result = write_analysis(records, {}, self.root)
        self.assertEqual(result["runs"], 8)
        self.assertTrue(all(s["status"] == "inconclusive" for s in result["screens"]))
        self.assertTrue(all(r["difference_pp"] is None for r in four_cell_differences(records)))
        self.assertEqual(len((self.root / "paired_results.csv").read_text().splitlines()), 9)
        self.assertIn("No real probe fit", (self.root / "mechanism_review.md").read_text())


if __name__ == "__main__":
    import torch
    torch.set_num_threads(2)
    unittest.main()
