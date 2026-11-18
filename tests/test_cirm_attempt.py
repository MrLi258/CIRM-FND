"""Issue #3 relevant CPU risks. Run with --report-dir for auditable JSON output."""

import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cirm_attempts import components as c
from cirm_attempts.adapter import Documents, forward_documents
from cirm_attempts.loader import (checkpoint_identity, initialization_summary, load_checked_state,
                                  load_variant, make_initialization, source_identity, tensor_digest)

torch.set_num_threads(2)
ATOL, RTOL = 2e-5, 1e-3  # declared before any comparisons: FP32 convolution/reduction order
OBSERVATIONS = {}


def assert_close(left, right):
    torch.testing.assert_close(left, right, atol=ATOL, rtol=RTOL)


def legacy_model(h=16, domains=3):
    old = {key: sys.modules.get(key) for key in ("common", "common.modules")}
    sys.modules["common"] = types.ModuleType("common")
    sys.modules["common.modules"] = c._module
    try:
        path = c.ARCHIVED_MODULES_PATH.parents[1] / "CIRM-FND/model.py"
        spec = importlib.util.spec_from_file_location("cirm_attempts._legacy_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Model(h=h, num_domains=domains)
    finally:
        for key, val in old.items():
            if val is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = val


def example(h=16):
    torch.manual_seed(83)
    lengths = [2, 13, 1, 7]
    documents = [torch.randn(n, h) for n in lengths]
    padded = pad_sequence(documents, batch_first=True)
    mask = torch.arange(13)[None] < torch.tensor(lengths)[:, None]
    return documents, padded, mask, torch.tensor([0, 1, 0, 1]), torch.tensor([0, 1, 2, 0])


class ImplementationChecks(unittest.TestCase):
    def test_full_dimension_capacity_and_initialization(self):
        init = make_initialization(8, h=768)
        self.assertEqual(sum(v.numel() for v in init["mask"].values()), 98561)
        self.assertEqual(sum(v.numel() for v in init["dual"].values()), 1181184)
        self.assertEqual(sum(v.numel() for v in init["dual"].values()) - sum(v.numel() for v in init["mask"].values()), 1082623)
        a = load_variant("cirm_mask_uncond_v1", 8, init)
        d = load_variant("cirm_dual_cond_v1", 8, init)
        for name, value in init["common"].items():
            self.assertTrue(torch.equal(a.state_dict()[name], d.state_dict()[name]))
        x = torch.randn(3, 768)
        assert_close(a.invariant(x), d.invariant(x, torch.tensor([0, 1, 0])))
        for key in ("weight", "bias"):
            self.assertTrue(torch.equal(init["common"]["invariant.domain_input_layers.0." + key],
                                        init["common"]["invariant.domain_input_layers.1." + key]))
        with torch.no_grad():
            for model in (a, d):
                output = model.forward_from_hidden(torch.randn(1, 2, 768), torch.ones(1, 2, dtype=torch.bool), True)
                self.assertEqual(output.aux["e"].shape, (1, 5, 320))
                self.assertTrue(torch.isfinite(output.logits).all())
        OBSERVATIONS["full_dimension_initialization"] = initialization_summary(init)
        OBSERVATIONS["capacity"] = dict(mask=98561, dual=1181184, added=1082623)

    def test_shapes_padding_single_label_inference(self):
        for variant in c.VARIANTS:
            model = load_variant(variant, 3, h=16)
            for length in (1, 2, 7, 13):
                h = torch.randn(1, length, 16)
                a = torch.ones(1, length, dtype=torch.bool)
                output = model.forward_from_hidden(h, a, True)
                self.assertEqual(output.logits.shape, (1,))
                for key, shape in dict(c=(1, 16), u=(1, 16), g=(1, 5), e=(1, 5, 320), z=(1, 320), hc_summary=(1, 32)).items():
                    self.assertEqual(output.aux[key].shape, shape)
                padded = model.forward_from_hidden(F.pad(h, (0, 0, 0, 17), value=41), F.pad(a, (0, 17)), True)
                for key in output.aux:
                    assert_close(output.aux[key], padded.aux[key])
                assert_close(output.logits, padded.logits)
                for label in (0, 1):
                    loss, _ = c.objective(model, output, torch.tensor([label]), torch.tensor([1]))
                    self.assertTrue(torch.isfinite(loss))
                assert_close(model.forward_from_hidden(h, a).logits, output.logits)
                with self.assertRaises(TypeError):
                    model.forward_from_hidden(h, a, y=torch.tensor([0]), d=torch.tensor([1]))

    def test_ragged_order_loss_and_gradients(self):
        errors = {}
        for variant in c.VARIANTS:
            docs, h, a, y, d = example()
            packed_model = load_variant(variant, 3, h=16)
            padded_model = copy.deepcopy(packed_model)
            docs = [v.requires_grad_() for v in docs]
            h.requires_grad_()
            packed = forward_documents(packed_model, Documents(docs), token_budget=20)
            padded = padded_model.forward_from_hidden(h, a, True)
            assert_close(packed.logits, padded.logits)
            for key in packed.aux:
                assert_close(packed.aux[key], padded.aux[key])
            lp, _ = c.objective(packed_model, packed, y, d)
            lf, _ = c.objective(padded_model, padded, y, d)
            assert_close(lp, lf)
            lp.backward()
            lf.backward()
            for v, row in zip(docs, h.grad):
                assert_close(v.grad, row[:len(v)])
            max_grad = 0.
            for (name, p), (name2, q) in zip(packed_model.named_parameters(), padded_model.named_parameters()):
                self.assertEqual(name, name2)
                if p.grad is None:
                    self.assertIsNone(q.grad)
                else:
                    assert_close(p.grad, q.grad)
                    max_grad = max(max_grad, float((p.grad - q.grad).abs().max()))
            errors[variant] = dict(logit_max_abs=float((packed.logits - padded.logits).abs().max().detach()),
                                   loss_abs=float((lp - lf).abs().detach()), parameter_grad_max_abs=max_grad)
        OBSERVATIONS["ragged_padded"] = errors

    def test_legacy_A_equivalence(self):
        torch.manual_seed(2021)
        legacy = legacy_model()
        model = load_variant("cirm_mask_uncond_v1", 3, h=16)
        _, h, a, y, d = example()
        h0, h1 = h.clone().requires_grad_(), h.clone().requires_grad_()
        old = legacy.forward_from_hidden(h0, a, True)
        new = model.forward_from_hidden(h1, a, True)
        for key in ("c", "u", "g", "e", "z"):
            assert_close(old.aux[key], new.aux[key])
        assert_close(old.logits, new.logits)
        original = (F.binary_cross_entropy_with_logits(old.logits, y.float()) +
                    0.1 * F.cross_entropy(legacy.specific(old.aux["u"]), d) +
                    0.1 * F.cross_entropy(legacy.invariant(c.grl(old.aux["c"])), d))
        current, _ = c.objective(model, new, y, d)
        assert_close(original, current)
        original.backward()
        current.backward()
        assert_close(h0.grad, h1.grad)
        mapping = {"invariant.0.": "invariant.domain_input_layers.0.",
                   "invariant.2.": "invariant.domain_output_layer."}
        new_params = dict(model.named_parameters())
        for key, param in legacy.named_parameters():
            translated = key
            for src, dest in mapping.items():
                translated = translated.replace(src, dest)
            assert_close(param.grad, new_params[translated].grad)
        self.assertEqual(float(model.invariant.domain_input_layers[1].weight.grad.abs().sum()), 0.)
        OBSERVATIONS["legacy_A"] = dict(comparator="archived disentangled_moe objective, not full",
                                          loss_abs=float((original-current).abs().detach()),
                                          input_grad_max_abs=float((h0.grad-h1.grad).abs().max()))

    def test_disabled_paths_no_rng_and_invalid_inputs(self):
        for variant in c.VARIANTS:
            model = load_variant(variant, 3, h=16)
            _, h, a, y, d = example()
            before = torch.random.get_rng_state().clone()
            output = model.forward_from_hidden(h, a, True)
            c.objective(model, output, y, d)
            self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
            with self.assertRaisesRegex(ValueError, "counterfactual"):
                c.CIRMHead(variant, 3, h=16, counterfactual=True)
            with self.assertRaises(ValueError):
                forward_documents(model, Documents([]))
            with self.assertRaises(ValueError):
                model.forward_from_hidden(h, torch.zeros_like(a), True)
            with self.assertRaises(ValueError):
                c.objective(model, output, y, torch.full_like(d, -1))
        OBSERVATIONS["closed_paths"] = "No donor/alpha/perturbation/consistency/specialization code; CPU RNG unchanged"

    def test_initialization_rng_checkpoint_and_parameter_uniqueness(self):
        before = torch.random.get_rng_state().clone()
        init = make_initialization(3, h=16)
        a = load_variant("cirm_mask_uncond_v1", 3, init, h=16)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        identity = checkpoint_identity(a.variant_id, {"batch_size": 32, "seed": 2021})
        payload = dict(identity=identity, head=a.state_dict())
        load_checked_state(a, payload, identity)
        for field in ("variant_id", "config_sha256", "source"):
            bad = copy.deepcopy(identity)
            bad[field] = "mismatch"
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                load_checked_state(a, payload, bad)
        for variant in c.VARIANTS:
            m = load_variant(variant, 3, init, h=16)
            names = list(m.named_parameters(remove_duplicate=False))
            self.assertEqual(len(names), len({id(p) for _, p in names}))
            self.assertTrue(all(p.requires_grad for _, p in names))
            self.assertEqual(Path(m.actual_module_file), ROOT / "CIRM-FND/variants" / variant / "model.py")

    def test_sparse_class_backward_and_conditional_selection(self):
        for variant in ("cirm_mask_cond_v1", "cirm_dual_cond_v1"):
            model = load_variant(variant, 3, h=16)
            _, h, a, _, d = example()
            for label in (0, 1):
                model.zero_grad(set_to_none=True)
                output = model.forward_from_hidden(h, a, True)
                loss, _ = c.objective(model, output, torch.full((4,), label), d)
                loss.backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
                inactive = model.invariant.domain_input_layers[1-label]
                self.assertEqual(float(inactive.weight.grad.abs().sum()), 0.)
                self.assertEqual(float(inactive.bias.grad.abs().sum()), 0.)
            with torch.no_grad():
                model.invariant.domain_input_layers[1].weight.add_(0.4)
                model.invariant.domain_input_layers[1].bias.add_(0.2)
            x = torch.randn(4, 16)
            self.assertGreater(float((model.invariant(x, torch.zeros(4, dtype=torch.long)) -
                                      model.invariant(x, torch.ones(4, dtype=torch.long))).abs().sum()), 0.)

    def test_actual_runner_optimizer_registration_and_recipe(self):
        from cirm_attempts.runner import optimizer
        model = nn.Module()
        model.encoder = nn.Sequential(nn.Linear(16, 16), nn.LayerNorm(16))
        model.head = load_variant("cirm_dual_cond_v1", 3, h=16)
        cfg = dict(encoder_lr=2e-5, lr=3e-4, weight_decay=0.01)
        opt = optimizer(model, cfg)
        params = [p for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(params), len({id(p) for p in params}))
        self.assertEqual({id(p) for p in params}, {id(p) for p in model.parameters() if p.requires_grad})
        names = {id(p): name for name, p in model.named_parameters()}
        for group in opt.param_groups:
            self.assertEqual(group["betas"], (0.9, 0.999))
            self.assertEqual(group["eps"], 1e-8)
            self.assertTrue(group["fused"])
            for p in group["params"]:
                name = names[id(p)]
                self.assertEqual(group["lr"], 2e-5 if name.startswith("encoder.") else 3e-4)
                self.assertEqual(group["weight_decay"], .01 if p.ndim >= 2 and not name.endswith("bias") else 0.)
        OBSERVATIONS["optimizer"] = dict(parameters_registered=len(params), unique=True,
            encoder_lr=2e-5, head_lr=3e-4, weight_decay=.01, bias_and_one_dimensional_decay=0.,
            betas=[.9, .999], eps=1e-8, fused=True, cpu_optimizer_step_executed=False)


class GradientChecks(unittest.TestCase):
    def test_direct_paths_across_non_degenerate_inputs(self):
        measured = []
        expected = {
            "cls": {"encoder", "content_mapping", "router", "experts", "classifier"},
            "domain_specific": {"encoder", "domain_mapping", "specific"},
            "domain_adv": {"encoder", "content_mapping", "invariant"},
        }
        for seed in (5, 17, 91):
            for variant in ("cirm_dual_uncond_v1", "cirm_dual_cond_v1"):
                torch.manual_seed(seed)
                encoder = nn.Linear(16, 16)
                model = load_variant(variant, 3, h=16, seed=seed)
                _, h, a, y, d = example()
                output = model.forward_from_hidden(encoder(h), a, True)
                _, stats = c.objective(model, output, y, d)
                groups = {"encoder": encoder, **dict(model.named_children())}
                for loss_name, wanted in expected.items():
                    values = {}
                    all_params = [p for group in groups.values() for p in group.parameters()]
                    grads = torch.autograd.grad(stats[loss_name], all_params, retain_graph=True, allow_unused=True)
                    offset = 0
                    for name, group in groups.items():
                        count = len(list(group.parameters()))
                        subset = grads[offset:offset+count]
                        values[name] = sum(float(g.abs().sum()) for g in subset if g is not None)
                        offset += count
                        if name in wanted:
                            self.assertGreater(values[name], 1e-9, (seed, variant, loss_name, name))
                        else:
                            self.assertEqual(values[name], 0., (seed, variant, loss_name, name))
                    measured.append(dict(seed=seed, variant_id=variant, loss=loss_name, gradient_l1=values))
        OBSERVATIONS["gradient_paths"] = measured

    def test_grl_representation_reversal_head_normal_direction(self):
        result = []
        for conditional in (False, True):
            torch.manual_seed(51)
            head = c.ConditionalDomainHead(c.mlp(16, 128, 3), conditional)
            x = torch.randn(6, 16, requires_grad=True)
            y = torch.tensor([0, 1, 1, 0, 1, 0])
            d = torch.tensor([0, 1, 2, 2, 1, 0])
            params = list(head.parameters())
            normal = F.cross_entropy(head(x, y, reverse=False), d)
            reversed_ = F.cross_entropy(head(x, y, reverse=True), d)
            gn = torch.autograd.grad(normal, [x] + params)
            gr = torch.autograd.grad(reversed_, [x] + params)
            assert_close(gn[0], -gr[0])
            self.assertGreater(float(gn[0].norm()), 0)
            for n, r in zip(gn[1:], gr[1:]):
                assert_close(n, r)
            result.append(dict(conditional=conditional, input_gradient_norm=float(gn[0].norm()),
                               reversal_max_abs=float((gn[0]+gr[0]).abs().max()),
                               head_gradient_max_abs=max(float((n-r).abs().max()) for n,r in zip(gn[1:],gr[1:]))))
        OBSERVATIONS["grl"] = result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromTestCase(ImplementationChecks),
                                unittest.defaultTestLoader.loadTestsFromTestCase(GradientChecks)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.report_dir:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        failures = [{"test": str(test), "traceback": msg} for test, msg in result.failures + result.errors]
        common = dict(recorded_at=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
                      passed=result.wasSuccessful(), command="python tests/test_cirm_attempt.py --report-dir reports/issue-3",
                      environment=dict(torch=torch.__version__, python=sys.version, device="cpu", threads=2, dtype="float32"),
                      tolerance=dict(atol=ATOL, rtol=RTOL), tests_run=result.testsRun, failures=failures,
                      actual_source={variant: source_identity(variant) for variant in c.VARIANTS},
                      test_source={str(Path(__file__).resolve()): hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                      runner_source={str(ROOT / "cirm_attempts/runner.py"):
                                     hashlib.sha256((ROOT / "cirm_attempts/runner.py").read_bytes()).hexdigest()},
                      limitations=["Synthetic CPU FP32; encoder replaced by a differentiable Linear for gradient-path checks",
                                   "Small h=16 for extensive gradients; h=768 initialization, capacity and short forward checked",
                                   "Real tokenizer/encoder/data, GPU BF16, smoke and formal training are separate acceptance gates"])
        implementation = {**common, "observations": {k:v for k,v in OBSERVATIONS.items() if k not in ("gradient_paths", "grl")}}
        gradients = {**common, "observations": {k:v for k,v in OBSERVATIONS.items() if k in ("gradient_paths", "grl", "legacy_A", "ragged_padded")}}
        for filename, data in (("implementation_checks.json", implementation), ("gradient_checks.json", gradients)):
            (args.report_dir / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
