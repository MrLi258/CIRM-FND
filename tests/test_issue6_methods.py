"""CPU numerical, gradient-routing and logical-batch regression checks for task revision 1."""

import hashlib
import itertools
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from cirm_attempts.adapter import forward_documents
from cirm_attempts.components import objective as legacy_objective
from cirm_attempts.issue6_methods import (
    ALPHAS, _conditional_mmd, _kernel, _squared_distances, calibration_indices,
    group_plan, kernel_scales, load_head, objective, representations, smoke_equivalence,
    replay_gradient_audit, compare_audit_forward,
)
from cirm_attempts.loader import make_initialization
from finetune_fulltext.encoding import Documents


@pytest.fixture(scope="module", autouse=True)
def bounded_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def init():
    return make_initialization(3, h=8)


def align(x, y, d, ids, q=2.):
    plan = group_plan(y.tolist(), d.tolist(), ids, 3)
    k = _kernel(_squared_distances(x), q)[0]
    return _conditional_mmd(k, x, plan, y*3+d, 3)[0]


def scalar_reference(x, y, d, ids, q):
    def mean_k(a, b):
        return torch.stack([
            sum(torch.exp(-(x[i]-x[j]).square().sum()/(2*alpha*q)) for alpha in ALPHAS)/5
            for i in a for j in b
        ]).mean()
    classes = []
    for label in (0, 1):
        groups = [[i for i in range(len(x)) if y[i] == label and d[i] == domain]
                  for domain in (0, 1, 2)]
        groups = [ii for ii in groups if len({ids[i] for i in ii}) >= 2]
        pairs = [mean_k(a, a) + mean_k(b, b) - 2*mean_k(a, b)
                 for a, b in itertools.combinations(groups, 2)]
        if pairs:
            classes.append(torch.stack(pairs).mean())
    return torch.stack(classes).mean() if classes else x.sum()*0


def test_fp64_reference_unequal_groups_repeated_ids_permutation_gradient():
    # y=0 has three valid pairs, y=1 only one. One repeated ID remains a sampled position.
    y = torch.tensor([0]*8+[1]*7)
    d = torch.tensor([0,0,0,1,1,2,2,2,0,0,1,1,1,2,2])
    ids = [str(i) for i in range(len(y))]
    ids[1], ids[-1] = ids[0], ids[-2]
    x = torch.randn((len(y), 7), generator=torch.Generator().manual_seed(5), requires_grad=True)
    ref_x = x.detach().double().requires_grad_()
    ref = scalar_reference(ref_x, y.tolist(), d.tolist(), ids, 1.75)
    val = align(x, y, d, ids, 1.75)
    torch.testing.assert_close(val.double(), ref, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(torch.autograd.grad(val, x)[0].double(),
                               torch.autograd.grad(ref, ref_x)[0], atol=1e-5, rtol=1e-4)
    p = torch.randperm(len(x), generator=torch.Generator().manual_seed(77))
    other = align(x[p], y[p], 2-d[p], [ids[i] for i in p], 1.75)
    torch.testing.assert_close(val, other)
    assert group_plan(y.tolist(), d.tolist(), ids, 3)["valid_pair_count"] == [3, 1]


def test_identical_empirical_multisets_differentiable_zero_and_missing_classes():
    x = torch.tensor([[1.,2.],[2.,4.],[1.,2.],[2.,4.]], requires_grad=True)
    d = torch.tensor([0,0,1,1])
    y = torch.zeros(4, dtype=torch.long)
    torch.testing.assert_close(align(x,y,d,list("abcd")), torch.tensor(0.), atol=1e-6,rtol=0)
    for ids, domains in [(list("aabb"),d), (list("abcd"), torch.tensor([0,0,0,1]))]:
        a = align(x,y,domains,ids)
        assert a.item() == 0
        assert not torch.autograd.grad(a,x)[0].any()


def test_calibration_selection_raw_median_and_failure():
    ids = [f"id-{i:02}" for i in range(20)] + ["id-19","extra"]
    labels, domains = [0]*21+[1], [1]*22
    selected = calibration_indices(ids,labels,domains)
    expected = sorted(set(ids[:-1]),key=lambda s:hashlib.sha256(("2021|mmd-calibration|"+s).encode()).digest())[:16]
    assert [ids[i] for i in selected] == expected + ["extra"]
    x = torch.tensor([[0.],[0.],[2.],[3.]])
    reps = {k:x.clone() for k in ("c","e_all","z")}
    record = kernel_scales(reps)["c"]
    assert record["q"] == 4 and record["unordered_pairs"] == 6
    assert record["positive_fraction"] == pytest.approx(5/6)
    assert record["sigma_squared"] == [1.,2.,4.,8.,16.]
    with pytest.raises(ValueError, match="no positive"):
        kernel_scales({**reps, "z": torch.zeros_like(x)})
    reps["e_all"][0] = torch.nan
    with pytest.raises(FloatingPointError):
        kernel_scales(reps)


def logical_batch():
    rng = torch.Generator().manual_seed(251)
    h = torch.randn((8, 14, 8), generator=rng, requires_grad=True)
    lengths = torch.tensor([12, 14, 11, 13, 12, 13, 11, 14])
    mask = torch.arange(14)[None, :] < lengths[:, None]
    return h, mask, torch.tensor([0,0,0,0,1,1,1,1]), torch.tensor([0,0,1,1,0,0,1,1]), list("abcdefgh")


def test_head_init_inference_padding_auxiliary_and_grl(init):
    h, a, y, d, ids = logical_batch()
    q = dict(c=1., e_all=20., z=3.)
    heads = [load_head(cell, 3, init, h=8) for cell in ("R0","R1","R2","R3")]
    baseline = heads[1](h, a, return_aux=True)
    old_loss, old_parts = legacy_objective(heads[1], baseline, y, d, .6)
    for head in heads:
        out = head(h, a, return_aux=True)
        torch.testing.assert_close(out.logits, baseline.logits, atol=0, rtol=0)
        torch.testing.assert_close(head(h+1e5*(~a[...,None]),a).logits, out.logits)
        if head.cell != "R1":
            head.invariant.register_forward_pre_hook(lambda *args: pytest.fail("Disabled content head ran"))
        loss, parts, _ = objective(head,out,y,d,ids,.6,q)
        cls, _, stats = objective(head,out,y,d,ids,0.,q,epoch_end=True)
        torch.testing.assert_close(cls,parts["cls"])
        assert set(stats["kernel"]) == set(q)
        if head.cell == "R1":
            torch.testing.assert_close(loss,old_loss,rtol=0,atol=0)
            torch.testing.assert_close(parts["domain_adv"],old_parts["domain_adv"])
            c = out.aux["c"]
            plain = F.cross_entropy(head.invariant(c, y, reverse=False),d)
            p = head.invariant.domain_output_layer.weight
            g = torch.autograd.grad(parts["domain_adv"], (c,p), retain_graph=True)
            regular = torch.autograd.grad(plain,(c,p),retain_graph=True)
            torch.testing.assert_close(g[0], -regular[0])
            torch.testing.assert_close(g[1], regular[1])
        elif head.cell == "R3":
            torch.testing.assert_close(parts["mmd"],sum(parts["mmd_"+k] for k in q)/3)
            blocks = dict(encoder_input=h, content=head.content_mapping.weight, domain=head.domain_mapping.weight,
                          router=head.router[0].weight, gs=head.specific[0].weight,
                          classifier=head.classifier.weight, adv=head.invariant.domain_output_layer.weight)
            for i, expert in enumerate(head.experts):
                blocks[f"e{i}"] = next(expert.parameters())
            experts = {f"e{i}" for i in range(5)}
            common = {"encoder_input","content"}
            expected = {"cls": common|experts|{"router","classifier"},
                        "domain_specific": {"encoder_input","domain","gs"}, "mmd_c": common,
                        "mmd_e_all": common|experts, "mmd_z": common|experts|{"router"}}
            for key, targets in expected.items():
                grads = torch.autograd.grad(parts[key], tuple(blocks.values()), retain_graph=True, allow_unused=True)
                observed = {k for k,g in zip(blocks,grads,strict=True) if g is not None and g.norm().item() > 0}
                assert observed == targets, (key, observed, targets)
                assert not grads[0][~a].any()


def test_microbatch_preserves_full_loss_and_parameter_gradients(init):
    h, a, y, d, ids = logical_batch()
    head = load_head("R3", 3, init, h=8)
    q = dict(c=2., e_all=50., z=3.)
    full = head(h,a,return_aux=True)
    packed = forward_documents(head,Documents([row[mask] for row,mask in zip(h,a,strict=True)]), token_budget=14)
    for k,v in representations(full).items():
        torch.testing.assert_close(representations(packed)[k],v,atol=1e-5,rtol=1e-4)
    one = objective(head,full,y,d,ids,1.,q)[0]
    several = objective(head,packed,y,d,ids,1.,q)[0]
    params = (h, *head.parameters())
    one_grad = torch.autograd.grad(one,params,allow_unused=True)
    several_grad = torch.autograd.grad(several,params,allow_unused=True)
    torch.testing.assert_close(one,several,atol=1e-5,rtol=1e-4)
    for a_grad,b_grad in zip(one_grad,several_grad,strict=True):
        if a_grad is None:
            assert b_grad is None
        else:
            torch.testing.assert_close(a_grad,b_grad,atol=1e-5,rtol=1e-4)
    # Every execution microbatch in this test has one document/zero valid pairs.
    assert align(full.aux["c"], y,d,ids).item() > 1e-5


def test_real_smoke_reference_path_on_cpu(init):
    h,a,y,d,ids = logical_batch()
    model = SimpleNamespace(head=load_head("R3",3,init,h=8))
    docs = Documents([row[mask] for row,mask in zip(h,a,strict=True)])
    out = forward_documents(model.head,docs,token_budget=14)
    q = dict(c=2.,e_all=50.,z=3.)
    loss,parts,_ = objective(model.head,out,y,d,ids,1.,q)
    record = smoke_equivalence(model,docs,out,parts,y,d,ids,q)
    assert set(record["full_logical_mmd"]) == set(q)
    assert record["downstream_checkpoint_replay"]["bce"]["max_abs"] == 0.
    assert all(p.grad is None for p in model.head.parameters())
    loss.backward()


def test_replayed_full_logical_gradients_and_dropout_stream(init):
    h,a,y,d,ids = logical_batch()
    model = torch.nn.Module()
    model.head = load_head("R3",3,init,h=8)
    model.encoder = torch.nn.Module()
    model.encoder.encoder = torch.nn.Module()
    model.encoder.encoder.encoder = torch.nn.Module()
    last = torch.nn.Sequential(torch.nn.Linear(8,8),torch.nn.Dropout(.2))
    model.encoder.encoder.encoder.layer=torch.nn.ModuleList([last])
    q = dict(c=2.,e_all=50.,z=3.)
    def forward_parts():
        out=model.head(last(h),a,return_aux=True)
        _, parts, _=objective(model.head,out,y,d,ids,1.,q)
        return out, parts
    state = torch.get_rng_state()
    norms,reference = replay_gradient_audit(model,forward_parts)
    assert torch.equal(torch.get_rng_state(),state)
    assert all(p.grad is None for p in model.parameters())
    out,parts=forward_parts()
    assert compare_audit_forward(out,parts,reference) == {}
    after_once=torch.get_rng_state().clone()
    losses={k:parts[k] for k in ("cls","domain_specific","mmd_c","mmd_e_all","mmd_z")}
    losses["weighted_aux"]=parts["weighted_domain_specific"]+parts["weighted_mmd"]
    for component, loss in losses.items():
        for name, block in {"encoder_last":last,"content_mapping":model.head.content_mapping,
                           "router":model.head.router,"expert_0":model.head.experts[0]}.items():
            grads=torch.autograd.grad(loss,tuple(block.parameters()),retain_graph=True,allow_unused=True)
            active=[g.norm() for g in grads if g is not None]
            if active:
                assert norms[component][name] == pytest.approx(torch.stack(active).norm().item(),abs=1e-6)
            else:
                assert name not in norms[component]
    parts["total"].backward()
    assert torch.equal(torch.get_rng_state(),after_once)
    with pytest.raises(RuntimeError,match="dropout"):
        out2,parts2=forward_parts()
        compare_audit_forward(out2,parts2,reference)
