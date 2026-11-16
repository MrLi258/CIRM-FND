"""CPU-only executable structure/gradient audit; never trains or reads real datasets."""

import ast, argparse, hashlib, json, os, sys, datetime, traceback, tempfile
from pathlib import Path

TRACKED = [
    "CIRM-FND/model.py",
    "CIRM-FND/loss.py",
    "CIRM-FND/configs/formal.yaml",
    "common/modules.py",
    "common/losses.py",
    "common/training.py",
    "common/data.py",
    "common/registry.py",
    "common/objectives.py",
    "pretrained/zh/config.json",
]


def digest(b):
    return hashlib.sha256(b).hexdigest()


def tracked(root):
    return sorted(
        set(TRACKED)
        | {
            p.relative_to(root).as_posix()
            for folder in ("common", "CIRM-FND")
            for p in (root / folder).rglob("*.py")
            if "__pycache__" not in p.parts
        }
    )


def hashes(root):
    return {
        p: digest((root / p).read_bytes()) if (root / p).exists() else "MISSING"
        for p in tracked(root)
    }


def signature(root):
    return digest(json.dumps(hashes(root), sort_keys=True).encode())


def normalized(path):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))

    class Normalize(ast.NodeTransformer):
        numeric = False

        def visit_FunctionDef(self, node):
            old = self.numeric
            self.numeric = node.name == "__init__"
            node = self.generic_visit(node)
            self.numeric = old
            return node

        def visit_Constant(self, node):
            if self.numeric and type(node.value) in (int, float):
                return ast.copy_location(
                    ast.Constant(value="NUMERIC_ARCHITECTURE_VALUE"), node
                )
            return node

    tree = Normalize().visit(tree)
    for n in ast.walk(tree):
        if (
            isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef))
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
            and isinstance(n.body[0].value.value, str)
        ):
            n.body.pop(0)
    return digest(ast.dump(tree, include_attributes=False).encode())


def semantics(root):
    return {
        p: normalized(root / p)
        for p in tracked(root)
        if p.endswith(".py") and (root / p).exists()
    }


def atom(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def locate(root, path, name):
    t = ast.parse((root / path).read_text(encoding="utf-8-sig"))
    return next(
        (
            n.lineno
            for n in ast.walk(t)
            if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name
        ),
        1,
    )


LOSS_SPECS = [
    (
        "cls",
        "真假分类",
        r"\mathcal L_{cls}=\mathrm{mean}\,\mathrm{BCEWithLogits}(\ell,y)",
        "真假标签约束预测。",
        "inference",
    ),
    (
        "domain_specific",
        "保留领域信息",
        r"\mathcal L_s=\mathrm{CE}(D_s(u),d)",
        "让领域相关分支辨认源域。",
        "training",
    ),
    (
        "domain_adv",
        "抑制领域信息",
        r"\mathcal L_a=\mathrm{CE}(D_c(\mathrm{GRL}(c)),d)",
        "领域头最小化CE；GRL使传向内容分支的梯度变号。这是优化目标，不代表已经实现领域不变。",
        "training",
    ),
    (
        "route",
        "路由一致性",
        r"\mathcal L_r=\mathrm{mean}_{i\in V}\,\mathrm{JS}(\mathrm{sg}(g_i),g_i^{\prime})",
        "只在有效donor配对上比较路由，clean分支作为停止梯度参照。",
        "intervention",
    ),
    (
        "prediction",
        "预测一致性",
        r"\mathcal L_p=\mathrm{mean}_{i\in V}\,\mathrm{JS}(\mathrm{sg}(P_i),P_i^{\prime})",
        "扰动侧的预测与clean参照一致；共享参数仍有梯度。",
        "intervention",
    ),
    (
        "specialization",
        "专家专门化",
        r"\mathcal L_{sp}=\mathrm{mean}_i H(g_i)-H(\mathrm{mean}_i g_i)",
        "同时描述样本选择与整体门控分布；允许负值，不保证专家已经形成有效分工。",
        "inference",
    ),
]


def build(root, baseline):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(root))
    import torch, yaml
    from common.registry import build as make, load_component

    torch.set_num_threads(2)
    torch.manual_seed(7)
    cfg = yaml.safe_load(
        (root / "CIRM-FND/configs/formal.yaml").read_text(encoding="utf-8-sig")
    )
    current = semantics(root)
    reviewed = json.loads(baseline.read_text(encoding="utf-8"))
    changes = [
        p
        for p in set(current) | set(reviewed["semantic_hashes"])
        if current.get(p) != reviewed["semantic_hashes"].get(p)
    ]
    supported_cfg = set(reviewed["config_keys"])
    unknown = set(cfg) - supported_cfg
    alerts = [f"计算语义发生变化，需要审核说明：{p}" for p in changes] + [
        f"未识别配置字段：{k}" for k in sorted(unknown)
    ]
    expected_losses = {x[0] for x in LOSS_SPECS if x[0] != "cls"}
    if set(cfg.get("loss", {})) != expected_losses:
        alerts.append("损失配置字段变化，需要审核总目标适配。")
    encoder = json.loads((root / "pretrained/zh/config.json").read_text())
    if int(cfg["h"]) != encoder["hidden_size"]:
        alerts.append("配置h与本地预训练编码器hidden_size不一致。")
    if (
        cfg.get("profile") != "matched_frozen_v1"
        or cfg.get("cache_mode") != "frozen_token"
    ):
        alerts.append(
            "当前解释仅适配 matched_frozen_v1 / frozen_token；此配置需要新适配。"
        )
    model = make(cfg).cpu().eval()
    b = 4
    l = min(17, int(cfg["max_length"]))
    h = int(cfg["h"])
    initial_parameters = {
        name: p.detach().clone() for name, p in model.named_parameters()
    }
    x = torch.randn(b, l, h)
    a = torch.ones(b, l, dtype=torch.long)
    a[-1, -2:] = 0

    def shape(v):
        if torch.is_tensor(v):
            return list(v.shape)
        if isinstance(v, (tuple, list)):
            return [shape(z) for z in v]
        if isinstance(v, dict):
            return {k: shape(z) for k, z in v.items()}
        return type(v).__name__

    trace = {}
    handles = []
    for name, module in model.named_modules():
        if name and not list(module.children()):

            def hook(m, i, o, n=name):
                trace[n] = {"input": shape(i), "output": shape(o)}

            handles.append(module.register_forward_hook(hook))
    output = model.forward_from_hidden(x, a, True)
    for handle in handles:
        handle.remove()
    aux = {k: shape(v) for k, v in output.aux.items()}
    aux["H"] = list(x.shape)
    aux["logits"] = shape(output.logits)
    tree = []
    for name, m in model.named_modules():
        if not name:
            continue
        attrs = {
            k: getattr(m, k)
            for k in (
                "in_features",
                "out_features",
                "in_channels",
                "out_channels",
                "kernel_size",
                "output_dim",
                "kernels",
                "p",
                "negative_slope",
            )
            if hasattr(m, k)
        }
        tree.append(
            dict(
                path=name,
                type=type(m).__name__,
                parameters=sum(p.numel() for p in m.parameters(recurse=False)),
                attributes=attrs,
                **trace.get(name, {}),
            )
        )
    loss_module = load_component(cfg["model_id"], "loss")
    loss_module.scalar_statistics = lambda stats: stats
    y = torch.tensor([0, 0, 1, 1])
    domains = torch.tensor([0, 1, 0, 1])
    if int(cfg["num_domains"]) < 2:
        raise ValueError("CIRM 配对检查至少需要2个源域")
    _, stats = loss_module.objective(
        model,
        x,
        a,
        y,
        domains,
        cfg,
        torch.Generator().manual_seed(8),
        torch.Generator().manual_seed(9),
        scale=1.0,
    )
    named = list(model.named_parameters())
    losses = []
    for key, title, formula, purpose, view in LOSS_SPECS:
        if key not in stats:
            continue
        term = stats[key]
        connected = set()
        nonzero = set()
        if not torch.isfinite(term).all():
            raise ValueError(f"非有限损失值：{key}")
        if torch.is_tensor(term) and term.requires_grad:
            grads = torch.autograd.grad(
                term, [p for _, p in named], retain_graph=True, allow_unused=True
            )
            for (name, p), g in zip(named, grads):
                if g is not None:
                    connected.add(name.split(".")[0])
                    if torch.count_nonzero(g).item():
                        nonzero.add(name.split(".")[0])
        losses.append(
            dict(
                id=key,
                title=title,
                formula=formula,
                purpose=purpose,
                view=view,
                weight=1 if key == "cls" else cfg["loss"][key],
                connected=sorted(connected),
                nonzero=sorted(nonzero),
                value=float(term.detach()),
                shape=shape(term),
                source={
                    "path": "CIRM-FND/loss.py",
                    "line": locate(root, "CIRM-FND/loss.py", "objective"),
                },
            )
        )
    required = {"mask", "hc", "hs", "c", "u", "g", "e", "z"}
    if not all(
        torch.equal(initial_parameters[name], p.detach())
        for name, p in model.named_parameters()
    ):
        raise RuntimeError("结构检查意外修改了模型参数")
    if not required.issubset(aux):
        alerts.append("前向aux结构变化；需要更新节点语义适配。")
    if cfg.get("unmasked_expert_input") or cfg.get("unmasked_router_input"):
        alerts.append("此视图使用完整模型输入路径；unmasked消融路径需审核适配。")
    from atlas_runtime import capture

    runtime = {}
    for scene, ds in (
        ("有有效配对", domains),
        ("无有效配对", torch.zeros_like(domains)),
    ):
        runtime[scene] = capture(model, loss_module.objective, cfg, (x, a, y, ds), root)
    captured = runtime["有有效配对"]
    assert (
        abs(
            captured["tensors"][captured["roots"]["total"]]["values"][0]
            - float(stats["total"].detach())
        )
        < 1e-6
    ), "runtime trace changed objective"
    assert all(
        torch.equal(initial_parameters[n], p.detach())
        for n, p in model.named_parameters()
    ), "trace changed parameters"
    return dict(
        runtime=runtime,
        schema_version=1,
        signature=signature(root),
        hashes=hashes(root),
        generated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        status="review_required" if alerts else "verified",
        alerts=alerts,
        config=cfg,
        probe={
            "batch": b,
            "length": l,
            "device": "cpu",
            "synthetic": True,
            "optimizer_steps": 0,
            "note": "合成CPU前向与逐损失autograd连接检查；不是训练、真实数据smoke或泛化验证。",
        },
        shapes=aux,
        modules=tree,
        losses=losses,
        experts=len(model.experts),
        parameters=sum(p.numel() for p in model.parameters()),
        encoder=json.loads((root / "pretrained/zh/config.json").read_text()),
        source_locations={
            k: {"path": p, "line": locate(root, p, n)}
            for k, p, n in [
                ("model", "CIRM-FND/model.py", "forward_from_hidden"),
                ("mask", "CIRM-FND/model.py", "__init__"),
                ("expert", "common/modules.py", "TextCNN"),
                ("loss", "CIRM-FND/loss.py", "objective"),
                ("perturb", "CIRM-FND/loss.py", "perturb"),
                ("donor", "CIRM-FND/loss.py", "donors"),
                ("grl", "common/modules.py", "GradientReverse"),
            ]
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    root = args.root.resolve()
    output = args.output or root / "docs/architecture/interactive/model.json"
    baseline = args.baseline or root / "tools/model-atlas/adapter-baseline.json"
    start = signature(root)
    try:
        # Never trust timestamp/size based .pyc caches after rapid same-size edits.
        with tempfile.TemporaryDirectory(prefix="atlas-bytecode-") as bytecode:
            sys.dont_write_bytecode = True
            sys.pycache_prefix = bytecode
            obj = build(root, baseline)
        if signature(root) != start:
            raise RuntimeError("检查期间源码发生变化，请重新生成")
    except Exception as e:
        obj = {
            "schema_version": 1,
            "signature": start,
            "status": "failed",
            "alerts": [str(e)],
            "error": traceback.format_exc(),
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
    atom(output, obj)
    print(
        json.dumps(
            {k: obj[k] for k in ("status", "signature", "alerts")}, ensure_ascii=False
        )
    )
    return 1 if obj["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
