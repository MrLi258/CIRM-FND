"""Observed eager execution, with bounded value snapshots and source-scoped groups."""

import inspect
from pathlib import Path
import torch
from torch.utils._python_dispatch import TorchDispatchMode


def capture(model, objective, cfg, inputs, root):
    class Recorder(TorchDispatchMode):
        def __init__(self):
            self.ops = []
            self.tensors = {}
            self.current = {}
            self.refs = []
            self.frames = {}
            self.groups = {
                "root": dict(id="root", parent=None, label="本次完整目标计算")
            }
            self.stack = []
            self.hooks = []

        def tensor(self, t, name=None, producer=None, fresh=False):
            key = id(t)
            if fresh or key not in self.current:
                tid = f"t{len(self.tensors)}"
                self.current[key] = tid
                self.refs.append(t)
                vals = t.detach().reshape(-1)[:8].tolist()
                vals = [
                    (
                        v
                        if not isinstance(v, float) or abs(v) != float("inf") and v == v
                        else str(v)
                    )
                    for v in vals
                ]
                self.tensors[tid] = dict(
                    id=tid,
                    name=name,
                    producer=producer,
                    shape=list(t.shape),
                    dtype=str(t.dtype),
                    values=vals,
                    truncated=t.numel() > 8,
                )
            return self.current[key]

        def pack(self, x, producer=None, fresh=False):
            if torch.is_tensor(x):
                return {"tensor": self.tensor(x, producer=producer, fresh=fresh)}
            if isinstance(x, (tuple, list)):
                return [self.pack(v, producer, fresh) for v in x]
            if isinstance(x, dict):
                return {str(k): self.pack(v, producer, fresh) for k, v in x.items()}
            if isinstance(x, (str, int, bool)) or x is None:
                return x
            if isinstance(x, float):
                return x if abs(x) != float("inf") and x == x else str(x)
            return str(x)

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            frames = []
            frame = inspect.currentframe().f_back
            while frame:
                p = Path(frame.f_code.co_filename)
                if (
                    p.is_absolute()
                    and p.is_relative_to(root)
                    and p.parts[-2] in ("common", "CIRM-FND")
                ):
                    frames.append(frame)
                frame = frame.f_back
            parent = "root"
            source = None
            for frame in reversed(frames):
                fid = id(frame)
                if fid not in self.frames:
                    gid = f"g{len(self.groups)}"
                    self.frames[fid] = (frame, gid)
                    self.groups[gid] = dict(
                        id=gid, parent=parent, label=frame.f_code.co_name
                    )
                parent = self.frames[fid][1]
                source = dict(
                    path=Path(frame.f_code.co_filename).relative_to(root).as_posix(),
                    line=frame.f_lineno,
                    function=frame.f_code.co_name,
                )
            module = self.stack[-1] if self.stack else ""
            line = f'{parent}:{source["line"] if source else 0}:{module}'
            if line not in self.groups:
                self.groups[line] = dict(
                    id=line,
                    parent=parent,
                    label=module
                    or (f'第 {source["line"]} 行' if source else "运行时操作"),
                    source=source,
                )
            oid = f"o{len(self.ops)}"
            packed = self.pack(args)
            kw = self.pack(kwargs or {})
            out = func(*args, **(kwargs or {}))
            output = self.pack(out, oid, True)
            self.ops.append(
                dict(
                    id=oid,
                    op=str(func),
                    group=line,
                    inputs=packed,
                    kwargs=kw,
                    outputs=output,
                    source=source,
                    scalar_escape="_local_scalar_dense" in str(func),
                )
            )
            return out

    rec = Recorder()
    module_types = {name: type(m).__name__ for name, m in model.named_modules()}
    for name, t in zip(
        ("H：合成编码特征", "a：有效Token掩码", "y：真假标签", "d：源域标签"), inputs
    ):
        rec.tensor(t, name)
    for name, p in model.named_parameters():
        rec.tensor(p, "参数 " + name)
    for name, module in model.named_modules():
        if name:
            rec.hooks.append(
                module.register_forward_pre_hook(
                    lambda m, a, n=name: rec.stack.append(n)
                )
            )
            rec.hooks.append(
                module.register_forward_hook(lambda m, a, o: (rec.stack.pop(), None)[1])
            )
    try:
        with rec:
            total, stats = objective(
                model,
                *inputs,
                cfg,
                torch.Generator().manual_seed(8),
                torch.Generator().manual_seed(9),
                scale=1.0,
            )
        roots = {"total": rec.tensor(total)}
        roots.update(
            {
                k: rec.tensor(v)
                for k, v in stats.items()
                if torch.is_tensor(v) and v.ndim == 0
            }
        )
        # Observe the custom backward separately: no optimizer, no parameter updates.
        from common.modules import grl

        probe = torch.tensor([1.0, 2.0], requires_grad=True)
        (grad,) = torch.autograd.grad(grl(probe).sum(), probe)
        for g in rec.groups.values():
            if g["label"] in module_types:
                g["module_type"] = module_types[g["label"]]
        return dict(
            schema_version=1,
            torch_version=torch.__version__,
            groups=list(rec.groups.values()),
            ops=rec.ops,
            tensors=rec.tensors,
            roots=roots,
            grl_probe=grad.tolist(),
            scope="CPU合成输入；随机初始化下游参数；未加载checkpoint；当前执行路径",
            boundaries=[
                "Python int/bool/列表重建的依赖可能中断，标量出口及外部张量显式保留。",
                "记录张量对象的输出版本；共享存储别名经原地修改的完整依赖尚未建模。",
                "数值为当前运算执行时快照，仅保留前8个元素。",
                "算子图中的detach包含框架内部操作，不能全部解释为作者设计的停止梯度。",
            ],
        )
    finally:
        for hook in rec.hooks:
            hook.remove()
