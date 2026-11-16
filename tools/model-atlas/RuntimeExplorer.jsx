import React, { useEffect, useMemo, useState } from "react";
import { ReactFlow, Controls, Background } from "@xyflow/react";
import ELK from "elkjs/lib/elk.bundled.js";
import "./runtime.css";
const elk = new ELK();
const titles = {
  objective: "完整训练目标",
  forward_from_hidden: "检测网络前向",
  mean_pool: "有效Token池化",
  donors: "选择配对样本",
  perturb: "构造反事实输入",
  js: "分布一致性",
  entropy: "计算熵",
  distribution: "二分类概率",
  cls: "真假分类",
  domain_specific: "保留领域信息",
  domain_adv: "领域对抗",
  route: "路由一致性",
  prediction: "预测一致性",
  specialization: "专家专门化",
  total: "总目标",
};
const verbs = {
  mul: "逐元素相乘",
  div: "逐元素相除",
  sum: "沿指定维度求和",
  mean: "求平均",
  amax: "取最大值",
  add: "相加",
  sub: "相减",
  rsub: "用常数减去张量",
  unsqueeze: "增加长度为1的维度",
  squeeze: "移除长度为1的维度",
  view: "调整形状",
  transpose: "交换维度",
  t: "矩阵转置",
  addmm: "矩阵乘法并加偏置",
  relu: "负值置零",
  tanh: "双曲正切",
  sigmoid: "Sigmoid映射",
  _softmax: "归一化概率",
  _log_softmax: "计算对数概率",
  nll_loss_forward: "按真实标签计算负对数损失",
  binary_cross_entropy_with_logits: "二分类交叉熵",
  detach: "停止此张量的梯度记录",
  clamp_min: "设置数值下限",
  convolution: "卷积",
  cat: "拼接",
  stack: "沿新维度堆叠",
  slice: "截取范围",
  select: "选取指定位置",
  index: "按索引取值",
  nonzero: "找出满足条件的位置",
  eq: "判断相等",
  ne: "判断不等",
  bitwise_and: "合并两个条件",
  randint: "随机选择整数",
  rand: "生成随机数",
  _local_scalar_dense: "张量转Python标量",
  lift_fresh: "从外部值构造张量",
  masked_fill: "按掩码填充值",
  log: "自然对数",
  neg: "取负值",
};
const opname = (o) => verbs[o?.op?.split(".")[1]] || o?.op;
function refs(x) {
  if (!x || typeof x !== "object") return [];
  if (x.tensor) return [x.tensor];
  return Object.values(x).flatMap(refs);
}
export default function RuntimeExplorer({ model, status, offline, onLegacy }) {
  const [scene, setScene] = useState("有有效配对"),
    [target, setTarget] = useState("total"),
    [scope, setScope] = useState("root"),
    [page, setPage] = useState(0),
    [selection, setSelection] = useState(null),
    [nodes, setNodes] = useState([]),
    [edges, setEdges] = useState([]);
  const trace = model.runtime[scene] || Object.values(model.runtime)[0];
  const groups = useMemo(
    () => Object.fromEntries(trace.groups.map((g) => [g.id, g])),
    [trace],
  );
  const ops = useMemo(
    () => Object.fromEntries(trace.ops.map((o) => [o.id, o])),
    [trace],
  );
  const stale =
    offline ||
    status?.building ||
    status?.stale ||
    status?.error ||
    model.signature !== status?.current_signature;
  useEffect(() => {
    setScope("root");
    setPage(0);
    setSelection(null);
  }, [scene, target, model.signature]);
  const active = useMemo(() => {
    if (target === "all") return new Set(trace.ops.map((o) => o.id));
    const found = new Set();
    function visit(tid) {
      const p = trace.tensors[tid]?.producer;
      if (!p || found.has(p)) return;
      found.add(p);
      refs(ops[p].inputs).concat(refs(ops[p].kwargs)).forEach(visit);
    }
    visit(trace.roots[target]);
    return found;
  }, [trace, target, ops]);
  const inside = (group, parent) => {
    while (group && group !== parent) group = groups[group]?.parent;
    return group === parent;
  };
  let current = groups[scope] ? scope : "root";
  function children(parent) {
    let result = [];
    for (const g of trace.groups)
      if (
        g.parent === parent &&
        trace.ops.some((o) => active.has(o.id) && inside(o.group, g.id))
      )
        result.push({ id: g.id, kind: "group", group: g });
    for (const o of trace.ops)
      if (o.group === parent && active.has(o.id))
        result.push({ id: o.id, kind: "op", op: o });
    return result;
  }
  let items = children(current);
  while (items.length === 1 && items[0].kind === "group") {
    current = items[0].id;
    items = children(current);
  }
  const pages = Math.max(1, Math.ceil(items.length / 8));
  const shown = items.slice(
    Math.min(page, pages - 1) * 8,
    Math.min(page, pages - 1) * 8 + 8,
  );
  const crumb = [];
  let c = current;
  while (c) {
    crumb.unshift(groups[c]);
    c = groups[c]?.parent;
  }
  const label = (item) =>
    item.kind === "op"
      ? opname(item.op)
      : item.group.module_type
        ? { Linear: "线性变换", ReLU: "负值置零", Conv1d: "一维卷积" }[
            item.group.module_type
          ] || item.group.module_type
        : titles[item.group.label] ||
          (item.group.label.startsWith("第 ")
            ? [...new Set(members(item).map(opname))].slice(0, 2).join(" → ")
            : item.group.label);
  const members = (item) =>
    item.kind === "op"
      ? [item.op]
      : trace.ops.filter((o) => active.has(o.id) && inside(o.group, item.id));
  const key =
    shown.map((i) => i.id).join("|") + scene + target + model.generated_at;
  useEffect(() => {
    let live = true;
    const mapped = new Map();
    shown.forEach((i) => members(i).forEach((o) => mapped.set(o.id, i.id)));
    let links = new Map();
    shown.forEach((i) =>
      members(i).forEach((o) =>
        refs(o.inputs)
          .concat(refs(o.kwargs))
          .forEach((t) => {
            let from = mapped.get(trace.tensors[t]?.producer);
            if (from && from !== i.id)
              links.set(from + ">" + i.id, {
                id: from + ">" + i.id,
                source: from,
                target: i.id,
              });
          }),
      ),
    );
    const external = new Map();
    shown.forEach((i) =>
      members(i).forEach((o) =>
        refs(o.inputs)
          .concat(refs(o.kwargs))
          .forEach((t) => {
            if (!mapped.has(trace.tensors[t]?.producer)) {
              if (!external.has(t)) external.set(t, new Set());
              external.get(t).add(i.id);
            }
          }),
      ),
    );
    const boundary = [...external.keys()]
      .sort(
        (a, b) =>
          Number(
            !!trace.tensors[b].name &&
              !trace.tensors[b].name.startsWith("参数"),
          ) -
          Number(
            !!trace.tensors[a].name &&
              !trace.tensors[a].name.startsWith("参数"),
          ),
      )
      .slice(0, 4);
    boundary.forEach((t) =>
      external
        .get(t)
        .forEach((to) =>
          links.set("input_" + t + ">" + to, {
            id: "input_" + t + ">" + to,
            source: "input_" + t,
            target: to,
          }),
        ),
    );
    const es = [...links.values()];
    elk
      .layout({
        id: "root",
        layoutOptions: {
          "elk.algorithm": "layered",
          "elk.direction": "DOWN",
          "elk.spacing.nodeNode": "35",
          "elk.layered.spacing.nodeNodeBetweenLayers": "28",
        },
        children: [
          ...shown.map((i) => ({ id: i.id, width: 240, height: 92 })),
          ...boundary.map((t) => ({
            id: "input_" + t,
            width: 210,
            height: 65,
          })),
        ],
        edges: es.map((e) => ({
          id: e.id,
          sources: [e.source],
          targets: [e.target],
        })),
      })
      .then((layout) => {
        if (!live) return;
        setNodes([
          ...boundary.map((t) => ({
            id: "input_" + t,
            position: layout.children.find((n) => n.id === "input_" + t),
            style: {
              width: 210,
              border: "1px dashed #b4c6d9",
              borderRadius: 8,
              background: "#f5f8fc",
            },
            data: {
              label: (
                <div className="runtime-input">
                  <b>{trace.tensors[t].name || "来自上游的 " + t}</b>
                  <p>[{trace.tensors[t].shape.join(", ")}] · 点击追溯</p>
                </div>
              ),
            },
          })),
          ...shown.map((i) => ({
            id: i.id,
            position: layout.children.find((n) => n.id === i.id),
            style: {
              width: 240,
              minHeight: 92,
              border: "1px solid #9eb9db",
              borderRadius: 10,
              background: i.kind === "group" ? "#edf5ff" : "#fff",
            },
            data: {
              label: (
                <div
                  className="runtime-node"
                  onDoubleClick={(e) => {
                    e.stopPropagation();
                    if (i.kind === "group") enter(i.id);
                  }}
                >
                  <b>{label(i)}</b>
                  <span>
                    {i.kind === "group"
                      ? `${members(i).length} 次实际运算 · 双击展开`
                      : i.op.op}
                  </span>
                  <small>
                    {i.kind === "op"
                      ? refs(i.op.outputs)
                          .map(
                            (t) => "[" + trace.tensors[t].shape.join(",") + "]",
                          )
                          .join(" ")
                      : [...new Set(members(i).map(opname))]
                          .slice(0, 3)
                          .join(" · ")}
                  </small>
                </div>
              ),
            },
          })),
        ]);
        setEdges(
          es.map((e) => ({
            ...e,
            type: "smoothstep",
            markerEnd: { type: "arrowclosed" },
            style: { stroke: "#4777a8", strokeWidth: 1.7 },
          })),
        );
      });
    return () => {
      live = false;
    };
  }, [key]);
  const chosen = items.find((i) => i.id === selection);
  const selectedOps = chosen ? members(chosen) : [];
  function enter(id) {
    setScope(id);
    setPage(0);
    setSelection(null);
  }
  function tensorCard(id) {
    const t = trace.tensors[id];
    return (
      <div className="tensor-card" key={id}>
        <b>{t.name || id}</b>
        <code>
          [{t.shape.join(", ")}] · {t.dtype}
        </code>
        <p>
          {JSON.stringify(t.values)}
          {t.truncated ? " …（前8个元素）" : ""}
        </p>
        {t.producer ? (
          <button
            onClick={() => {
              enter(ops[t.producer].group);
              setSelection(t.producer);
            }}
          >
            追溯生成这份数据的运算 ↗
          </button>
        ) : (
          <small>入口参数 / 外部值；Python重建值的依赖未推断</small>
        )}
      </div>
    );
  }
  return (
    <div className="runtime-app">
      <header>
        <div className="brand">
          CIRM-FND <span>真实计算浏览器</span>
        </div>
        <span className={"status " + (stale ? "warn" : "ok")}>
          {stale ? "记录过期 / 正在重建" : "当前代码执行记录"}
        </span>
        <button onClick={onLegacy}>参考图册</button>
      </header>
      <div className="runtime-context">
        {trace.scope} · 代码 {model.signature.slice(0, 12)} · 0 次参数更新
      </div>
      {model.status === "review_required" && (
        <div className="notice">
          代码语义已变化：下方继续展示新执行记录；旧科研解释不作为核验结论。
        </div>
      )}
      <div className="runtime-work">
        <aside className="runtime-nav">
          <h3>看哪项计算</h3>
          <select
            aria-label="执行场景"
            value={scene}
            onChange={(e) => setScene(e.target.value)}
          >
            {Object.keys(model.runtime).map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
          {[
            "total",
            "domain_specific",
            "cls",
            "domain_adv",
            "route",
            "prediction",
            "specialization",
            "all",
          ]
            .filter((k) => k === "all" || trace.roots[k])
            .map((k) => (
              <button
                key={k}
                className={target === k ? "active" : ""}
                onClick={() => setTarget(k)}
              >
                {titles[k] || (k === "all" ? "全部执行（含配对/统计）" : k)}
              </button>
            ))}
          <select
            aria-label="其他目标或统计"
            value=""
            onChange={(e) => setTarget(e.target.value)}
          >
            <option value="" disabled>
              其他目标 / 统计…
            </option>
            {Object.keys(trace.roots)
              .filter((k) => !titles[k])
              .map((k) => (
                <option key={k}>{k}</option>
              ))}
          </select>
          <p>
            只显示能沿张量依赖追溯到当前结果的计算。配对的Python控制依赖请在“全部执行”中查看。
          </p>
          <p>
            GRL 独立反向探针：输入单位梯度 → {JSON.stringify(trace.grl_probe)}
            ；此验证不是完整反向图。
          </p>
        </aside>
        <main className="runtime-main">
          <div className="runtime-toolbar">
            <h2>
              {titles[target] || target} · {active.size} 次相关运算
            </h2>
            <div className="runtime-crumb">
              {crumb.map((g) => (
                <button key={g.id} onClick={() => enter(g.id)}>
                  {titles[g.label] || g.label} ›
                </button>
              ))}
            </div>
            <p>
              单击看输入输出，双击进入局部。连线来自实际张量依赖；整理形状和掩码操作保留在内部。
            </p>
            <div>
              <button disabled={page === 0} onClick={() => setPage(page - 1)}>
                上一组
              </button>{" "}
              <span>
                {Math.min(page, pages - 1) + 1}/{pages} · 当前层共{" "}
                {items.length} 步，每页最多8步
              </span>{" "}
              <button
                disabled={page >= pages - 1}
                onClick={() => setPage(page + 1)}
              >
                下一组
              </button>
            </div>
          </div>
          <div className={"runtime-canvas " + (stale ? "runtime-stale" : "")}>
            <ReactFlow
              key={key}
              nodes={nodes}
              edges={edges}
              fitView
              fitViewOptions={{ padding: 0.15 }}
              minZoom={0.15}
              onNodeClick={(_, n) => setSelection(n.id)}
              onNodeDoubleClick={(_, n) => {
                if (groups[n.id]) enter(n.id);
              }}
              nodesDraggable={false}
              zoomOnDoubleClick={false}
            >
              <Controls showInteractive={false} />
              <Background gap={24} />
            </ReactFlow>
          </div>
          <div className="runtime-foot">
            每页最多展示4个外部输入，其余输入及跨页连接可在右侧逐项追溯。
            <details>
              <summary>记录边界</summary>
              {trace.boundaries.map((t) => (
                <p key={t}>{t}</p>
              ))}
            </details>
          </div>
        </main>
        <aside className="runtime-detail">
          {selection?.startsWith("input_") ? (
            <>
              <h2>当前局部的输入</h2>
              {tensorCard(selection.slice(6))}
            </>
          ) : chosen ? (
            <>
              <h2>{label(chosen)}</h2>
              {chosen.kind === "group" ? (
                <>
                  <p>
                    此范围含 {selectedOps.length}{" "}
                    次运算，名称与层级来自实际函数调用。
                  </p>
                  <button onClick={() => enter(chosen.id)}>展开内部计算</button>
                  <h3>范围内出现的运算</h3>
                  <p>{[...new Set(selectedOps.map(opname))].join("、")}</p>
                </>
              ) : (
                <>
                  <code>{chosen.op.op}</code>
                  <p>
                    {{
                      mul: "输出 = 输入1 × 输入2，按形状广播。",
                      div: "输出 = 分子 ÷ 分母，按形状广播。",
                      _log_softmax:
                        "输出 = 各类别分数 − log(所有类别分数的指数之和)。",
                      nll_loss_forward:
                        "按真实类别标签取负对数值，再按实际归约参数计算损失。",
                      addmm: "输出 = 偏置 + 输入矩阵 × 权重矩阵。",
                      sum: "沿输入参数指定的维度累加。",
                      clamp_min: "低于指定下限的值替换为该下限。",
                      detach:
                        "数值保持，此输出的计算历史与输入分离；请结合源码区分框架内部操作。",
                    }[chosen.op.op.split(".")[1]] || opname(chosen.op)}
                  </p>
                  <details>
                    <summary>精确运算参数（顺序、维度、常量）</summary>
                    <p>{JSON.stringify(chosen.op.inputs)}</p>
                    <p>{JSON.stringify(chosen.op.kwargs)}</p>
                  </details>
                  {chosen.op.scalar_escape && (
                    <div className="notice">
                      此处转为Python标量，后续控制依赖未自动连成张量边。
                    </div>
                  )}
                  <h3>输入数据</h3>
                  {[
                    ...new Set(
                      refs(chosen.op.inputs).concat(refs(chosen.op.kwargs)),
                    ),
                  ].map(tensorCard)}
                  <h3>计算结果</h3>
                  {refs(chosen.op.outputs).map(tensorCard)}
                </>
              )}
              {selectedOps[0]?.source && (
                <p className="runtime-source">
                  来源 {selectedOps[0].source.path}:{selectedOps[0].source.line}
                </p>
              )}
            </>
          ) : (
            <>
              <h2>从整体逐层看进去</h2>
              <p>
                先选左侧损失，再双击图中的范围。每次只展开当前局部，不同时铺开上千个底层操作。
              </p>
              <p>
                当前数值来自真实代码对合成输入的执行，不是手填的教学数字，也不是已训练模型的预测。
              </p>
              {trace.roots[target] && (
                <>
                  <h3>当前结果</h3>
                  {tensorCard(trace.roots[target])}
                </>
              )}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
