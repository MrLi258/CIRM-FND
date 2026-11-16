import React, { useEffect, useMemo, useState, useCallback } from "react";
import { createRoot } from "react-dom/client";
import {
  ReactFlow,
  ReactFlowProvider,
  Handle,
  Position,
  Background,
  Controls,
  useReactFlow,
} from "@xyflow/react";
import ELK from "elkjs/lib/elk.bundled.js";
import katex from "katex";
import "@xyflow/react/dist/style.css";
import "katex/dist/katex.min.css";
import "./style.css";
import RuntimeExplorer from "./RuntimeExplorer.jsx";
import DomainLossLesson from "./DomainLossLesson.jsx";

const COLORS = {
  blue: "#245edb",
  teal: "#00857c",
  violet: "#7751b8",
  amber: "#b56c13",
  gray: "#607086",
};
const GROUPS = {
  mask_net: "掩码网络",
  router: "路由网络",
  experts: "专家",
  classifier: "分类头",
  specific: "领域相关头",
  invariant: "领域对抗头",
};
const LOSS_NAMES = {
  cls: "Lcls",
  domain_specific: "Ls",
  domain_adv: "La",
  route: "Lr",
  prediction: "Lp",
  specialization: "Lsp",
};
const elk = new ELK();
const shape = (m, k) => {
  let s = m.shapes[k];
  return Array.isArray(s)
    ? "[" +
        s
          .map((n, i) =>
            i === 0 && n === m.probe.batch
              ? "B"
              : i === 1 && n === m.probe.length
                ? "L"
                : n,
          )
          .join(", ") +
        "]"
    : "—";
};
function MathText({ formula }) {
  return (
    <div
      className="formula"
      dangerouslySetInnerHTML={{
        __html: katex.renderToString(formula, {
          throwOnError: false,
          displayMode: true,
        }),
      }}
    />
  );
}
function BoxNode({ data, selected }) {
  return (
    <div
      className={`box ${data.kind} ${selected ? "selected" : ""} ${data.dim ? "dim" : ""}`}
    >
      <Handle type="target" position={Position.Left} />
      <div className="box-kicker">
        {data.tag || "MODULE"}
        {data.frozen && <span>冻结</span>}
      </div>
      <strong>{data.title}</strong>
      <div className="tensor">{data.shape}</div>
      {data.subtitle && <small>{data.subtitle}</small>}
      <Handle type="source" position={Position.Right} />
    </div>
  );
}
const nodeTypes = { module: BoxNode };
function graph(m, view, expanded, loss) {
  let ns = [],
    es = [];
  const n = (id, title, s, kind = "blue", extra = {}) =>
    ns.push({
      id,
      type: "module",
      data: { title, shape: s, kind, ...extra },
      position: { x: 0, y: 0 },
    });
  const e = (a, b, label = "", kind = "blue", dash = false) =>
    es.push({
      id: `${a}-${b}`,
      source: a,
      target: b,
      label,
      type: "smoothstep",
      style: {
        stroke: COLORS[kind],
        strokeWidth: 1.8,
        strokeDasharray: dash ? "5 5" : undefined,
      },
      markerEnd: { type: "arrowclosed", color: COLORS[kind] },
      labelStyle: { fontSize: 12, fill: COLORS[kind] },
      labelBgStyle: { fill: "#f8faff", fillOpacity: 1 },
    });
  const experts = expanded
    ? Array.from({ length: m.experts }, (_, i) => `expert${i}`)
    : ["experts"];
  if (view === "intervention") {
    n("input", "编码特征 H", shape(m, "H"), "blue", {
      tag: "FROZEN ENCODER OUTPUT",
    });
    n("clean", "共享网络 Fθ", "mask → router / experts → head", "blue", {
      group: "model",
      subtitle: "clean 前向",
    });
    e("input", "clean");
    n("gate", "原路由 g", shape(m, "g"), "teal", { group: "router" });
    n("prob", "原分布 P", "[B, 2]", "blue", { group: "classifier" });
    e("clean", "gate");
    e("clean", "prob");
    n("donor", "源域 donor", "同标签 · 不同源域", "amber", {
      sourceKey: "donor",
      tag: "TRAIN ONLY",
    });
    n("construct", "反事实构造", shape(m, "H"), "violet", {
      sourceKey: "perturb",
      subtitle: `α ∼ U(0, ${m.config.alpha_max})`,
    });
    e("clean", "construct", "Hc / Hs / M / u", "gray", true);
    e("donor", "construct", "u_j", "amber");
    n("stop", "sg(H′)", "构造路径停止梯度", "gray", {
      sourceKey: "perturb",
      tag: "STOP GRADIENT",
    });
    e("construct", "stop", "", "violet");
    n("perturbed", "同一个 Fθ", "共享参数，仍参与更新", "violet", {
      group: "model",
      subtitle: "不重跑编码器",
    });
    e("stop", "perturbed", "", "violet");
    n("gate2", "扰动路由 g′", shape(m, "g"), "violet", { group: "router" });
    n("prob2", "扰动分布 P′", "[B, 2]", "violet", { group: "classifier" });
    e("perturbed", "gate2", "", "violet");
    e("perturbed", "prob2", "", "violet");
    if (loss && ["route", "prediction"].includes(loss.id)) {
      const from = loss.id === "route" ? "gate" : "prob";
      n("reference", "sg(clean)", "只作比较参照", "gray", {
        tag: "STOP GRADIENT",
      });
      e(from, "reference", "", "gray", true);
      n("loss", loss.title, "scalar · weight " + loss.weight, "violet", {
        tag: LOSS_NAMES[loss.id],
      });
      e("reference", "loss", "JS", "violet");
      e(from + "2", "loss", "JS", "violet");
    }
  } else {
    n("encoder", "正文编码器", shape(m, "H"), "blue", {
      frozen: true,
      tag: "PRETRAINED",
      subtitle: `配置长度 ${m.config.max_length}`,
      group: "encoder",
    });
    n("mask", "学习掩码 M", shape(m, "mask"), "teal", { group: "mask_net" });
    e("encoder", "mask", "H");
    n("hc", "内容分支 Hc", shape(m, "hc"), "teal", {
      subtitle: "M ⊙ H",
      group: "mask_net",
    });
    e("mask", "hc", "M", "teal");
    e("encoder", "hc", "H", "blue");
    n("router", "池化 → 路由 g", shape(m, "g"), "teal", {
      group: "router",
      subtitle: `c ${shape(m, "c")}`,
    });
    e("hc", "router", "Pool", "teal");
    experts.forEach((id, i) => {
      n(
        id,
        expanded ? `专家 ${i + 1}` : `${m.experts} 个独立专家`,
        expanded ? `[B, ${m.shapes.e[2]}]` : shape(m, "e"),
        "blue",
        {
          group: expanded ? `experts.${i}` : "experts",
          subtitle: expanded ? "TextCNN" : "点击“展开专家”查看",
        },
      );
      e("hc", id);
    });
    n("fuse", "门控加权融合 z", shape(m, "z"), "blue", {
      subtitle: "Σ g_k e_k",
      group: "experts",
    });
    e("router", "fuse", "权重 g", "teal");
    experts.forEach((id) => e(id, "fuse"));
    n("classifier", "真假分类头", shape(m, "logits"), "blue", {
      group: "classifier",
      subtitle: "p = sigmoid(logit)",
    });
    e("fuse", "classifier");
    if (view === "training") {
      n("hs", "领域相关分支 Hs", shape(m, "hs"), "amber", {
        group: "mask_net",
        subtitle: "(1−M) ⊙ H",
      });
      e("mask", "hs", "M", "amber");
      e("encoder", "hs", "H", "blue");
      n(
        "specific",
        "池化 → 领域头 Ds",
        `[B, ${m.config.num_domains}]`,
        "amber",
        { group: "specific", subtitle: `u ${shape(m, "u")}` },
      );
      e("hs", "specific", "Pool", "amber");
      n("grl", "梯度反转 GRL", shape(m, "c"), "amber", {
        sourceKey: "grl",
        subtitle: "前向恒等 / 反向变号",
      });
      e("hc", "grl", "Pool", "amber");
      n("invariant", "领域头 Dc", `[B, ${m.config.num_domains}]`, "amber", {
        group: "invariant",
      });
      e("grl", "invariant", "", "amber");
    }
    if (loss) {
      let source = {
        cls: "classifier",
        specialization: "router",
        domain_specific: "specific",
        domain_adv: "invariant",
      }[loss.id];
      if (source && ns.some((x) => x.id === source)) {
        n(
          "loss",
          loss.title,
          "scalar · weight " + loss.weight,
          loss.id.startsWith("domain") ? "amber" : "violet",
          { tag: LOSS_NAMES[loss.id] },
        );
        e(
          source,
          "loss",
          loss.id.startsWith("domain")
            ? "领域分数"
            : loss.id === "cls"
              ? "真假标签 y"
              : "熵",
          "violet",
        );
        if (loss.id.startsWith("domain")) {
          n("domain_target", "真实源域标签 d", "[B] · 整数领域编号", "amber", {
            tag: "TRAIN TARGET",
            sourceKey: "loss",
          });
          e("domain_target", "loss", "监督答案", "amber");
        }
      }
    }
  }
  if (loss) {
    let relevant = new Set(loss.connected);
    ns = ns.map((node) => ({
      ...node,
      data: {
        ...node.data,
        dim:
          node.data.group &&
          !["model", "encoder"].includes(node.data.group) &&
          !relevant.has(node.data.group.split(".")[0]),
      },
    }));
  }
  return { nodes: ns, edges: es };
}
function download(name, mime, content) {
  let url = URL.createObjectURL(new Blob([content], { type: mime }));
  let a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
const escape = (s) =>
  String(s ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&apos;",
      })[c],
  );
function exportGraph(nodes, edges, format, m) {
  const wrap = (s, limit = 25) => {
    let lines = [],
      line = "",
      units = 0;
    for (const char of String(s)) {
      const cost = char.charCodeAt(0) > 255 ? 2 : 1;
      if (units + cost > limit) {
        lines.push(line);
        line = "";
        units = 0;
      }
      line += char;
      units += cost;
    }
    if (line) lines.push(line);
    return lines;
  };
  const maxX = Math.max(...nodes.map((n) => n.position.x + 200)),
    maxY = Math.max(...nodes.map((n) => n.position.y + 130));
  if (format === "svg") {
    let pieces = [
      `<svg xmlns="http://www.w3.org/2000/svg" width="${maxX + 60}" height="${maxY + 100}" viewBox="0 0 ${maxX + 60} ${maxY + 100}"><rect width="100%" height="100%" fill="white"/><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10" fill="#607086"/></marker></defs><g transform="translate(20,60)">`,
    ];
    edges.forEach((e) => {
      let a = nodes.find((n) => n.id === e.source),
        b = nodes.find((n) => n.id === e.target);
      let x = a.position.x + 186,
        y = a.position.y + 50,
        X = b.position.x,
        Y = b.position.y + 50;
      pieces.push(
        `<path d="M${x} ${y} C${(x + X) / 2} ${y},${(x + X) / 2} ${Y},${X} ${Y}" stroke="${e.style.stroke}" stroke-dasharray="${e.style.strokeDasharray || ""}" fill="none" marker-end="url(#arrow)"/>`,
      );
    });
    nodes.forEach((n) => {
      let { x, y } = n.position,
        c = COLORS[n.data.kind];
      pieces.push(
        `<rect x="${x}" y="${y}" width="186" height="112" rx="10" stroke="${c}" fill="#f8faff"/>`,
      );
      let row = 0;
      [n.data.title, n.data.shape, n.data.subtitle || n.data.tag || ""].forEach(
        (s, i) => {
          wrap(s).forEach((line) => {
            pieces.push(
              `<text x="${x + 12}" y="${y + 22 + row++ * 17}" font-family="Microsoft YaHei,Arial" font-size="${i ? 11 : 13}" fill="${c}">${escape(line)}</text>`,
            );
          });
        },
      );
    });
    pieces.push(
      `</g><text x="20" y="25" font-family="Arial" font-size="16">CIRM-FND · ${m.signature.slice(0, 12)} · verified source view</text></svg>`,
    );
    download("cirm-atlas.svg", "image/svg+xml", pieces.join(""));
  } else {
    let cells = ['<mxCell id="0"/><mxCell id="1" parent="0"/>'];
    nodes.forEach((n) =>
      cells.push(
        `<mxCell id="${n.id}" parent="1" vertex="1" value="${escape(n.data.title + "\n" + n.data.shape + "\n" + (n.data.subtitle || ""))}" style="rounded=1;whiteSpace=wrap;html=0;fillColor=#f8faff;strokeColor=${COLORS[n.data.kind]};fontSize=16;"><mxGeometry x="${n.position.x}" y="${n.position.y}" width="186" height="100" as="geometry"/></mxCell>`,
      ),
    );
    edges.forEach((e) =>
      cells.push(
        `<mxCell id="edge-${e.id}" parent="1" edge="1" source="${e.source}" target="${e.target}" value="${escape(e.label)}" style="edgeStyle=orthogonalEdgeStyle;endArrow=block;"><mxGeometry relative="1" as="geometry"/></mxCell>`,
      ),
    );
    download(
      "cirm-atlas.drawio",
      "application/xml",
      `<mxfile><diagram name="CIRM-FND"><mxGraphModel><root>${cells.join("")}</root></mxGraphModel></diagram></mxfile>`,
    );
  }
}

function Atlas() {
  const [m, setM] = useState(null),
    [status, setStatus] = useState(null),
    [offline, setOffline] = useState(false),
    [view, setView] = useState("inference"),
    [selectedLoss, setSelectedLoss] = useState(null),
    [expanded, setExpanded] = useState(false),
    [nodes, setNodes] = useState([]),
    [edges, setEdges] = useState([]),
    [selected, setSelected] = useState(null),
    [source, setSource] = useState(null),
    [sourceError, setSourceError] = useState("");
  const [lessonMode, setLessonMode] = useState(true);
  const [runtimeMode, setRuntimeMode] = useState(true);
  const flow = useReactFlow();
  useEffect(() => {
    let alive = true,
      busy = false;
    let loaded = "";
    async function poll() {
      if (busy) return;
      busy = true;
      try {
        let s = await (
          await fetch("/api/status", { cache: "no-store" })
        ).json();
        if (!alive) return;
        setStatus(s);
        setOffline(false);
        let version = s.generated_signature + ":" + s.generated_at;
        if (version !== loaded && s.generated_signature) {
          let data = await (
            await fetch("/api/model", { cache: "no-store" })
          ).json();
          if (alive) {
            setM(data);
            loaded = version;
          }
        }
      } catch (e) {
        if (alive) setOffline(true);
      } finally {
        busy = false;
      }
    }
    poll();
    let timer = setInterval(poll, 1000);
    return () => {
      alive = false;
      clearInterval(timer);
    };
  }, []);
  const loss = m?.losses?.find((x) => x.id === selectedLoss);
  const valid = m?.status === "verified";
  const showLesson = valid && loss?.id === "domain_specific" && lessonMode;
  const stale =
    offline ||
    status?.stale ||
    status?.building ||
    status?.model_status === "failed" ||
    !!status?.error ||
    !!(m && status && m.signature !== status.current_signature);
  useEffect(() => {
    if (!valid) return;
    let active = true;
    let g = graph(m, view, expanded, loss);
    elk
      .layout({
        id: "root",
        layoutOptions: {
          "elk.algorithm": "layered",
          "elk.direction": "RIGHT",
          "elk.spacing.nodeNode": "35",
          "elk.layered.spacing.nodeNodeBetweenLayers": "54",
        },
        children: g.nodes.map((n) => ({ id: n.id, width: 186, height: 112 })),
        edges: g.edges.map((e) => ({
          id: e.id,
          sources: [e.source],
          targets: [e.target],
        })),
      })
      .then((layout) => {
        if (!active) return;
        let pos = new Map(layout.children.map((n) => [n.id, n]));
        setNodes(
          g.nodes.map((n) => ({
            ...n,
            position: { x: pos.get(n.id).x, y: pos.get(n.id).y },
          })),
        );
        setEdges(g.edges);
        setTimeout(() => flow.fitView({ padding: 0.12, duration: 150 }), 80);
      });
    return () => {
      active = false;
    };
  }, [m, valid, view, expanded, selectedLoss, lessonMode]);
  function chooseLoss(l) {
    setSelectedLoss(l.id);
    setView(l.view);
    setSelected(null);
    setSource(null);
    setLessonMode(true);
    document.querySelector(".detail")?.scrollTo({ top: 0 });
  }
  async function showSource(loc) {
    setSourceError("");
    try {
      let r = await fetch("/api/source?path=" + encodeURIComponent(loc.path));
      if (!r.ok) throw Error("无法读取源码");
      let s = await r.json();
      setSource({ ...s, line: loc.line });
    } catch (e) {
      setSourceError(e.message);
    }
  }
  const node = nodes.find((n) => n.id === selected);
  const group = node?.data.group;
  const modules =
    m?.modules?.filter(
      (x) =>
        group &&
        (group === "model" ||
          x.path === group ||
          x.path.startsWith(group + ".")),
    ) || [];
  const label = offline
    ? "服务未连接"
    : status?.building
      ? "正在重新检查"
      : status?.stale
        ? "代码已变化"
        : status?.error
          ? "重新检查失败"
          : m?.status === "verified"
            ? "与当前代码一致"
            : m?.status === "review_required"
              ? "语义待核验"
              : m?.status === "failed"
                ? "检查失败"
                : "正在加载";
  if (runtimeMode && m?.runtime)
    return (
      <RuntimeExplorer
        model={m}
        status={status}
        offline={offline}
        onLegacy={() => setRuntimeMode(false)}
      />
    );
  return (
    <div className="app">
      <header>
        <button onClick={() => setRuntimeMode(true)}>真实计算图</button>
        <div className="brand">
          CIRM-FND <span>模型与损失图册</span>
        </div>
        <div
          className={`status ${valid && !stale ? "ok" : "warn"}`}
          data-testid="status"
        >
          ● {label}
        </div>
        <button
          onClick={() =>
            fetch("/api/rebuild", {
              method: "POST",
              headers: { "X-Atlas-Request": "1" },
            }).catch(() => setOffline(true))
          }
        >
          重新检查
        </button>
        <a
          href="/legacy/docs/architecture/index.html"
          target="_blank"
          rel="noreferrer"
        >
          旧版十二模型图册 ↗
        </a>
      </header>
      <div className="meta">
        <span>formal.yaml · 正文输入 · 冻结编码器 · 源域辅助训练</span>
        <span>
          {m?.parameters?.toLocaleString()} 个下游参数 · {m?.experts ?? "—"}{" "}
          个专家
        </span>
        <span className="mono">代码 {m?.signature?.slice(0, 12) || "—"}</span>
        <span>
          {m?.generated_at
            ? new Date(m.generated_at).toLocaleString("zh-CN")
            : ""}
        </span>
      </div>
      {(stale || !valid) && (
        <div className="notice" role="alert">
          {offline
            ? "本地服务未连接，无法确认代码是否最新。请运行 START_MODEL_ATLAS.cmd。"
            : status?.building
              ? "源码正在重新检查；当前画面暂不可导出。"
              : status?.stale
                ? "代码已变更，当前快照过期，等待重新生成。"
                : status?.error
                  ? "重新检查失败：" + status.error
                  : m?.alerts?.join("；") || "正在读取模型结构。"}
          {!valid &&
            m?.status === "review_required" &&
            " 下方只展示实际模块记录，解释图与公式暂不作为已核验结果。"}
        </div>
      )}
      <div className="workspace">
        <aside className="left">
          <div className="section-label">阅读视图</div>
          {[
            ["inference", "预测流程", "一次预测如何产生"],
            ["training", "领域监督", "分解、源域标签与GRL"],
            ["intervention", "干预机制", "共享参数与停止梯度"],
            ["modules", "实际模块树", "参数、操作与运行形状"],
          ].map(([id, t, sub]) => (
            <button
              key={id}
              className={`view-button ${view === id ? "active" : ""}`}
              onClick={() => {
                setView(id);
                setSelectedLoss(null);
                setSelected(null);
                setSource(null);
              }}
            >
              <strong>{t}</strong>
              <small>{sub}</small>
            </button>
          ))}
          <div className="section-label spaced">按损失查看</div>
          {m?.losses?.map((l) => (
            <button
              disabled={!valid}
              key={l.id}
              className={`loss-button ${selectedLoss === l.id ? "active" : ""}`}
              onClick={() => chooseLoss(l)}
            >
              <b>{LOSS_NAMES[l.id]}</b>
              <span>{l.title}</span>
              <small>×{l.weight}</small>
            </button>
          ))}
          <div className="watch-note">
            自动追踪已接入
            <br />
            源码 / 配置改变后重新检查。
            <br />
            此检查不训练，也不读取真实样本。
          </div>
        </aside>
        <main>
          <div className="canvas-toolbar">
            <div>
              <h1>
                {loss
                  ? loss.title
                  : {
                      inference: "从正文到真假预测",
                      training: "领域信息怎样参与训练",
                      intervention: "两次前向，同一套参数",
                      modules: "来自真实模型实例的模块树",
                    }[view]}
              </h1>
              <p>
                {loss
                  ? showLesson
                    ? "从一个可调例子，看懂概率怎样变成损失。"
                    : "高亮当前损失相关模块，右侧查看实际梯度连接。"
                  : "点击模块查看细节；拖拽画布、滚轮缩放。B / L 为输入 batch / Token 长度。"}
              </p>
            </div>
            <div className="tools">
              {valid && loss?.id === "domain_specific" && (
                <div className="lesson-switch">
                  <button
                    aria-pressed={lessonMode}
                    onClick={() => setLessonMode(true)}
                  >
                    直观计算
                  </button>
                  <button
                    aria-pressed={!lessonMode}
                    onClick={() => setLessonMode(false)}
                  >
                    结构位置
                  </button>
                </div>
              )}
              <button
                disabled={!valid || showLesson}
                onClick={() => setExpanded(!expanded)}
              >
                {expanded ? "收起专家" : "展开专家"}
              </button>
              <button
                disabled={!valid || stale || showLesson || view === "modules"}
                onClick={() => exportGraph(nodes, edges, "svg", m)}
              >
                导出 SVG
              </button>
              <button
                disabled={!valid || stale || showLesson || view === "modules"}
                onClick={() => exportGraph(nodes, edges, "drawio", m)}
              >
                Draw.io
              </button>
            </div>
          </div>
          {m?.status === "failed" ? (
            <div className="error-panel">
              <h2>结构检查未通过</h2>
              <p>
                修复下面的问题后，监听器会自动重试。没有覆盖或修改模型代码。
              </p>
              <pre>{m.error}</pre>
            </div>
          ) : !valid || view === "modules" ? (
            <div className="module-list">
              {m?.modules?.map((row) => (
                <button
                  key={row.path}
                  onClick={() => {
                    setSelected(null);
                    setSource(null);
                    showSource(m.source_locations.model);
                  }}
                >
                  <b>{row.path}</b>
                  <span>{row.type}</span>
                  <code>{JSON.stringify(row.attributes)}</code>
                  <small>
                    {row.parameters.toLocaleString()} 参数 ·{" "}
                    {row.output ? "输出 " + JSON.stringify(row.output) : "容器"}
                  </small>
                </button>
              ))}
            </div>
          ) : showLesson ? (
            <DomainLossLesson
              key={m.signature}
              model={m}
              loss={loss}
              MathText={MathText}
              stale={stale}
            />
          ) : (
            <div
              className={`canvas ${stale ? "stale" : ""}`}
              data-testid="canvas"
            >
              <ReactFlow
                nodes={nodes}
                edges={edges}
                nodeTypes={nodeTypes}
                onNodeClick={(_, n) => {
                  setSelected(n.id);
                  setNodes((prev) =>
                    prev.map((x) => ({ ...x, selected: x.id === n.id })),
                  );
                  setSource(null);
                }}
                onNodesChange={() => {}}
                nodesDraggable={false}
                fitView
                minZoom={0.2}
                maxZoom={2.5}
                proOptions={{ hideAttribution: false }}
              >
                <Background color="#dce4f0" gap={24} size={1} />
                <Controls showInteractive={false} />
              </ReactFlow>
            </div>
          )}
          <div className="legend">
            <span className="dot blue" />
            预测 <span className="dot teal" />
            内容与路由 <span className="dot amber" />
            领域监督 <span className="dot violet" />
            干预与一致性{" "}
            <span className="legend-tail">
              {m?.probe &&
                `检查输入 B=${m.probe.batch}, L=${m.probe.length} · CPU · 0 次参数更新`}
            </span>
          </div>
        </main>
        <aside className="detail">
          {source ? (
            <>
              <button className="back" onClick={() => setSource(null)}>
                ← 返回模块说明
              </button>
              <h2>源码位置</h2>
              <p className="mono">
                {source.path}:{source.line}
              </p>
              <div className="code-view">
                {source.content.split("\n").map((line, i) => (
                  <div
                    className={i + 1 === source.line ? "line-current" : ""}
                    key={i}
                  >
                    <span>{i + 1}</span>
                    <code>{line}</code>
                  </div>
                ))}
              </div>
            </>
          ) : (
            <>
              {loss && valid && (
                <section>
                  <div className="section-label">
                    {LOSS_NAMES[loss.id]} / 训练目标
                  </div>
                  <h2>{loss.title}</h2>
                  <MathText formula={loss.formula} />
                  <p>{loss.purpose}</p>
                  {["route", "prediction"].includes(loss.id) && (
                    <p className="hint">
                      JS(A,B) = ½ KL(A∥Q) + ½
                      KL(B∥Q)，Q=(A+B)/2。V为有效配对样本集合；无有效配对时该项为0。
                    </p>
                  )}
                  {loss.id === "specialization" && (
                    <p className="hint">
                      H(p)=−Σ p log
                      p。第一项鼓励单样本路由明确，第二项鼓励batch总体使用多个专家；不等价于专家内容已经不同。
                    </p>
                  )}
                  <div className="mini-grid">
                    <span>
                      配置权重 <b>{loss.weight}</b>
                    </span>
                    <span>
                      输出形状 <b>标量 []</b>
                    </span>
                  </div>
                  <h3>实际 autograd 连接</h3>
                  <div className="pills">
                    {loss.connected.map((g) => (
                      <span key={g}>{GROUPS[g] || g}</span>
                    ))}
                  </div>
                  <p className="hint">
                    合成检查中具有梯度连接的参数组；不代表这些模块已达到科研目标。权重为0时该项不贡献总目标。
                  </p>
                  <button onClick={() => showSource(loss.source)}>
                    查看损失源码 ↗
                  </button>
                </section>
              )}
              <section>
                <div className="section-label">
                  {node ? "选中模块" : "学习提示"}
                </div>
                <h2>{node?.data.title || "把结构与训练目标对应起来"}</h2>
                {node ? (
                  <>
                    <h3>模块输出</h3>
                    <div className="big-shape">{node.data.shape}</div>
                    <h3>模块输入</h3>
                    <div className="pills">
                      {edges
                        .filter((e) => e.target === node.id)
                        .map((e) => (
                          <span key={e.id}>
                            {nodes.find((n) => n.id === e.source)?.data.title} ·{" "}
                            {nodes.find((n) => n.id === e.source)?.data.shape}
                          </span>
                        ))}
                      {node.id === "encoder" && (
                        <span>正文 → input_ids / attention_mask [B,L]</span>
                      )}
                      {node.id === "donor" && (
                        <span>
                          当前源域batch：y[B] / d[B] /
                          u[B,h]；输出donor索引[B]、有效标记[B]
                        </span>
                      )}
                      {node.id === "construct" && (
                        <span>
                          另含 α[B,1,1]、a[B,L]，u_j广播到Token轴；padding置零
                        </span>
                      )}
                    </div>
                    <p>{node.data.subtitle}</p>
                    {node.id === "construct" && (
                      <MathText
                        formula={String.raw`H'=\operatorname{sg}[H_c+(1-\alpha)H_s+\alpha(1-M)u_j]`}
                      />
                    )}
                    {group === "encoder" ? (
                      <p>
                        当前编码器冻结、eval。这里只读取本地编码器配置；本次合成检查直接输入H，不宣称重新验证了预训练编码器。
                      </p>
                    ) : (
                      <div className="layer-stack">
                        {modules.slice(0, 35).map((row) => (
                          <div key={row.path}>
                            <b>{row.path}</b>
                            <span>{row.type}</span>
                            <code>{JSON.stringify(row.attributes)}</code>
                            {row.output && (
                              <small>
                                输入 {JSON.stringify(row.input)}
                                <br />
                                输出 {JSON.stringify(row.output)}
                              </small>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                    <button
                      onClick={() =>
                        showSource(
                          m.source_locations[
                            node.data.sourceKey ||
                              ((group || "").startsWith("experts")
                                ? "expert"
                                : "model")
                          ],
                        )
                      }
                    >
                      定位源码 ↗
                    </button>
                  </>
                ) : (
                  <>
                    <p>
                      先看预测流程，再选择某一项损失。只有与该损失相关的参数模块保持强调。
                    </p>
                    <div className="explanation">
                      <b>sg ≠ 冻结整个网络</b>
                      <p>
                        构造输入或clean参照停止梯度，perturbed前向中的共享参数仍能更新。
                      </p>
                    </div>
                    <div className="explanation">
                      <b>GRL 改变反向梯度</b>
                      <p>
                        前向数值不变，反向变号。领域头与输入分支的优化方向不同。
                      </p>
                    </div>
                  </>
                )}
              </section>
              <section>
                <h3>总目标与调度</h3>
                <MathText
                  formula={String.raw`\mathcal L=\mathcal L_{cls}+s(t)\sum_k\lambda_k\mathcal L_k`}
                />
                <p>
                  辅助项权重显示为 λ；实际还乘训练调度 s(t)。当前配置预热{" "}
                  {m?.config?.warmup_epochs} epoch、渐增{" "}
                  {m?.config?.ramp_epochs} epoch。图中连接检查使用 s=1。
                </p>
              </section>
              <section>
                <h3>追踪与更新范围</h3>
                <p>
                  维度、专家数量、层参数和运行形状自动读取。新模块、新loss或计算逻辑变化会进入“语义待核验”，不会自动认可旧解释。
                </p>
                <p className="hint">
                  监听服务关闭后不再自动更新。状态断线时禁止导出，避免将旧图当作当前图。
                </p>
              </section>
              {sourceError && <p role="alert">{sourceError}</p>}
            </>
          )}
        </aside>
      </div>
    </div>
  );
}
createRoot(document.getElementById("root")).render(
  <ReactFlowProvider>
    <Atlas />
  </ReactFlowProvider>,
);
