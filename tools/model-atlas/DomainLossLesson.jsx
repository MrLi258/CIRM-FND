import React, { useState } from "react";
import { domainLossExample } from "./domain-loss-math.mjs";
import "./domain-loss.css";

export default function DomainLossLesson({ model, loss, MathText, stale }) {
  const [probability, setProbability] = useState(0.1);
  const [scale, setScale] = useState(1);
  const count = Number(model.config.num_domains);
  const h = model.shapes.u[1];
  const example = domainLossExample(
    count,
    probability,
    Number(loss.weight),
    scale,
  );
  const f = (n) => n.toFixed(3);
  return (
    <article
      className={`loss-lesson ${stale ? "lesson-stale" : ""}`}
      data-testid="domain-lesson"
    >
      <div className="lesson-intro">
        <span className="lesson-eyebrow">先理解它在问什么</span>
        <h2>只看领域相关表示，能猜出这条样本来自哪个源域吗？</h2>
        <p>
          训练数据已经告诉我们正确来源。这个损失比较
          <strong>模型给出的领域概率</strong>与<strong>真实领域标签</strong>
          ：给正确来源的概率越小，惩罚越大。
        </p>
        <div className="lesson-boundary">
          这里监督的是“来源领域”，不是新闻真假。领域标签只用于训练监督，推理时不需要输入它。
        </div>
      </div>
      <section className="lesson-path" aria-label="真实模型计算路径">
        <div>
          <b>① 留下领域相关特征</b>
          <code>Hs = (1−M) ⊙ H</code>
          <small>[B,L,{h}] · 与内容分支互补</small>
        </div>
        <div>
          <b>② 汇总一篇正文</b>
          <code>u = 有效 Token 的平均</code>
          <small>[B,{h}] · padding 不参与平均</small>
        </div>
        <div>
          <b>③ 给各源域打分</b>
          <code>领域分类器 Dₛ(u)</code>
          <small>
            [B,{count}] · 每条样本有 {count} 个分数
          </small>
        </div>
        <div>
          <b>④ 和真实来源比较</b>
          <code>分数 → 概率 → 惩罚 → 平均</code>
          <small>[B,{count}] → [B] → 标量 Ls</small>
        </div>
      </section>
      <div className="demo-heading">
        <h3>亲手算一遍</h3>
        <span>教学假设数据 · 不是实验预测 · 不会更新模型</span>
      </div>
      <div className="lesson-demo-grid">
        <section className="lesson-card">
          <h3>1 / 假设这条样本的真实来源是“源域 1”</h3>
          <p>
            源域数量 {count}{" "}
            来自当前配置；编号仅用于演示，不对应数据集的领域名称。
          </p>
          <label className="probability-label" htmlFor="domain-probability">
            给真实源域的概率{" "}
            <output data-testid="true-probability">
              {(probability * 100).toFixed(0)}%
            </output>
          </label>
          <input
            id="domain-probability"
            type="range"
            min="1"
            max="99"
            value={Math.round(probability * 100)}
            onChange={(e) => setProbability(Number(e.target.value) / 100)}
          />
          <div className="lesson-presets">
            {[
              [0.1, "不相信正确来源 · 10%"],
              [0.5, "有些把握 · 50%"],
              [0.9, "很有把握 · 90%"],
            ].map(([p, text]) => (
              <button
                key={p}
                aria-pressed={probability === p}
                onClick={() => setProbability(p)}
              >
                {text}
              </button>
            ))}
          </div>
          <div className="domain-bars" aria-label="各源域预测概率">
            {example.probabilities.map((p, i) => (
              <div className={i === 0 ? "true-domain" : ""} key={i}>
                <span>
                  源域 {i + 1}
                  {i === 0 ? " ✓" : ""}
                </span>
                <div className="prob-track">
                  <div style={{ width: `${p * 100}%` }} />
                </div>
                <b>{(p * 100).toFixed(1)}%</b>
              </div>
            ))}
          </div>
          <details>
            <summary>这些概率是怎么从“分数”得到的？</summary>
            <p>
              Softmax 把任意实数分数转成和为 1 的概率。本例让其他领域的分数都为
              0，仅改变真实领域分数；其他领域平分剩余概率。
            </p>
            <p className="lesson-numbers">
              分数 = [{f(example.logits[0])},{" "}
              {Array(count - 1)
                .fill("0")
                .join(", ")}
              ]
            </p>
            <MathText
              formula={String.raw`q_k=\frac{e^{z_k}}{\sum_j e^{z_j}}`}
            />
            <p>
              代码中的 cross_entropy
              直接接收分数，并在内部稳定地完成这些计算；不用提前给它做 Softmax。
            </p>
          </details>
        </section>
        <section className="lesson-card penalty-card">
          <h3>2 / 取出真实源域的概率，计算 −ln(p)</h3>
          <p>
            标签相当于一根“指针”：指向真实来源那一格。这里取出的是源域 1
            的概率，不是“模型猜得最大的那格”。
          </p>
          <div className="penalty-equation">
            <span>这条样本的惩罚</span>
            <strong>
              −ln({probability.toFixed(2)}) ={" "}
              <output data-testid="sample-penalty">
                {f(example.penalties[0])}
              </output>
            </strong>
          </div>
          <svg
            viewBox="0 0 360 164"
            role="img"
            aria-label="真实领域概率越大，负对数惩罚越小"
          >
            <path d="M35 12V135H340" fill="none" stroke="#b5c2d4" />
            <path
              d={Array.from({ length: 99 }, (_, i) => {
                const p = (i + 1) / 100;
                return `${i ? "L" : "M"}${35 + p * 300},${135 - -Math.log(p) * 25}`;
              }).join(" ")}
              fill="none"
              stroke="#b56c13"
              strokeWidth="3"
            />
            <circle
              cx={35 + probability * 300}
              cy={135 - example.penalties[0] * 25}
              r="6"
              fill="#b56c13"
              stroke="white"
              strokeWidth="2"
            />
            <text x="39" y="20">
              惩罚 −ln(p)
            </text>
            <text x="35" y="155">
              0%
            </text>
            <text x="300" y="155">
              100%
            </text>
            <text x="139" y="155">
              真实领域的概率 →
            </text>
          </svg>
          <p className="lesson-takeaway">
            10% → 2.303；50% → 0.693；90% → 0.105。
            <br />
            <strong>猜对得越有把握，惩罚越小。</strong>
          </p>
          <p>
            自然对数 ln
            让“对真实来源几乎不给概率”付出很大代价。它衡量的是概率分配，不只是答对／答错。
          </p>
        </section>
      </div>
      <section className="lesson-card batch-lesson">
        <h3>3 / 把一个 batch 中每条样本的惩罚取平均</h3>
        <p>
          本例只用 4 条假设样本便于手算；正式配置 batch_size=
          {model.config.batch_size}。后三条固定，第一条随上面的滑块变化。
        </p>
        <div className="batch-rows">
          {example.batchProbabilities.map((p, i) => (
            <div className={i === 0 ? "changing-row" : ""} key={i}>
              <b>样本 {i + 1}</b>
              <span>各自真实源域的概率 {(p * 100).toFixed(0)}%</span>
              <strong>−ln(p) = {f(example.penalties[i])}</strong>
            </div>
          ))}
        </div>
        <div className="batch-result">
          Ls = ({example.penalties.map(f).join(" + ")}) ÷ 4 ={" "}
          <strong data-testid="batch-mean">{f(example.mean)}</strong>
        </div>
        <MathText
          formula={String.raw`\mathcal L_s=-\frac{1}{B}\sum_{i=1}^{B}\ln q_{i,d_i}`}
        />
        <p className="symbol-key">
          B：样本数；dᵢ：第 i
          条样本的真实源域；qᵢ,dᵢ：模型分给这个真实源域的概率。上面的数字保留三位小数，计算使用完整精度。
        </p>
      </section>
      <section className="lesson-card update-lesson">
        <h3>4 / 加进总损失，推动领域分支学会辨认来源</h3>
        <div className="schedule-control">
          <label htmlFor="lesson-schedule">演示辅助项调度</label>
          <select
            id="lesson-schedule"
            value={scale}
            onChange={(e) => setScale(Number(e.target.value))}
          >
            <option value="1">完全开启 · s(t)=1</option>
            <option value="0.5">渐增示例 · s(t)=0.5</option>
            <option value="0">预热关闭 · s(t)=0</option>
          </select>
        </div>
        <div className="batch-result">
          本项贡献 = {loss.weight} × {scale} × {f(example.mean)} ={" "}
          <strong data-testid="weighted-domain-loss">
            {f(example.contribution)}
          </strong>
        </div>
        <p>
          当前配置权重 λs={loss.weight}；s(t)
          来自训练预热/渐增。这是本项加到总损失里的数值，其他五项仍有各自作用。
        </p>
        <div className="learning-direction">
          <b>
            {scale === 0 || Number(loss.weight) === 0
              ? "本项当前不推动参数更新"
              : "这项损失希望真实源域的分数提高"}
          </b>
          <p>
            反向信号经过<strong>领域分类器 → u → Hs → 掩码网络</strong>
            。这一条分支没有
            GRL，不经过路由、专家和真假分类头；冻结编码器不更新。
          </p>
          <p>
            这样训练，是希望 Hs 留下足够的来源线索，方便领域头辨认来源。它不保证
            Hc 已经去掉了领域信息，也不保证每个掩码值都朝同一方向变化。
          </p>
        </div>
        <details>
          <summary>再深一层：这个推动方向怎么得到？</summary>
          <MathText
            formula={String.raw`\frac{\partial(s\lambda_s\mathcal L_s)}{\partial z_{i,k}}=\frac{s\lambda_s}{B}(q_{i,k}-\mathbf1[k=d_i])`}
          />
          <p>
            本例第一条样本真实源域分数的梯度为 {f(example.trueScoreGradient)}
            。梯度下降会减去梯度；负号意味着仅考虑这一项时，它希望提高这个分数。实际参数更新还会合并其他损失，不保证一次更新后概率一定上升。
          </p>
        </details>
      </section>
    </article>
  );
}
