// A teaching example, never a model prediction or an optimizer step.
export function domainLossExample(count, probability, weight, scale = 1) {
  if (
    !Number.isInteger(count) ||
    count < 2 ||
    probability <= 0 ||
    probability >= 1
  )
    throw Error("Expected at least two domains and 0 < probability < 1");
  const trueScore = Math.log((probability * (count - 1)) / (1 - probability));
  const logits = [trueScore, ...Array(count - 1).fill(0)];
  const max = Math.max(...logits);
  const exp = logits.map((x) => Math.exp(x - max));
  const probabilities = exp.map((x) => x / exp.reduce((a, b) => a + b, 0));
  const batchProbabilities = [probabilities[0], 0.6, 0.8, 0.4];
  const penalties = batchProbabilities.map((p) => -Math.log(p));
  const mean = penalties.reduce((a, b) => a + b, 0) / penalties.length;
  return {
    logits,
    probabilities,
    penalties,
    batchProbabilities,
    mean,
    contribution: mean * weight * scale,
    trueScoreGradient: ((probabilities[0] - 1) / 4) * weight * scale,
  };
}
