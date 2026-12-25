// Runs web/model.json in the browser. No libraries, no network, nothing is sent anywhere.
// predict(model, loan) gives the same numbers as scorecard/webmodel.py.

const missing = (v) => v === null || v === undefined || Number.isNaN(v);

function group(rule, v) {
  if (rule.cuts) {
    const x = missing(v) ? rule.middle : v;
    return rule.cuts.filter((c) => x > c).length;
  }
  return Object.hasOwn(rule.of, v) ? rule.of[v] : rule.rest;
}

function walk(nodes, row) {
  let n = nodes[0];
  while (n.length > 1) {
    const v = row[n[0]];
    const left = Array.isArray(n[1]) ? n[1].includes(v) : v <= n[1];
    n = nodes[left ? n[2] : n[3]];
  }
  return n[0];
}

export function predict(model, loan) {
  const { rules, start, odds, base, factor } = model.card;
  const points = {};
  let score = start;
  for (const n of model.inputs) {
    points[n] = rules[n].points[group(rules[n], loan[n])];
    score += points[n];
  }
  const row = model.inputs.map((n) => {
    if (model.words[n]) return model.words[n].indexOf(loan[n]);
    return missing(loan[n]) ? model.limits[n][1] : loan[n];
  });
  const sum = model.trees.reduce((s, t) => s + walk(t, row), 0);
  const against = (n) => rules[n].usual - points[n];
  const reasons = [...model.inputs].sort((a, b) => against(b) - against(a)).slice(0, 3);
  return {
    score,
    card: 1 / (1 + odds * Math.exp((score - base) / factor)),
    trees: 1 / (1 + Math.exp(-sum)),
    points,
    reasons: reasons.filter((n) => against(n) > 0),
  };
}

// Inputs beyond what the model has seen; its answer means little there.
export function outside(model, loan) {
  const far = Object.entries(model.limits)
    .filter(([n, [low, , high]]) => !missing(loan[n]) && !(low <= loan[n] && loan[n] <= high))
    .map(([n]) => n);
  return far.concat(Object.keys(model.words).filter((n) => !model.words[n].includes(loan[n])));
}
