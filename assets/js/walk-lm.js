/* walk-lm.js: how a language model computes. Loaded by walk.js; the same file in every guide that uses it. */
(function () {
'use strict';
const WALK = typeof module !== 'undefined' && module.exports ? require('./walk.js') : window.WALK;
const { map, zip, flat, sum, mean, max, amax, T, dot, mul, range, clip, n, sg, list, norm, softmax } = WALK.h, add = WALK.add;
const N1 = x => n(x, 1), N2 = x => n(x, 2), N3 = x => n(x, 3), N4 = x => n(x, 4), TOK = ['The', 'boat', 'sails', 'home'], tk = { r: TOK }, tt = { r: TOK, c: TOK }, NEG = -Infinity;
const E4 = [[1.0, 0.2, -0.3, 0.5], [0.1, 1.1, 0.4, -0.6], [-0.4, 0.7, 0.9, 0.3], [0.6, -0.2, 0.8, 1.0]];

add('embed', {
  t: 'Embedding: a token number becomes a vector, and back',
  task: 'A tokenizer turns text into numbers. The embedding matrix has one row for each token, and looking up is nothing more than taking rows. With tied weights, the same matrix turns the final hidden state into a score for every token.',
  given: () => ({ id: [[2, 0, 3], 'Token numbers of a short text.', { ty: 'int32', fix: 1 }], E: [[[0.4, -0.2, 0.7], [-0.5, 0.9, 0.1], [0.8, 0.3, -0.6], [0.1, 0.6, 0.5], [-0.9, -0.1, 0.2]], 'Embedding matrix: 5 tokens × 3 numbers.', { d: 1, r: range(5).map(i => 'token ' + i) }], h: [[0.3, 0.8, 0.4], 'Final hidden state at the last position.', { d: 1 }] }),
  run({ id, E, h }, c, s) {
    const O = id.map(i => E[0].length && range(5).map(j => i === j ? 1 : 0)), X = id.map(i => E[i]), z = E.map(r => dot(r, h)), p = softmax(z);
    s('Write each number as a one-hot row', 'O_{ti} = [id_t = i]', ['id'], { O: [O, 'one 1 in each row', 'bool'] }, 'No real program builds this matrix. It shows that a lookup is a matrix product.');
    s('Look up the vectors', 'X = O E', ['O', 'E'], { X: [X, 'one vector for each token', { d: 1, r: id.map(i => 'token ' + i) }] }, 'In code: X = E[id]', (i, j) => `row ${id[i]} of E, column ${j + 1}: ${N1(X[i][j])}`);
    s('Score every token with the same matrix', 'z = E h', ['E', 'h'], { z: [z, 'one logit for each token of the vocabulary', { c: range(5).map(i => 'token ' + i) }] }, 'The layers of the model turn X into hidden states; h is the state at the last position.', (i, j) => `${E[j].map((v, k) => `(${N1(v)})(${N1(h[k])})`).join(' + ')} = ${N3(z[j])}`);
    s('Turn the scores into probabilities', 'p = softmax(z)', ['z'], { p: [p, 'distribution over the next token', { c: range(5).map(i => 'token ' + i) }] }, `most likely: token ${p.indexOf(Math.max(...p))}`);
  }
});

add('bpe', {
  t: 'Byte-pair encoding: learn tokens by merging pairs',
  task: 'The tokenizer starts from single characters. It counts which two neighbours occur together most often, makes them one token, and repeats.',
  ctl: [{ k: 'm', label: 'Merges', v: 3, o: [[1, '1'], [2, '2'], [3, '3'], [4, '4']] }],
  given: () => ({ words: [['low', 'lower', 'newest', 'widest'], 'Words of the training text.', { ty: 'text' }], f: [[5, 2, 6, 3], 'How often each word occurs.', 'count'] }),
  run({ words, f }, c, s) {
    let W = words.map(w => w.split('')); s('Split into characters', 'S = characters of words', ['words'], { S: [W.map(w => w.join(' ')), 'current pieces of each word', { ty: 'text' }] }, 'Real tokenizers start from bytes, so that every text can be written.');
    for (let m = 1; m <= c.m; m++) {
      const cnt = {}; W.forEach((w, i) => w.slice(1).forEach((b, k) => { const p = w[k] + ' ' + b; cnt[p] = (cnt[p] || 0) + f[i]; })); const ps = Object.keys(cnt).sort((a, b) => cnt[b] - cnt[a] || (a < b ? -1 : 1)), top = ps.slice(0, 6), [a, b] = top[0].split(' ');
      s(`Merge ${m}: count neighbouring pairs`, 'C(a, b) = Σ_{words} f · occurrences of a b', ['S', 'f'], { C: [[top.map(p => cnt[p])], 'the most frequent pairs; the first one wins', { ty: 'count', c: top.map(p => p.replace(' ', '·')) }] }, `“${a}” followed by “${b}” occurs ${cnt[top[0]]} times`);
      W = W.map(w => { const o = []; for (let i = 0; i < w.length; i++) if (w[i] === a && w[i + 1] === b) { o.push(a + b); i++; } else o.push(w[i]); return o; });
      s(`Merge ${m}: join the winner everywhere`, `S ← S with “${a}” “${b}” → “${a + b}”`, ['S', 'C'], { S: [W.map(w => w.join(' '))] }, `new token: ${a + b}`);
    }
    s('Count the tokens', 'L = pieces in each word', ['S'], { L: [W.map(w => w.length), 'tokens for each word', 'int32'] }, `the text needs ${sum(W.map((w, i) => w.length * f[i]))} tokens instead of ${sum(words.map((w, i) => w.length * f[i]))} characters`);
  }
});

add('attention', {
  t: 'Scaled dot-product attention with a causal mask',
  task: 'Four tokens. Each asks a question (Q), offers a key (K) and carries a value (V). The match of question and key decides how much of each value flows. A mask hides the tokens that come later.',
  ctl: [{ k: 'm', label: 'Mask', v: 1, o: [[1, 'Causal (decoder)'], [0, 'None (encoder)']] }],
  given: () => ({ X: [E4, 'One vector for each token: 4 tokens × 4 numbers.', { d: 1, ...tk }], 'W_Q': [[[0.8, 0.1], [-0.2, 0.7], [0.3, 0.4], [0.5, -0.3]], 'Query weights.', { d: 1 }], 'W_K': [[[0.6, -0.1], [0.4, 0.5], [-0.3, 0.8], [0.2, 0.3]], 'Key weights.', { d: 1 }], 'W_V': [[[0.5, 0.2], [0.1, 0.9], [0.7, -0.4], [-0.2, 0.6]], 'Value weights.', { d: 1 }] }),
  run({ X, 'W_Q': q, 'W_K': k, 'W_V': v }, c, s) {
    const Q = mul(X, q), K = mul(X, k), V = mul(X, v), S = mul(Q, T(K)), Z = map(S, u => u / Math.SQRT2), M = map(Z, (u, i, j) => c.m && j > i ? '−∞' : u), A = Z.map((r, i) => softmax(r.map((u, j) => c.m && j > i ? -1e9 : u))), O = mul(A, V);
    s('Project every token three times', 'Q = X W_Q,   K = X W_K,   V = X W_V', ['X', 'W_Q', 'W_K', 'W_V'], { Q: [Q, 'what each token looks for', tk], K: [K, 'what each token can be found by', tk], V: [V, 'what each token passes on', tk] }, '');
    s('Compare every query with every key', 'S = Q K^T', ['Q', 'K'], { S: [S, 'row: the token that looks; column: the token looked at', tt] }, '', (i, j) => `${Q[i].map((u, a) => `(${N3(u)})(${N3(K[j][a])})`).join(' + ')} = ${N3(S[i][j])}`);
    s('Scale', 'Z = @{S}{√d_k}', ['S'], { Z: [Z, 'scores of moderate size', tt] }, 'd_k = 2. Without this, long vectors would give huge scores and softmax would pick a single token.');
    s('Mask the future', 'M_{ij} = −∞   for j > i,   Z_{ij} otherwise', ['Z'], { M: [M, 'scores that softmax may see', tt] }, c.m ? 'A decoder predicts the next token, so it must not see it.' : 'No mask: an encoder may look in both directions.');
    s('Softmax over each row', 'A = softmax(M)', ['M'], { A: [A, 'attention weights; each row sums to 1', tt] }, '');
    s('Mix the values', 'O = A V', ['A', 'V'], { O: [O, 'new vector for each token', tk] }, '', (i, j) => `${A[i].map((u, a) => `${N3(u)}·(${N3(V[a][j])})`).join(' + ')} = ${N3(O[i][j])}`);
  }
});

add('mha', {
  t: 'Multi-head attention: split, attend, join',
  task: 'The same token vectors are cut into two halves. Each half attends on its own, so one head can follow grammar while another follows meaning. The results are put side by side and mixed.',
  given: () => ({ Q: [[[0.9, 0.1, -0.2, 0.6], [0.2, 1.0, 0.5, 0.1], [-0.3, 0.4, 1.1, -0.5]], 'Queries: 3 tokens × 4 numbers.', { d: 1 }], K: [[[0.8, 0.3, 0.1, 0.9], [0.1, 0.7, 0.6, -0.2], [0.5, -0.4, 0.9, 0.3]], 'Keys.', { d: 1 }], V: [[[1, 0, 0.5, 0.2], [0, 1, -0.3, 0.8], [0.4, 0.6, 1.0, -0.1]], 'Values.', { d: 1 }], 'W_O': [[[0.5, 0, 0.3, 0], [0, 0.5, 0, 0.3], [0.4, 0, 0.6, 0], [0, 0.4, 0, 0.6]], 'Output weights.', { d: 1 }] }),
  run({ Q, K, V, 'W_O': W }, c, s) {
    const H = M => [0, 1].map(h => flat(M.map(r => r.slice(2 * h, 2 * h + 2)))), ch = { ch: [3, 2], r: ['head 1', 'head 2'], d: 1 }, un = r => range(3).map(i => r.slice(2 * i, 2 * i + 2)), q = H(Q), k = H(K), v = H(V), A = [0, 1].map(h => flat(mul(un(q[h]), T(un(k[h]))).map(r => softmax(r.map(x => x / Math.SQRT2))))), O = [0, 1].map(h => flat(mul(range(3).map(i => A[h].slice(3 * i, 3 * i + 3)), un(v[h])))), C = range(3).map(i => [...un(O[0])[i], ...un(O[1])[i]]);
    s('Reshape into heads', 'q = split(Q),   k = split(K),   v = split(V)', ['Q', 'K', 'V'], { q: [q, '2 heads × 3 tokens × 2 numbers', ch], k: [k, 'keys of each head', ch], v: [v, 'values of each head', ch] }, 'Nothing is computed. The numbers are only grouped differently.');
    s('Attend in each head', 'A_h = softmax(@{q_h k_h^T}{√d_h})', ['q', 'k'], { A: [A, 'one 3 × 3 attention map for each head', { ch: [3, 3], r: ['head 1', 'head 2'] }] }, 'd_h = 4 / 2 = 2');
    s('Mix the values of each head', 'o_h = A_h v_h', ['A', 'v'], { o: [O, 'one small output for each head', { ch: [3, 2], r: ['head 1', 'head 2'] }] }, '');
    s('Join the heads', 'C = [o_1 | o_2]', ['o'], { C: [C, '3 tokens × 4 numbers again'] }, '');
    s('Mix them', 'Y = C W_O', ['C', 'W_O'], { Y: [mul(C, W), 'output of the attention layer'] }, 'Without W_O, the heads could never exchange what they found.');
  }
});

add('rope', {
  t: 'Rotary position embedding: turn queries and keys by their position',
  task: 'Pairs of numbers in a query or key are treated as arrows and turned. The angle grows with the position. The dot product of two turned arrows then depends only on how far apart the tokens are.',
  ctl: [{ k: 'd', label: 'Move both tokens by', v: 0, o: [[0, '0'], [5, '5 positions'], [50, '50 positions']] }],
  given: () => ({ q: [[0.8, 0.3, -0.5, 0.9], 'Query: two pairs of numbers.', { d: 1 }], k: [[0.6, -0.4, 0.7, 0.2], 'Key.', { d: 1 }], pos: [[5, 2], 'Positions of the query and of the key.', { ty: 'int32', c: ['query', 'key'] }] }),
  run({ q, k, pos }, c, s) {
    const P = pos.map(p => p + c.d), th = [1, 0.01], ang = P.map(p => th.map(t => p * t)), rot = (x, a) => [0, 1].flatMap(i => { const [u, v] = [x[2 * i], x[2 * i + 1]], [C, S] = [Math.cos(a[i]), Math.sin(a[i])]; return [u * C - v * S, u * S + v * C]; }), qr = rot(q, ang[0]), kr = rot(k, ang[1]);
    s('One turning speed for each pair', 'θ_i = 10000^{−2i/d}', [], { θ: [th, 'radians for each position: the first pair turns fast, the last slowly', { d: 2, c: ['pair 1', 'pair 2'] }] }, 'd = 4: 10000^0 = 1 and 10000^{−1/2} = 0.01');
    s('Angles', 'φ = (pos + shift) · θ', ['pos', 'θ'], { φ: [ang, 'angle of each pair, for the query and for the key', { d: 2, r: ['query', 'key'], c: ['pair 1', 'pair 2'] }] }, `shift = ${c.d}`, (i, j) => `${P[i]} · ${th[j]} = ${N2(ang[i][j])}`);
    s('Turn the pairs', "(a, b)' = (a cos φ − b sin φ,   a sin φ + b cos φ)", ['q', 'k', 'φ'], { "q'": [qr, 'turned query'], "k'": [kr, 'turned key'] }, 'The lengths do not change.', { "q'": (i, j) => { const p = j >> 1, a = ang[0][p]; return j % 2 ? `${N1(q[2 * p])} · sin ${N2(a)} ${sg(q[2 * p + 1], 1)} · cos ${N2(a)} = ${N3(qr[j])}` : `${N1(q[2 * p])} · cos ${N2(a)} − (${N1(q[2 * p + 1])}) · sin ${N2(a)} = ${N3(qr[j])}`; } });
    s('Score as usual', "s = q' · k'", ["q'", "k'"], { s: [dot(qr, kr), 'attention score'] }, `without rotation: ${N3(dot(q, k))}`);
    s('It depends only on the distance', 's = Σ_{pairs} |q_i| |k_i| cos(angle between them + (p_q − p_k) θ_i)', ['pos'], { Δ: [P[0] - P[1], 'distance of the two tokens; the same for every shift', 'int32'] }, 'Move both tokens: the turned vectors change and s stays the same.');
  }
});

add('norm', {
  t: 'LayerNorm, RMSNorm and BatchNorm: over which numbers is the mean taken?',
  task: 'All three bring activations to a standard size. LayerNorm and RMSNorm look at one token at a time, so they work with any batch. BatchNorm looks at one feature across the batch.',
  ctl: [{ k: 'm', label: 'Norm', v: 'layer', o: [['layer', 'LayerNorm'], ['rms', 'RMSNorm'], ['batch', 'BatchNorm']] }],
  given: () => ({ X: [[[2.0, -1.0, 0.5, 3.5], [0.2, 0.4, -0.6, 0.0], [10, 8, -4, 6]], '3 tokens (or images) × 4 features.', { d: 1 }], γ: [[1.0, 0.5, 2.0, 1.0], 'Trained scale of each feature.', { d: 1 }] }),
  run({ X, γ: g }, c, s) {
    const G = c.m === 'batch' ? T(X) : X, mu = G.map(r => c.m === 'rms' ? 0 : mean(r)), sd = G.map((r, i) => Math.sqrt(mean(r.map(v => (v - mu[i]) ** 2)))), k = (i, j) => c.m === 'batch' ? j : i, Z = map(X, (v, i, j) => (v - mu[k(i, j)]) / (sd[k(i, j)] + 1e-6)), Y = map(Z, (v, i, j) => v * g[j]), w = c.m === 'batch' ? 'feature' : 'token';
    s(c.m === 'rms' ? 'No mean is subtracted' : 'Take the mean', c.m === 'rms' ? 'μ = 0' : `μ = mean of X over each ${w}`, ['X'], { μ: [mu, `one number for each ${w}`] }, c.m === 'batch' ? 'Columns are averaged: the result depends on the other images of the batch.' : 'Rows are treated one by one: no token depends on another.');
    s('Measure the size', c.m === 'rms' ? 'σ = √(mean(X^2))' : 'σ = √(mean((X − μ)^2))', ['X', 'μ'], { σ: [sd, c.m === 'rms' ? 'root mean square' : 'standard deviation'] }, '', (i, j) => `√(mean of ${G[j].map(v => `(${N1(v)}${mu[j] ? ' − ' + N3(mu[j]).replace(/^−/, '−') : ''})^2`).slice(0, 4).join(', ')}) = ${N3(sd[j])}`);
    s('Normalise', 'Z = @{X − μ}{σ + ε}', ['X', 'μ', 'σ'], { Z: [Z, 'values of standard size'] }, '', (i, j) => `@{${N1(X[i][j])} − ${N3(mu[k(i, j)])}}{${N3(sd[k(i, j)])}} = ${N3(Z[i][j])}`);
    s('Scale again', 'Y = γ · Z', ['γ', 'Z'], { Y: [Y, 'output; γ lets the network choose the size it needs'] }, c.m === 'batch' ? 'At inference, running averages of μ and σ are used instead of the batch.' : 'Look at row 3: its values were ten times larger, and now they are not.');
  }
});

add('kvcache', {
  t: 'KV cache: do not compute the past again',
  task: 'To write token 4, the model needs keys and values of tokens 1 to 3. They have not changed since the last step, so they are kept. Only the row of the new token is computed.',
  given: () => ({ 'K_c': [[[0.7, 0.2], [0.1, 0.9], [0.5, -0.3]], 'Cached keys of tokens 1 to 3.', { d: 1, r: ['t 1', 't 2', 't 3'] }], 'V_c': [[[0.4, 0.6], [0.8, -0.1], [0.2, 0.5]], 'Cached values.', { d: 1, r: ['t 1', 't 2', 't 3'] }], x: [[0.6, -0.2, 0.9], 'Hidden state of the new token.', { d: 1 }], 'W_Q': [[[0.5, 0.1], [0.3, 0.7], [-0.2, 0.6]], 'Query weights.', { d: 1 }], 'W_K': [[[0.4, -0.3], [0.2, 0.5], [0.6, 0.1]], 'Key weights.', { d: 1 }], 'W_V': [[[0.7, 0.2], [-0.1, 0.4], [0.3, 0.8]], 'Value weights.', { d: 1 }] }),
  run({ 'K_c': Kc, 'V_c': Vc, x, 'W_Q': a, 'W_K': b, 'W_V': d }, c, s) {
    const q = mul([x], a)[0], k = mul([x], b)[0], v = mul([x], d)[0], K = [...Kc, k], V = [...Vc, v], z = K.map(r => dot(r, q) / Math.SQRT2), p = softmax(z), rl = { r: ['t 1', 't 2', 't 3', 't 4'] };
    s('Project only the new token', 'q = x W_Q,   k = x W_K,   v = x W_V', ['x', 'W_Q', 'W_K', 'W_V'], { q: [q, 'query of token 4'], k: [k, 'key of token 4'], v: [v, 'value of token 4'] }, '1 row instead of 4');
    s('Append to the cache', 'K_c ← [K_c ; k],   V_c ← [V_c ; v]', ['K_c', 'V_c', 'k', 'v'], { 'K_c': [K, null, rl], 'V_c': [V, null, rl] }, 'The cache grows by one row for each token, layer and head.');
    s('Score the new query against all keys', 'z = @{K_c q}{√d}', ['K_c', 'q'], { z: [z, 'one score for each token so far', { c: rl.r }] }, 'No mask is needed, because the cache holds only the past.', (i, j) => `@{(${N3(K[j][0])})(${N3(q[0])}) + (${N3(K[j][1])})(${N3(q[1])})}{√2} = ${N3(z[j])}`);
    s('Weights and output', 'a = softmax(z),   o = V_c^T a', ['z', 'V_c'], { a: [p, 'attention of token 4', { c: rl.r }], o: [T(V).map(r => dot(r, p)), 'output for token 4'] }, '');
    s('Work saved', 'without a cache: 1 + 2 + … + T rows,   with a cache: T rows', [], { rows: [[10, 4], 'token rows projected while writing 4 tokens', { ty: 'count', c: ['no cache', 'cache'] }] }, 'Memory for one layer: 2 · heads · d_{head} · tokens · bytes. That is what fills the GPU at long context.');
  }
});

add('sampling', {
  t: 'Sampling: temperature, top-k and top-p',
  task: 'The model gives a score to every token. Temperature sharpens or flattens the distribution, top-k and top-p remove the unlikely tail, and a random number picks the word.',
  ctl: [{ k: 'T', label: 'Temperature', v: 0.8, o: [[0.3, '0.3'], [0.8, '0.8'], [1, '1.0'], [1.5, '1.5']] }, { k: 'k', label: 'Top-k', v: 5, o: [[2, '2'], [5, '5'], [6, 'off']] }, { k: 'p', label: 'Top-p', v: 0.9, o: [[0.5, '0.5'], [0.9, '0.9'], [1, 'off']] }],
  given: () => ({ z: [[3.2, 2.6, 1.9, 0.8, 0.1, -1.5], 'Logits.', { d: 1, c: ['home', 'away', 'north', 'fast', 'blue', 'xq'] }], u: [0.72, 'A random number between 0 and 1.', { d: 2 }] }),
  run({ z, u }, c, s) {
    const V = ['home', 'away', 'north', 'fast', 'blue', 'xq'], cc = { c: V }, zt = z.map(v => v / c.T), p = softmax(zt), od = range(6).sort((a, b) => p[b] - p[a]), kk = range(6).map(i => od.indexOf(i) < c.k ? 1 : 0), pk = p.map((v, i) => v * kk[i]), qk = pk.map(v => v / sum(pk)); let a = 0; const kp = Array(6).fill(0); for (const i of od) { if (a < c.p - 1e-12 && qk[i] > 0) { kp[i] = 1; a += qk[i]; } } const r = qk.map((v, i) => v * kp[i]), f = r.map(v => v / sum(r)); let cs = 0; const cum = f.map(v => (cs += v)), pick = cum.findIndex(v => clip(u, 0, 0.999999) < v);
    s('Divide by the temperature', 'z_T = @{z}{T}', ['z'], { 'z_T': [zt, 'scaled scores', { d: 2, ...cc }] }, `T = ${c.T}: ${c.T < 1 ? 'differences grow' : c.T > 1 ? 'differences shrink' : 'nothing changes'}`);
    s('Softmax', 'p = softmax(z_T)', ['z_T'], { p: [p, 'probabilities', cc] }, '');
    s('Keep the k most likely', 'q = @{p · [rank ≤ k]}{Σ}', ['p'], { q: [qk, 'renormalised after top-k', cc] }, `k = ${c.k === 6 ? 'off' : c.k}`);
    s('Keep the smallest set that reaches p', 'keep words in order of q until their sum is ≥ top-p,   f = @{q · keep}{Σ}', ['q'], { keep: [kp, '1 for words that stay', { ty: 'bool', ...cc }], f: [f, 'final distribution', cc] }, `top-p = ${c.p}`);
    s('Draw', 'F = cumulative sum of f,   token = first i with F_i > u', ['f', 'u'], { F: [cum, 'running sum', cc], token: [V[pick], 'the next word', { ty: 'text' }] }, `u = ${N2(u)} falls into “${V[pick]}”. Greedy decoding would always take “${V[od[0]]}”.`);
  }
});

add('lmloss', {
  t: 'The language-model loss: how surprised was the model?',
  task: 'At every position the model predicts the next token. The loss is the negative logarithm of the probability it gave to the token that really came. Positions that should not be learned, such as the user’s question, are masked.',
  ctl: [{ k: 'm', label: 'Learn from', v: 1, o: [[1, 'All positions (pre-training)'], [0, 'Only the answer (fine-tuning)']] }],
  given: () => ({ Z: [[[2.0, 0.5, -1.0, 0.1], [0.3, 1.8, 0.2, -0.5], [-0.4, 0.6, 2.4, 0.9], [0.2, -0.1, 0.4, 1.1]], 'Logits: 4 positions × 4 tokens.', { d: 1, r: range(4).map(i => 'pos ' + (i + 1)) }], y: [[0, 2, 2, 3], 'Token that really came next.', { ty: 'int32', fix: 1 }] }),
  run({ Z, y }, c, s) {
    const m = c.m ? [1, 1, 1, 1] : [0, 0, 1, 1], P = Z.map(softmax), l = P.map((p, i) => -Math.log(p[y[i]])), L = sum(l.map((v, i) => v * m[i])) / sum(m), pc = { c: range(4).map(i => 'pos ' + (i + 1)) }, G = P.map((p, i) => p.map((v, j) => m[i] * (v - (j === y[i] ? 1 : 0)) / sum(m)));
    s('Softmax at every position', 'P = softmax(Z)', ['Z'], { P: [P, 'predicted probabilities; the real next token is framed', { hl: (i, j) => j === y[i], r: range(4).map(i => 'pos ' + (i + 1)) }] }, '');
    s('Surprise', 'ℓ_t = −ln P[t, y_t]', ['P', 'y'], { ℓ: [l, 'loss at each position, in nats', pc] }, '', (i, j) => `−ln ${N3(P[j][y[j]])} = ${N3(l[j])}`);
    s('Mask', 'm_t = 1 where the model should learn', [], { m: [m, 'loss mask', { ty: 'bool', ...pc }] }, c.m ? 'Pre-training learns from every token.' : 'Positions 1 and 2 belong to the prompt.');
    s('Average', 'L = @{Σ m · ℓ}{Σ m}', ['m', 'ℓ'], { L: [L, 'training loss', { d: 4 }], PPL: [Math.exp(L), 'perplexity e^L: between how many equally likely tokens the model hesitates'] }, `L = ${N4(L)},  perplexity ${N3(Math.exp(L))},  ${N3(L / Math.LN2)} bits per token`);
    s('Gradient', 'G = @{m · (P − onehot(y))}{Σ m}', ['P', 'y', 'm'], { G: [G, 'gradient at the logits: only the right token is pushed up'] }, '', (i, j) => `${m[i]} · (${N3(P[i][j])} − ${j === y[i] ? 1 : 0}) / ${sum(m)} = ${N3(G[i][j])}`);
  }
});

add('moe', {
  t: 'Mixture of experts: send every token to two specialists',
  task: 'A router scores the experts for each token. Only the best two run, and their outputs are mixed. The model can hold many weights while each token uses only a few.',
  ctl: [{ k: 'k', label: 'Experts for each token', v: 2, o: [[1, '1'], [2, '2'], [4, 'all 4']] }],
  given: () => ({ X: [[[1.0, 0.2], [-0.3, 0.9], [0.8, -0.6]], 'Three tokens × 2 features.', { d: 1 }], R: [[[1.2, -0.4, 0.3, 0.8], [0.1, 1.1, -0.7, 0.4]], 'Router weights: 2 features × 4 experts.', { d: 1 }], E: [[[0.5, 0.1, -0.2, 0.7], [0.9, -0.3, 0.4, 0.2], [-0.1, 0.8, 0.6, -0.5], [0.3, 0.3, 0.1, 0.9]], 'Four experts, each a 2 × 2 weight.', { d: 1, ch: [2, 2], r: range(4).map(i => 'expert ' + (i + 1)) }] }),
  run({ X, R, E }, c, s) {
    const Z = mul(X, R), id = Z.map(r => range(4).sort((a, b) => r[b] - r[a]).slice(0, c.k)), G = Z.map((r, i) => { const e = r.map((v, j) => id[i].includes(j) ? Math.exp(v) : 0); return e.map(v => v / sum(e)); }), ld = T(G).map(r => r.filter(v => v > 0).length), Y = X.map((x, i) => [0, 1].map(o => sum(G[i].map((g, j) => g * (x[0] * E[j][o] + x[1] * E[j][2 + o]))))), p = Z.map(softmax), im = T(p).map(mean), cx = { c: range(4).map(i => 'expert ' + (i + 1)) }, f = ld.map(v => v / sum(ld));
    s('Route', 'Z = X R', ['X', 'R'], { Z: [Z, 'score of each expert for each token', cx] }, '', (i, j) => `(${N1(X[i][0])})(${N1(R[0][j])}) + (${N1(X[i][1])})(${N1(R[1][j])}) = ${N3(Z[i][j])}`);
    s('Keep the best', 'G = softmax over the top-k of Z,   0 for the others', ['Z'], { G: [G, 'gate weights; each row sums to 1', cx] }, `k = ${c.k}`);
    s('Run the chosen experts and mix', 'Y_t = Σ_e G_{te} · (X_t E_e)', ['G', 'X', 'E'], { Y: [Y, 'output of the layer'] }, `${3 * c.k} expert calls instead of 12`);
    s('Count the load', 'load_e = number of tokens with G_{te} > 0', ['G'], { load: [ld, 'tokens sent to each expert', { ty: 'count', ...cx }] }, 'If one expert gets everything, the others never learn, and in a cluster its GPU becomes the bottleneck.');
    s('Penalty for imbalance', 'aux = N · Σ_e f_e · p̄_e', ['load', 'Z'], { f: [f, 'share of tokens', cx], 'p̄': [im, 'mean routing probability', cx], aux: [4 * dot(f, im), 'balance loss: 1 if perfectly even, larger if not'] }, `4 · ${N3(dot(f, im))} = ${N3(4 * dot(f, im))}. DeepSeek-V3 balances without a loss, by adding a small bias to Z.`);
  }
});

add('ssm', {
  t: 'State space model: a memory of fixed size',
  task: 'Instead of looking back at all tokens, the layer keeps a small state. At every token it lets the state fade a little, adds the new input and reads the output. The cost for each token does not grow with the length of the text.',
  given: () => ({ x: [[1.0, 0.0, 0.0, 2.0, 0.0], 'Input over five time steps.', { d: 1 }], a: [[-0.1, -1.0], 'Decay rate of each state: one slow, one fast.', { d: 1 }], B: [[1.0, 1.0], 'How the input enters.', { d: 1 }], C: [[0.6, 0.4], 'How the output reads the state.', { d: 1 }], Δ: [0.5, 'Step size. Mamba computes it from the input.', { d: 1 }] }),
  run({ x, a, B, C, Δ: D }, c, s) {
    const Ab = a.map(v => Math.exp(v * D)), Bb = a.map((v, i) => (Ab[i] - 1) / v * B[i]), H = []; let h = [0, 0]; x.forEach(u => { h = h.map((v, i) => Ab[i] * v + Bb[i] * u); H.push(h); }); const y = H.map(h => dot(C, h)), tc = range(5).map(i => 't ' + (i + 1)), K = range(5).map(t => sum(C.map((k, i) => k * Ab[i] ** t * Bb[i])));
    s('Make the continuous system discrete', 'Ā = e^{aΔ},   B̄ = @{Ā − 1}{a} · B', ['a', 'Δ', 'B'], { 'Ā': [Ab, 'what is left of the state after one step'], 'B̄': [Bb, 'how much of the input is added'] }, '', { 'Ā': (i, j) => `e^{${N1(a[j])} · ${N1(D)}} = ${N3(Ab[j])}` });
    s('Step through the text', 'h_t = Ā · h_{t−1} + B̄ · x_t', ['Ā', 'B̄', 'x'], { h: [T(H), 'both states over time; the slow one remembers', { r: ['slow', 'fast'], c: tc }] }, '', (i, t) => `${N3(Ab[i])} · ${N3(t ? H[t - 1][i] : 0)} + ${N3(Bb[i])} · ${N1(x[t])} = ${N3(H[t][i])}`);
    s('Read the output', 'y = C h', ['C', 'h'], { y: [y, 'output at each step', { c: tc }] }, '');
    s('The same as a convolution', 'k_t = C · Ā^{t} · B̄', ['C', 'Ā', 'B̄'], { k: [K, 'kernel: answer to a single 1 at the start', { c: tc }] }, 'In training all steps are computed at once with this kernel. In generation the recurrence needs only the state.');
    s('Check', 'y_t = Σ_j k_j · x_{t−j}', ['k', 'x'], { "y'": [x.map((_, t) => sum(range(t + 1).map(j => K[j] * x[t - j]))), 'the same numbers as y', { c: tc }] }, 'In Mamba, Δ, B and C depend on the input, so the layer can choose what to remember. Then only the recurrence works.');
  }
});

add('contrastive', {
  t: 'CLIP: match pictures and sentences in one table',
  task: 'Three images and their three captions are embedded in the same space. Every image should be most similar to its own caption, and the other way round. The whole batch serves as wrong answers.',
  ctl: [{ k: 't', label: 'Temperature', v: 0.1, o: [[1, '1.0'], [0.1, '0.1'], [0.03, '0.03']] }],
  given: () => ({ I: [[[0.9, 0.2, 0.1], [0.1, 0.8, 0.4], [0.3, -0.2, 0.9]], 'Image embeddings.', { d: 1, r: ['photo: cat', 'photo: boat', 'photo: tree'] }], C: [[[0.8, 0.1, 0.3], [0.2, 0.9, 0.1], [0.1, 0.3, 0.7]], 'Caption embeddings.', { d: 1, r: ['“a cat”', '“a boat”', '“a tree”'] }] }),
  run({ I, C }, c, s) {
    const u = M => M.map(r => r.map(v => v / norm(r))), A = u(I), B = u(C), S = mul(A, T(B)), Z = map(S, v => v / c.t), P = Z.map(softmax), Q = T(T(Z).map(softmax)), o = { r: ['cat', 'boat', 'tree'], c: ['“a cat”', '“a boat”', '“a tree”'] }, li = mean(P.map((r, i) => -Math.log(r[i]))), lt = mean(range(3).map(i => -Math.log(Q[i][i])));
    s('Bring every vector to length 1', 'Î = @{I}{‖I‖},   Ĉ = @{C}{‖C‖}', ['I', 'C'], { 'Î': [A, 'unit image vectors', { r: ['cat', 'boat', 'tree'] }], 'Ĉ': [B, 'unit caption vectors', { r: o.c }] }, '');
    s('All similarities at once', 'S = Î Ĉ^T', ['Î', 'Ĉ'], { S: [S, 'cosine of every pair; the right pairs are on the diagonal', { ...o, hl: (i, j) => i === j }] }, '');
    s('Divide by the temperature', 'Z = @{S}{τ}', ['S'], { Z: [Z, 'logits', { d: 2, ...o }] }, `τ = ${c.t}. CLIP learns it, and ends near 0.01.`);
    s('Which caption belongs to each image?', 'P = softmax over the rows of Z', ['Z'], { P: [P, 'probability of each caption', o] }, `loss: ${N4(li)}`);
    s('Which image belongs to each caption?', 'Q = softmax over the columns of Z', ['Z'], { Q: [Q, 'probability of each image', o] }, `loss: ${N4(lt)}`);
    s('Symmetric loss', 'L = −½ · (mean ln diag(P) + mean ln diag(Q))', ['P', 'Q'], { L: [(li + lt) / 2, 'contrastive loss', { d: 4 }] }, 'SigLIP asks a yes-or-no question for every pair instead, which needs no softmax over the batch.');
  }
});

add('rag', {
  t: 'Retrieval: find the passages before answering',
  task: 'The question and all passages are embedded. The nearest passages are fetched, a word-based ranking is mixed in, and the best ones go into the prompt.',
  ctl: [{ k: 'k', label: 'Passages to fetch', v: 2, o: [[1, '1'], [2, '2'], [3, '3']] }],
  given: () => ({ q: [[0.8, 0.1, 0.5], 'Embedding of the question.', { d: 1 }], D: [[[0.7, 0.2, 0.6], [0.1, 0.9, 0.2], [0.9, -0.3, 0.1], [0.3, 0.1, 0.9]], 'Embeddings of four passages.', { d: 1, r: range(4).map(i => 'passage ' + (i + 1)) }], w: [[1.2, 0.0, 0.4, 3.1], 'Word score (BM25) of each passage: passage 4 contains a rare word of the question.', { d: 1 }] }),
  run({ q, D, w }, c, s) {
    const cc = { c: range(4).map(i => 'p ' + (i + 1)) }, sm = D.map(r => dot(r, q) / norm(r) / norm(q)), rk = v => { const o = range(4).sort((a, b) => v[b] - v[a]); return range(4).map(i => o.indexOf(i) + 1); }, a = rk(sm), b = rk(w), f = a.map((v, i) => 1 / (60 + v) + 1 / (60 + b[i])), top = range(4).sort((x, y) => f[y] - f[x]).slice(0, c.k);
    s('Compare directions', 's = @{D q}{‖D‖ ‖q‖}', ['D', 'q'], { s: [sm, 'cosine similarity of the question with each passage', cc] }, '', (i, j) => `@{${N3(dot(D[j], q))}}{${N3(norm(D[j]))} · ${N3(norm(q))}} = ${N3(sm[j])}`);
    s('Rank by meaning and by words', 'r_s = rank(s),   r_w = rank(w)', ['s', 'w'], { 'r_s': [a, 'place in the vector search', { ty: 'int32', ...cc }], 'r_w': [b, 'place in the word search', { ty: 'int32', ...cc }] }, 'The two scores have different units, so only the ranks are compared.');
    s('Fuse the rankings', 'f = @{1}{60 + r_s} + @{1}{60 + r_w}', ['r_s', 'r_w'], { f: [f, 'reciprocal rank fusion', { d: 5, ...cc }] }, '', (i, j) => `1/${60 + a[j]} + 1/${60 + b[j]} = ${n(f[j], 5)}`);
    s('Take the best', 'top = k largest f', ['f'], { top: [top.map(i => i + 1), 'passages that go into the prompt', 'int32'] }, `k = ${c.k}. A reranker would now read question and passages together and sort once more.`);
    s('Measure it', 'recall@k = @{relevant passages in top}{relevant passages}', ['top'], { recall: [[0, 3].filter(i => top.includes(i)).length / 2, 'if passages 1 and 4 hold the answer', { d: 2 }] }, 'What is not fetched cannot be used.');
  }
});

add('merge', {
  t: 'Merging models: add what each has learned',
  task: 'Two fine-tuned models started from the same base. The difference to the base is what each has learned: a task vector. These vectors can be added, scaled or subtracted without any training.',
  ctl: [{ k: 'λ', label: 'Strength λ', v: 0.7, o: [[0.3, '0.3'], [0.7, '0.7'], [1, '1.0']] }],
  given: () => ({ 'W_0': [[[0.5, -0.2, 0.1], [0.3, 0.7, -0.4]], 'Base weights.', { d: 1 }], 'W_1': [[[0.8, -0.1, 0.1], [0.2, 0.7, -0.1]], 'Fine-tuned on code.', { d: 1 }], 'W_2': [[[0.6, -0.5, 0.0], [0.6, 0.7, -0.2]], 'Fine-tuned on maths.', { d: 1 }] }),
  run({ 'W_0': W0, 'W_1': A, 'W_2': B }, c, s) {
    const sb = (X, Y) => zip(X, Y, (x, y) => x - y), a = sb(A, W0), b = sb(B, W0), S = zip(a, b, (x, y) => x + y), sgn = map(S, v => Math.abs(v) < 1e-12 ? 0 : Math.sign(v)), av = M => map(M, (v, i, j) => Math.abs(v) > 1e-12 && Math.sign(v) === sgn[i][j] ? 1 : 0), ca = av(a), cb = av(b), t = map(sgn, (v, i, j) => (ca[i][j] + cb[i][j]) ? (a[i][j] * ca[i][j] + b[i][j] * cb[i][j]) / (ca[i][j] + cb[i][j]) : 0);
    s('Task vectors', 'τ_1 = W_1 − W_0,   τ_2 = W_2 − W_0', ['W_1', 'W_2', 'W_0'], { 'τ_1': [a, 'what the first model learned', { d: 2 }], 'τ_2': [b, 'what the second model learned', { d: 2 }] }, '');
    s('Plain sum', 'W_{sum} = W_0 + λ · (τ_1 + τ_2)', ['W_0', 'τ_1', 'τ_2'], { 'W_{sum}': [zip(W0, S, (x, y) => x + c.λ * y), 'task arithmetic', { d: 2 }] }, `λ = ${c.λ}. Where the signs disagree, the two cancel each other.`);
    s('TIES: vote on the sign', 'σ = sign(τ_1 + τ_2)', ['τ_1', 'τ_2'], { σ: [sgn, 'direction with more weight behind it', { ty: 'int8' }] }, '');
    s('Average only those who agree', 'τ = mean of the τ_i with sign σ', ['τ_1', 'τ_2', 'σ'], { τ: [t, 'merged task vector', { d: 3 }] }, '', (i, j) => `${N2(a[i][j])} and ${N2(b[i][j])} → ${N3(t[i][j])}`);
    s('Add it to the base', 'W = W_0 + λ · τ', ['W_0', 'τ'], { W: [zip(W0, t, (x, y) => x + c.λ * y), 'merged model', { d: 3 }] }, 'It works because fine-tuned models stay close to their common start.');
  }
});
})();
