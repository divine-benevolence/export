/* Shared figure helpers, two generic labs, the periodic table, the video page and the progress strip.
   Used by JAX Essentials, Export, Hugging Face, Security and Computational Photography. The same file in each. */
(function (root) {
  'use strict';
  var V = root.V, M = Math, R = V.rect, T = V.t, L = V.line, P = V.path, h = V.h;
  V.rr = function (n, f) { var a = []; for (var i = 0; i < n; i++) a.push(f(i)); return a; };
  /* sign and size as a colour: warm = up, cool = down */
  V.tone = function (v, m) { var p = M.min(1, M.abs(v) / (m || 1)); return 'fill:color-mix(in oklab,var(' + (v < 0 ? '--c1' : '--acc') + ') ' + M.round(p * 100) + '%,var(--sunk))'; };
  V.ink = function (v) { return 'fill:color-mix(in oklab,var(--ink) ' + M.round(M.max(0, M.min(1, v)) * 100) + '%,var(--sunk))'; };
  V.mix = function (c, p) { return 'fill:color-mix(in oklab,var(--c' + c + ') ' + p + '%,var(--surface))'; };

  /* boxes and arrows. o = { w, h, n: { id: [x, y, w, h, title, 'sub|sub', cls] }, e: [[from, to, label, cls, dy]], x: [extra nodes], t: title } */
  V.flow = function (o) {
    var g = [], N = o.n;
    (o.e || []).forEach(function (e) {
      var a = N[e[0]], b = N[e[1]], ax = a[0] + a[2] / 2, ay = a[1] + a[3] / 2, bx = b[0] + b[2] / 2, by = b[1] + b[3] / 2, x1, y1, x2, y2;
      var ox = M.min(a[0] + a[2], b[0] + b[2]) - M.max(a[0], b[0]), oy = M.min(a[1] + a[3], b[1] + b[3]) - M.max(a[1], b[1]);
      if (ox > 8 && oy <= 8) { x1 = x2 = M.max(a[0], b[0]) + ox / 2; if (by > ay) { y1 = a[1] + a[3]; y2 = b[1]; } else { y1 = a[1]; y2 = b[1] + b[3]; } }
      else if (oy > 8) { y1 = y2 = M.max(a[1], b[1]) + oy / 2 + (e[4] || 0); if (bx > ax) { x1 = a[0] + a[2]; x2 = b[0]; } else { x1 = a[0]; x2 = b[0] + b[2]; } }
      else { x1 = bx > ax ? a[0] + a[2] : a[0]; y1 = ay; x2 = bx > ax ? b[0] : b[0] + b[2]; y2 = by; }
      g.push(V.arrow(x1, y1, x2, y2, e[3]));
      if (e[2]) { var v = M.abs(x1 - x2) < 4; g.push(T(v ? x1 + 8 : (x1 + x2) / 2, v ? (y1 + y2) / 2 + 4 : (y1 + y2) / 2 - 7, e[2], 'sm dim ' + (v ? '' : 'm'))); }
    });
    Object.keys(N).forEach(function (k) {
      var b = N[k], sub = b[5] ? b[5].split('|') : [], th = 17, sh = 15, H = th + sub.length * sh, y0 = b[1] + (b[3] - H) / 2 + 13;
      g.push(R(b[0], b[1], b[2], b[3], b[6] || 'bx', { rx: 5 }));
      if (b[4]) g.push(T(b[0] + b[2] / 2, y0, b[4], 'm b')); sub.forEach(function (s, i) { g.push(T(b[0] + b[2] / 2, y0 + (b[4] ? th : 2) + i * sh, s.replace(/^`/, ''), 'm sm ' + (/^`/.test(s) ? 'mo' : 'dim'))); });
    });
    return V.svg(o.w, o.h, g.concat(o.x || []));
  };

  /* a table of numbers as coloured cells */
  V.mat = function (x, y, c, rows, o) {
    o = o || {}; var g = [], mx = o.max || M.max.apply(null, [].concat.apply([], rows).map(M.abs)) || 1, cw = o.cw || c;
    rows.forEach(function (r, i) { r.forEach(function (v, j) {
      g.push(R(j * cw, i * c, cw - 2, c - 2, o.cls ? o.cls(v, i, j) : '', { rx: 2, style: o.style ? o.style(v, i, j) : o.cls ? null : V.tone(v, mx) }));
      if (o.f !== false) g.push(T(j * cw + cw / 2 - 1, i * c + c / 2 + 4, o.f ? o.f(v, i, j) : v, 'm ' + (o.t || 'sm mo') + (!o.cls && !o.style && Math.abs(v) > mx * .6 ? ' on-c' : '')));
    }); });
    if (o.lab) g.push(T(0, -8, o.lab, 'sm b')); if (o.sub) g.push(T(0, rows.length * c + 14, o.sub, 'sm dim'));
    return V.g(x, y, g);
  };

  /* hover note shared by charts */
  function tip(host) { var t = host.querySelector('.vtip'); if (!t) { t = h('div', { class: 'vtip', hidden: '' }); host.style.position = 'relative'; host.appendChild(t); } return t; }
  function showTip(e, svg, html) { var host = svg.parentNode, t = tip(host), r = host.getBoundingClientRect(); t.innerHTML = html; t.hidden = false; var x = e.clientX - r.left + host.scrollLeft + 14; if (e.clientX - r.left > r.width * .62) x -= t.offsetWidth + 28; t.style.left = x + 'px'; t.style.top = (e.clientY - r.top - 10) + 'px'; }
  function hideTip(svg) { var t = svg.parentNode && svg.parentNode.querySelector('.vtip'); if (t) t.hidden = true; }
  V.tip = showTip; V.untip = hideTip;

  /* horizontal bars. rows: [label, value, cls, note]. o = { w, max, lw, f, unit, log } */
  V.hbars = function (o) {
    var w = o.w || 640, lw = o.lw || 170, bh = o.bh || 18, st = o.st || 30, mx = o.max || M.max.apply(null, o.rows.map(function (r) { return r[1]; })), g = [], svg;
    var W = w - lw - (o.rw || 110), sc = o.log ? function (v) { var a = M.log10(o.log), b = M.log10(mx); return M.max(2, (M.log10(v) - a) / (b - a) * W); } : function (v) { return M.max(1.5, v / mx * W); };
    o.rows.forEach(function (r, i) {
      var y = 8 + i * st; g.push(T(lw - 10, y + bh / 2 + 4.5, r[0], 'e')); var b = sc(r[1]);
      g.push(P('M' + lw + ' ' + y + 'h' + M.max(0, b - 4) + 'q4 0 4 4v' + (bh - 8) + 'q0 4 -4 4h-' + M.max(0, b - 4) + 'z', r[2] || 'f1'));
      g.push(T(lw + b + 8, y + bh / 2 + 4.5, (o.f ? o.f(r[1]) : V.fmt(r[1])) + (o.unit ? ' ' + o.unit : ''), 'b'));
      if (r[3]) g.push(T(lw, y + bh + 11, r[3], 'xs dim'));
      g.push(R(0, y - 4, w, st, '', { style: 'fill:transparent', on: { pointermove: function (e) { showTip(e, svg, '<b>' + r[0] + '</b> ' + (o.f ? o.f(r[1]) : V.fmt(r[1])) + (o.unit ? ' ' + o.unit : '') + (r[3] ? '<br>' + r[3] : '')); }, pointerleave: function () { hideTip(svg); } } }));
    });
    svg = V.svg(w, 14 + o.rows.length * st + (o.log ? 16 : 0), g); if (o.log) svg.appendChild(T(lw, 14 + o.rows.length * st + 8, 'bars on a logarithmic scale', 'xs dim')); return svg;
  };

  /* line chart. o = { w, h, x:[a,b], y:[a,b], xt, yt, xl, yl, xlog, ylog, xf, yf, s:[{ n, p:[[x,y]], c, dash, dots, lab:[dx,dy] }], v:[[x,label]], hl:[[y,label]] } */
  V.plot = function (o) {
    var w = o.w || 660, H = o.h || 300, x0 = o.pl || 58, y0 = 26, W = w - x0 - (o.pr || 120), hh = H - y0 - 44, sx = (o.xlog ? V.log : V.lin)(o.x[0], o.x[1], x0, x0 + W), sy = (o.ylog ? V.log : V.lin)(o.y[0], o.y[1], y0 + hh, y0), svg;
    var g = V.axes({ x: x0, y: y0, w: W, h: hh, sx: sx, sy: sy, xt: o.xt, yt: o.yt, xl: o.xl, yl: o.yl, xf: o.xf, yf: o.yf });
    (o.hl || []).forEach(function (m) { g.push(L(x0, sy(m[0]), x0 + W, sy(m[0]), 'ln dash')); g.push(T(x0 + 6, sy(m[0]) - 5, m[1], 'sm dim')); });
    (o.v || []).forEach(function (m) { g.push(L(sx(m[0]), y0, sx(m[0]), y0 + hh, 'ln dash')); g.push(T(sx(m[0]) + 5, y0 + 10, m[1], 'sm dim')); });
    o.s.forEach(function (s, i) {
      var c = s.c || i % 6 + 1, pts = s.p.map(function (p) { return [sx(p[0]), sy(M.max(M.min(p[1], M.max(o.y[0], o.y[1])), M.min(o.y[0], o.y[1])))]; });
      g.push(P(V.poly(pts), 's' + c + (s.dash ? ' dash' : ''))); if (s.dots) pts.forEach(function (p) { g.push(V.dot(p[0], p[1], 4, 'f' + c, { style: 'stroke:var(--surface);stroke-width:2' })); });
      if (s.n) { var e = pts[pts.length - 1], d = s.lab || [9, 4]; g.push(V.dot(e[0] + d[0], e[1] + d[1] - 4, 3.5, 'f' + c)); g.push(T(e[0] + d[0] + 8, e[1] + d[1], s.n, 'sm b')); }
    });
    var cur = L(0, y0, 0, y0 + hh, 'ln', { style: 'opacity:0' }); g.push(cur);
    g.push(R(x0, y0, W, hh, '', { style: 'fill:transparent', on: {
      pointermove: function (e) { var q = svg.getBoundingClientRect(), px = (e.clientX - q.left) / q.width * w, best = null, bd = 1e9; o.s[0].p.forEach(function (p) { var d = M.abs(sx(p[0]) - px); if (d < bd) { bd = d; best = p[0]; } }); cur.setAttribute('x1', sx(best)); cur.setAttribute('x2', sx(best)); cur.style.opacity = .5;
        showTip(e, svg, '<b>' + (o.xf || V.fmt)(best) + '</b>' + (o.xl ? ' ' + o.xl : '') + o.s.map(function (s, i) { var b = null, d = 1e9; s.p.forEach(function (p) { var z = M.abs(p[0] - best); if (z < d) { d = z; b = p; } }); return '<br><i class="k' + (s.c || i % 6 + 1) + '"></i>' + (s.n || o.yl || '') + ' <b>' + (o.yf || V.fmt)(b[1]) + '</b>'; }).join('')); },
      pointerleave: function () { cur.style.opacity = 0; hideTip(svg); } } }));
    svg = V.svg(w, H, g); return svg;
  };

  /* horizontal timeline: items [when, title, note] */
  V.time = function (o) {
    var n = o.items.length, w = o.w || 820, st = (w - 40) / n, g = [L(20, 46, w - 20, 46, 'ax')];
    o.items.forEach(function (it, i) { var x = 20 + i * st + 6; g.push(V.dot(x, 46, 6, it[3] || 'fa', { style: 'stroke:var(--surface);stroke-width:2' })); g.push(T(x - 6, 30, it[0], 'b')); g.push(V.tw(x - 6, 70, it[1], M.floor(st / 7.6), 16, 'sm b')); var k = M.ceil(it[1].length / M.floor(st / 7.6)); g.push(V.tw(x - 6, 74 + k * 16, it[2] || '', M.floor(st / 7.6), 14, 'sm dim')); });
    return V.svg(w, o.h || 170, g);
  };
  /* stacked layers with a name on the left and a note on the right: rows [title, note, cls] */
  V.layers = function (o) {
    var w = o.w || 720, bh = o.bh || 44, g = []; o.rows.forEach(function (r, i) { var y = 4 + i * (bh + 6), ind = (o.ind || 0) * i; g.push(R(ind, y, (o.bw || w * .4), bh, r[2] || 'bx', { rx: 5 })); g.push(T(ind + 14, y + bh / 2 + 5, r[0], 'b')); g.push(V.tw(ind + (o.bw || w * .4) + 18, y + bh / 2 + (r[1].length > (o.n || 62) ? -3 : 5), r[1], o.n || 62, 15, 'sm dim')); if (i && o.arrows) g.push(V.arrow(ind + 30, y - 7, ind + 30, y + 1)); });
    return V.svg(w, 10 + o.rows.length * (bh + 6), g);
  };
  V.pre = function (s, c) { return h('pre', { class: 'x ' + (c || '') }, s); };
  V.tab = function (head, rows) { return h('table', { class: 'rt' }, [h('thead', {}, h('tr', {}, head.map(function (x) { return h('th', { html: x }); }))), h('tbody', {}, rows.map(function (r) { return h('tr', { class: r.cls || null }, r.map(function (x) { return h('td', { html: String(x) }); })); }))]); };

  /* a lab that walks through states: { title, ask, steps: [{ t, say, draw(V) }] } */
  V.steps = function (id, d) {
    V.lab(id, { title: d.title, ask: d.ask, controls: [{ k: 'i', label: 'Step', min: 1, max: d.steps.length, step: 1, v: 1, f: function (v) { return v + ' of ' + d.steps.length; } }, { type: 'button', label: 'Next', run: function (s) { s.i = s.i % d.steps.length + 1; } }],
      draw: function (s, stage, say) { var q = d.steps[s.i - 1]; var x = q.draw ? q.draw(V, s.i - 1) : d.draw(V, s.i - 1, q); if (x) stage.appendChild(x); say('<p><b>' + q.t + '</b> ' + q.say + '</p>'); } });
  };
  /* a lab that sorts cards: { title, ask, bins: [name], items: [[text, bin, why]] } */
  V.sorter = function (id, d) {
    V.lab(id, { title: d.title, ask: d.ask, controls: [{ type: 'button', label: 'Start again', run: function (s) { s.a = {}; } }], init: function (s) { s.a = {}; },
      draw: function (s, stage, say, _, api) {
        var done = 0, ok = 0; stage.appendChild(h('ul', { class: 'sorter' }, d.items.map(function (it, i) { var a = s.a[i]; if (a != null) { done++; if (a === it[1]) ok++; }
          return h('li', { class: a == null ? '' : a === it[1] ? 'ok' : 'bad' }, [h('p', { html: it[0] }), h('div', { class: 'seg' }, d.bins.map(function (b, j) { return h('button', { type: 'button', 'aria-pressed': a === j, on: { click: function () { s.a[i] = j; api.redraw(); } } }, b); })), a == null ? null : h('p', { class: 'why', html: (a === it[1] ? 'Yes. ' : 'No: <b>' + d.bins[it[1]] + '</b>. ') + it[2] })]); })));
        say('<p><b>' + ok + '</b> right, <b>' + (d.items.length - done) + '</b> to go.</p>');
      } });
  };

  /* the Big Picture as a column of panels, 480 wide and 640 high; pages: [fn returning nodes] */
  V.panels = function (pages) { var W = 480, H = 900; return { w: W, h: pages.length * H, stops: pages.map(function (_, i) { return { box: [-30, i * H - 10, W + 60, 670] }; }), draw: function (svg) { pages.forEach(function (f, i) { svg.appendChild(V.g(0, i * H, f())); if (i < pages.length - 1) svg.appendChild(L(240, i * H + 680, 240, (i + 1) * H - 30, 'gr')); }); } }; };

  /* ---- the periodic table ---- */
  function table(el) {
    var D = root.PT, cat = {}, st = { c: 'all', q: '', sel: 0 }, base = (root.KIT || {}).base || ''; D.cats.forEach(function (c, i) { c.i = i + 1; cat[c.id] = c; });
    var esc = function (s) { return String(s == null ? '' : s).replace(/[&<>]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]; }); };
    var q = h('input', { type: 'search', placeholder: 'Search the table', 'aria-label': 'Search the table', on: { input: function () { st.q = q.value.toLowerCase(); paint(); } } }), count = h('span', { class: 'pt-n' });
    var seg = h('div', { class: 'pt-cats' }, [{ id: 'all', name: 'All' }].concat(D.cats).map(function (c) { return h('button', { type: 'button', class: c.i ? 'l-' + c.i : '', 'data-c': c.id, on: { click: function () { st.c = c.id; paint(); } } }, [c.i ? h('i') : null, c.name]); }));
    var grid = h('div', { class: 'pt-g', style: '--cols:' + D.groups.length }), det = h('div', { class: 'pt-d', 'aria-live': 'polite' }), row = {};
    D.groups.forEach(function (g, i) { grid.appendChild(h('div', { class: 'pt-h', style: 'grid-column:' + (i + 1) + ';grid-row:1', title: g.d || '' }, g.name)); });
    var tiles = D.els.map(function (e, i) { e.n = i + 1; row[e.g] = (row[e.g] || 1) + 1;
      var b = h('button', { type: 'button', class: 'pt-e l-' + cat[e.c].i, style: 'grid-column:' + (e.g + 1) + ';grid-row:' + row[e.g], 'aria-label': e.name, on: { click: function () { st.sel = i; paint(true); } } }, [h('span', { class: 'n' }, e.n), h('b', {}, e.s), h('span', { class: 't' }, e.name)]); grid.appendChild(b); return b; });
    function paint(open) {
      var k = 0; D.els.forEach(function (e, i) { var on = (st.c === 'all' || e.c === st.c) && (!st.q || (e.name + ' ' + e.s + ' ' + e.d + ' ' + (e.x || '')).toLowerCase().indexOf(st.q) > -1); if (on) k++; tiles[i].classList.toggle('off', !on); tiles[i].setAttribute('aria-pressed', i === st.sel); });
      count.textContent = k + ' of ' + D.els.length; [].forEach.call(seg.children, function (b) { b.setAttribute('aria-pressed', b.dataset.c === st.c); });
      var e = D.els[st.sel]; det.className = 'pt-d l-' + cat[e.c].i + (open ? ' open' : '');
      det.innerHTML = '<div class="pt-top"><span class="pt-sym">' + esc(e.s) + '</span><div><h3>' + esc(e.name) + '</h3><small>' + esc(D.groups[e.g].name) + ' · ' + esc(cat[e.c].name) + (e.y ? ' · ' + esc(e.y) : '') + '</small></div><button type="button" class="pt-x" aria-label="Close">×</button></div><p class="pt-say">' + e.d + '</p>' + (e.w ? '<p>' + e.w + '</p>' : '') + (e.x ? '<pre class="x">' + esc(e.x) + '</pre>' : '') + (e.o ? '<pre class="x out">' + esc(e.o) + '</pre>' : '') + (e.u ? '<p class="pt-go"><a href="' + base + e.u.replace(/^(\/[\w-]+)/, '$1.html') + '">Read the chapter</a></p>' : '');
      det.querySelector('.pt-x').onclick = function () { det.classList.remove('open'); };
    }
    grid.addEventListener('keydown', function (ev) { var d = { ArrowRight: 1, ArrowLeft: -1 }[ev.key]; if (!d) return; st.sel = (st.sel + d + D.els.length) % D.els.length; tiles[st.sel].focus(); paint(); });
    el.textContent = ''; el.appendChild(h('div', { class: 'pt-c' }, [seg, q, count])); el.appendChild(h('div', { class: 'pt-b' }, [h('div', { class: 'pt-w' }, grid), det])); paint();
  }

  /* ---- the video page: jump to a scene, light up the one that is playing ---- */
  function video(v) {
    var as = [].slice.call(document.querySelectorAll('[data-at]'));
    as.forEach(function (a) { a.addEventListener('click', function (e) { e.preventDefault(); v.currentTime = +a.dataset.at + .05; v.play(); v.scrollIntoView({ block: 'center', behavior: V.still ? 'auto' : 'smooth' }); }); });
    v.addEventListener('timeupdate', function () { var c = null; as.forEach(function (a) { if (a.closest('.vid-scenes') && +a.dataset.at <= v.currentTime + .05) c = a; }); as.forEach(function (a) { a.classList.toggle('on', a === c); }); });
  }
  /* ---- progress on the home page ---- */
  function prog(el) {
    var K = root.KIT, r = {}; try { r = JSON.parse(localStorage.getItem(K.key + '-read') || '{}') || {}; } catch (e) {}
    var n = K.all.filter(function (u) { return r[u]; }).length, next = K.all.filter(function (u) { return !r[u]; })[0];
    el.innerHTML = '<div class="hp-b">' + K.all.map(function (u) { return '<a class="' + (r[u] ? 'on' : '') + '" href="' + K.base + u + '.html" aria-label="' + u.slice(1) + '"></a>'; }).join('') + '</div><p>' + (n ? n + ' of ' + K.all.length + ' chapters read.' : K.all.length + ' chapters. Your progress is kept in this browser.') + (next ? ' <a href="' + K.base + next + '.html">' + (n ? 'Continue' : 'Start with the first') + '</a>' : ' All done.') + '</p>';
  }
  if (typeof document !== 'undefined') addEventListener('DOMContentLoaded', function () {
    var t = document.getElementById('ptable'); if (t && root.PT) table(t);
    var v = document.getElementById('vid'); if (v) video(v);
    var p = document.getElementById('homeProg'); if (p) prog(p);
    var tr = document.querySelector('.tour'); if (tr && root.WORLD) V.tour(tr, root.WORLD(V));
  });
})(typeof window !== 'undefined' ? window : globalThis);
