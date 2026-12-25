/* Drawing helpers, live labs and the Big Picture camera. Figures register with V.fig, labs with V.lab. */
(function (root) {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg', F = {}, L = {}, V = {};
  var still = root.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches; V.still = still;

  function add(el, kids) { [].concat(kids == null ? [] : kids).forEach(function (k) { if (k == null || k === false) return; if (Array.isArray(k)) add(el, k); else el.appendChild(typeof k === 'object' ? k : document.createTextNode(k)); }); return el; }
  V.s = function (tag, at, kids) { var e = document.createElementNS(NS, tag); for (var k in at || {}) if (at[k] != null) { if (k === 'on') for (var ev in at.on) e.addEventListener(ev, at.on[ev]); else e.setAttribute(k, at[k]); } return add(e, kids); };
  V.h = function (tag, at, kids) { var e = document.createElement(tag); for (var k in at || {}) if (at[k] != null) { if (k === 'on') for (var ev in at.on) e.addEventListener(ev, at.on[ev]); else if (k === 'html') e.innerHTML = at[k]; else e.setAttribute(k, at[k]); } return add(e, kids); };
  V.svg = function (w, h, kids, at) { at = at || {}; at.viewBox = '0 0 ' + w + ' ' + h; at.role = 'img'; at.class = 'v ' + (at.class || ''); return V.s('svg', at, kids); };
  V.g = function (x, y, kids, at) { at = at || {}; at.transform = 'translate(' + x + ' ' + y + ')'; return V.s('g', at, kids); };
  V.rect = function (x, y, w, h, c, at) { at = at || {}; at.x = x; at.y = y; at.width = Math.max(0, w); at.height = Math.max(0, h); at.class = c; return V.s('rect', at); };
  V.line = function (x1, y1, x2, y2, c, at) { at = at || {}; at.x1 = x1; at.y1 = y1; at.x2 = x2; at.y2 = y2; at.class = c || 'ln'; return V.s('line', at); };
  V.path = function (d, c, at) { at = at || {}; at.d = d; at.class = c || 'ln'; return V.s('path', at); };
  V.dot = function (x, y, r, c, at) { at = at || {}; at.cx = x; at.cy = y; at.r = r; at.class = c; return V.s('circle', at); };
  /* text: c = classes ("m" mid anchor, "e" end anchor, "b" bold, "sm", "mo" mono, "dim") */
  V.t = function (x, y, str, c, at) { at = at || {}; at.x = x; at.y = y; at.class = 'tx ' + (c || ''); return V.s('text', at, String(str)); };
  /* wrapped text, n characters per line */
  V.tw = function (x, y, str, n, lh, c) { var ws = String(str).split(' '), ls = [''], g = []; ws.forEach(function (w) { var l = ls.length - 1; if ((ls[l] + ' ' + w).length > n && ls[l]) ls.push(w); else ls[l] += (ls[l] ? ' ' : '') + w; }); ls.forEach(function (l, i) { g.push(V.t(x, y + i * lh, l, c)); }); return g; };
  V.arrow = function (x1, y1, x2, y2, c) { var a = Math.atan2(y2 - y1, x2 - x1), s = 6; return V.s('g', { class: 'ar ' + (c || '') }, [V.line(x1, y1, x2 - s * .7 * Math.cos(a), y2 - s * .7 * Math.sin(a), 'ln'), V.path('M' + x2 + ' ' + y2 + 'L' + (x2 - s * Math.cos(a - .45)) + ' ' + (y2 - s * Math.sin(a - .45)) + 'L' + (x2 - s * Math.cos(a + .45)) + ' ' + (y2 - s * Math.sin(a + .45)) + 'Z', 'hd2')]); };
  V.lin = function (a, b, c, d) { return function (x) { return c + (x - a) / (b - a) * (d - c); }; };
  V.log = function (a, b, c, d) { var la = Math.log(a), lb = Math.log(b); return function (x) { return c + (Math.log(x) - la) / (lb - la) * (d - c); }; };
  V.poly = function (pts) { return 'M' + pts.map(function (p) { return p[0].toFixed(1) + ' ' + p[1].toFixed(1); }).join('L'); };
  V.fmt = function (n, d) { if (!isFinite(n)) return '∞'; var a = Math.abs(n); if (d == null) d = a >= 100 ? 0 : a >= 10 ? 1 : 2; return n.toLocaleString('en-US', { maximumFractionDigits: d, minimumFractionDigits: 0 }); };
  V.si = function (n) { var u = ['', 'K', 'M', 'B', 'T'], i = 0; while (Math.abs(n) >= 1000 && i < 4) { n /= 1000; i++; } return V.fmt(n, n < 10 ? 2 : n < 100 ? 1 : 0) + u[i]; };
  /* axes with grid. o = {x,y,w,h, sx,sy, xt:[..],yt:[..], xl,yl, xf,yf} */
  V.axes = function (o) {
    var g = [];
    (o.yt || []).forEach(function (v) { var y = o.sy(v); g.push(V.line(o.x, y, o.x + o.w, y, 'gr')); g.push(V.t(o.x - 7, y + 3.5, (o.yf || V.fmt)(v), 'e sm dim')); });
    (o.xt || []).forEach(function (v) { var x = o.sx(v); g.push(V.line(x, o.y + o.h, x, o.y + o.h + 4, 'ax')); g.push(V.t(x, o.y + o.h + 16, (o.xf || V.fmt)(v), 'm sm dim')); });
    g.push(V.line(o.x, o.y + o.h, o.x + o.w, o.y + o.h, 'ax'));
    if (o.xl) g.push(V.t(o.x + o.w, o.y + o.h + 32, o.xl, 'e sm')); if (o.yl) g.push(V.t(o.x - 34, o.y - 11, o.yl, 'sm'));
    return g;
  };
  V.rng = function (seed) { var a = seed >>> 0; return function () { a |= 0; a = a + 0x6D2B79F5 | 0; var t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; };

  V.fig = function (id, fn) { F[id] = fn; };
  V.lab = function (id, def) { L[id] = def; };
  V._ids = function () { return { figs: Object.keys(F), labs: Object.keys(L) }; };

  function mountFig(el) { var fn = F[el.dataset.fig]; if (!fn) return; var cap = el.querySelector('figcaption'), box = V.h('div', { class: 'pl' }); el.insertBefore(box, cap || null); fn(box, V, el); }

  /* Lab definition: { title, ask, controls:[{k,label,type,min,max,step,v,opts,f}], draw(state, stage, say, V) , w } */
  function mountLab(el) {
    var d = L[el.dataset.lab]; if (!d) return; var st = {}, stage = V.h('div', { class: 'lab-s' }), say = V.h('div', { class: 'lab-o', 'aria-live': 'polite' }), form = V.h('div', { class: 'lab-c' }), outs = [];
    var raf = 0, api = { st: st, redraw: redraw, el: el };
    function redraw() { cancelAnimationFrame(raf); raf = requestAnimationFrame(function () { outs.forEach(function (o) { o(); }); stage.textContent = ''; d.draw(st, stage, function (h) { say.innerHTML = h; }, V, api); }); }
    (d.controls || []).forEach(function (c) {
      st[c.k] = c.v; var id = 'L' + el.dataset.lab + c.k, o = V.h('output', { for: id });
      if (c.type === 'seg' || c.type === 'pick') {
        var g = V.h('div', { class: 'seg', role: 'radiogroup', 'aria-label': c.label }, c.opts.map(function (p) { p = Array.isArray(p) ? p : [p, p]; return V.h('button', { type: 'button', role: 'radio', 'data-x': p[0], on: { click: function () { st[c.k] = p[0]; redraw(); } } }, p[1]); }));
        outs.push(function () { [].forEach.call(g.children, function (b) { b.setAttribute('aria-checked', b.dataset.x === String(st[c.k])); }); });
        form.appendChild(V.h('div', { class: 'ct ct-seg' }, [V.h('span', { class: 'cl' }, c.label), g]));
      } else if (c.type === 'select') {
        var s = V.h('select', { id: id, on: { change: function () { st[c.k] = s.value; redraw(); } } }, c.opts.map(function (p) { p = Array.isArray(p) ? p : [p, p]; return V.h('option', { value: p[0], selected: p[0] === c.v ? '' : null }, p[1]); }));
        outs.push(function () { s.value = st[c.k]; });
        form.appendChild(V.h('label', { class: 'ct', for: id }, [V.h('span', { class: 'cl' }, c.label), s]));
      } else if (c.type === 'button') {
        form.appendChild(V.h('div', { class: 'ct ct-b' }, V.h('button', { type: 'button', class: 'go', on: { click: function () { c.run(st, api); redraw(); } } }, c.label)));
      } else if (c.type === 'text') {
        var ti = V.h('input', { id: id, type: 'text', value: c.v, spellcheck: 'false', on: { input: function () { st[c.k] = ti.value; redraw(); } } });
        form.appendChild(V.h('label', { class: 'ct ct-t', for: id }, [V.h('span', { class: 'cl' }, c.label), ti]));
      } else {
        var i = V.h('input', { id: id, type: 'range', min: c.min, max: c.max, step: c.step || 1, value: c.v, on: { input: function () { st[c.k] = +i.value; redraw(); } } });
        outs.push(function () { i.value = st[c.k]; o.textContent = c.f ? c.f(st[c.k]) : V.fmt(st[c.k]); i.style.setProperty('--p', (st[c.k] - c.min) / (c.max - c.min) * 100 + '%'); });
        form.appendChild(V.h('label', { class: 'ct', for: id }, [V.h('span', { class: 'cl' }, [c.label, o]), i]));
      }
    });
    el.textContent = '';
    add(el, [V.h('div', { class: 'lab-h' }, [V.h('b', {}, d.title), d.ask ? V.h('p', {}, d.ask) : null]), form, stage, say]);
    if (d.init) d.init(st, api); redraw(); el._lab = api;
  }

  /* ---- Big Picture: one drawing, and a camera that moves over it as you scroll ----
     V.tour(root, { w, h, draw(svg), stops:[{ box:[x,y,w,h], on:['id'], act(svg, V) }] })
     The stop cards are ordinary HTML (.stop-card) already in the page. */
  V.tour = function (el, world) {
    var stage = el.querySelector('.tour-stage'), cards = [].slice.call(el.querySelectorAll('.stop-card')), svg = V.svg(world.w, world.h, null, { class: 'world', preserveAspectRatio: 'xMidYMid meet' });
    world.draw(svg, V); stage.insertBefore(svg, stage.firstChild);
    var cur = -1, from = [0, 0, world.w, world.h], to = from.slice(), t0 = 0, raf = 0, now = from.slice();
    var dots = V.h('div', { class: 'tour-dots', 'aria-hidden': 'true' }, cards.map(function (c, i) { return V.h('i', { on: { click: function () { c.scrollIntoView({ block: 'center', behavior: still ? 'auto' : 'smooth' }); } } }); })); stage.appendChild(dots);
    function ease(t) { return t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
    function frame(ts) { var p = still ? 1 : Math.min(1, (ts - t0) / 1100), e = ease(p); var q = Math.pow(to[2] / from[2], e), z = Math.abs(to[2] - from[2]) < from[2] * .02 ? e : (from[2] * q - from[2]) / (to[2] - from[2]); now = from.map(function (a, i) { return a + (to[i] - a) * z; }); svg.setAttribute('viewBox', now.map(function (n) { return +n.toPrecision(7); }).join(' ')); if (p < 1) raf = requestAnimationFrame(frame); }
    function go(i) {
      if (i === cur) return; cur = i; var s = world.stops[i] || {}; cancelAnimationFrame(raf); from = now.slice(); to = (s.box || [0, 0, world.w, world.h]).slice(); t0 = performance.now();
      cards.forEach(function (c, j) { c.classList.toggle('on', j === i); }); [].forEach.call(dots.children, function (d, j) { d.classList.toggle('on', j === i); d.classList.toggle('past', j < i); });
      svg.querySelectorAll('.lit').forEach(function (n) { n.classList.remove('lit'); }); svg.classList.toggle('focus', !!(s.on && s.on.length));
      if (world.enter) world.enter(i, svg); (s.on || []).forEach(function (id) { var n = svg.querySelector('#' + id); if (n) n.classList.add('lit'); });
      svg.setAttribute('data-stop', i); raf = requestAnimationFrame(frame);
    }
    function pick() { var mid = innerHeight * (innerWidth < 900 ? .8 : .55), best = 0, bd = 1e9; cards.forEach(function (c, i) { var r = c.getBoundingClientRect(), d = Math.abs(r.top + r.height / 2 - mid); if (d < bd) { bd = d; best = i; } }); go(best); }
    addEventListener('scroll', pick, { passive: true }); addEventListener('resize', pick); pick();
  };

  root.V = V;
  if (typeof document !== 'undefined') addEventListener('DOMContentLoaded', function () {
    document.querySelectorAll('[data-fig]').forEach(function (el) { try { mountFig(el); } catch (e) { console.error('fig ' + el.dataset.fig, e); } });
    document.querySelectorAll('[data-lab]').forEach(function (el) { try { mountLab(el); } catch (e) { console.error('lab ' + el.dataset.lab, e); } });
  });
})(typeof window !== 'undefined' ? window : globalThis);
