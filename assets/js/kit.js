/* Page chrome: preferences, contents, search, glossary popovers, progress. No dependencies. */
(function () {
  'use strict';
  var K = window.KIT, D = document, H = D.documentElement;
  var $ = function (s, r) { return (r || D).querySelector(s); }, $$ = function (s, r) { return [].slice.call((r || D).querySelectorAll(s)); };
  function get(k, d) { try { var v = JSON.parse(localStorage.getItem(K.key + '-' + k)); return v == null ? d : v; } catch (e) { return d; } }
  function set(k, v) { try { localStorage.setItem(K.key + '-' + k, JSON.stringify(v)); } catch (e) {} }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }

  /* ---- preferences ---- */
  var pb = $('#prefsOpen'), pf = $('#prefs');
  function sync() { $$('[data-pref]', pf).forEach(function (g) { var v = H.getAttribute('data-' + g.dataset.pref); $$('button', g).forEach(function (b) { b.setAttribute('aria-checked', b.dataset.v === v); }); }); }
  function openPrefs(o) { pf.hidden = !o; pb.setAttribute('aria-expanded', o); if (o) sync(); }
  pb.addEventListener('click', function (e) { e.stopPropagation(); openPrefs(pf.hidden); });
  pf.addEventListener('click', function (e) {
    e.stopPropagation();
    var b = e.target.closest('[data-v]'); if (!b) return;
    var k = b.parentNode.dataset.pref; if (!k) return;
    H.setAttribute('data-' + k, b.dataset.v); var p = get('prefs', {}); p[k] = b.dataset.v; set('prefs', p); sync();
    D.dispatchEvent(new CustomEvent('kit:theme'));
  });
  D.addEventListener('click', function () { openPrefs(false); });

  /* ---- contents drawer ---- */
  var nav = $('#nav'), nb = $('#navBtn'), scrim = $('#scrim');
  function openNav(o) { nav.classList.toggle('open', o); scrim.hidden = !o; nb.setAttribute('aria-expanded', o); }
  nb.addEventListener('click', function () { openNav(!nav.classList.contains('open')); });
  scrim.addEventListener('click', function () { openNav(false); });
  var here = $('.nav-i.here'); if (here && nav.scrollHeight > nav.clientHeight) nav.scrollTop = here.offsetTop - nav.clientHeight / 3;

  /* ---- section ticks and progress ---- */
  var toc = $('#toc'), heads = $$('.prose > h2, .prose > section > h2').filter(function (h) { return h.id; });
  if (toc) toc.innerHTML = heads.map(function (h) { return '<li><a href="#' + h.id + '">' + esc(h.textContent) + '</a></li>'; }).join('');
  var links = toc ? $$('a', toc) : [], bar = $('#prog i'), seenEnd = false;
  function onScroll() {
    var y = scrollY, max = H.scrollHeight - innerHeight, p = max > 0 ? Math.min(1, y / max) : 1; bar.style.transform = 'scaleX(' + p + ')';
    H.style.setProperty('--read', p.toFixed(4));
    var cur = -1; heads.forEach(function (h, i) { if (h.getBoundingClientRect().top < innerHeight * .35) cur = i; });
    links.forEach(function (a, i) { a.classList.toggle('on', i === cur); a.classList.toggle('past', i < cur); });
    if (p > .97 && y > 300 && !seenEnd && K.tracked) { seenEnd = true; mark(true); }
  }
  addEventListener('scroll', onScroll, { passive: true }); addEventListener('resize', onScroll);

  /* ---- read state ---- */
  var mr = $('#markRead');
  function paintRead() {
    var r = get('read', {}), n = K.all.filter(function (u) { return r[u]; }).length;
    $$('a[data-u]').forEach(function (a) { a.classList.toggle('done', !!r[a.dataset.u]); });
    $('#readCount').textContent = n + ' of ' + K.all.length + ' chapters read';
    if (mr) { var on = !!r[K.url]; mr.setAttribute('aria-pressed', on); $('span', mr).textContent = on ? 'Read' : 'Mark as read'; }
  }
  function mark(on) { var r = get('read', {}); if (on) r[K.url] = 1; else delete r[K.url]; set('read', r); paintRead(); }
  if (mr) mr.addEventListener('click', function () { mark(mr.getAttribute('aria-pressed') !== 'true'); });
  $('#readReset').addEventListener('click', function () { set('read', {}); paintRead(); });
  paintRead(); onScroll();

  /* ---- tables scroll sideways and sort on click ---- */
  $$('.prose table').forEach(function (t) {
    if (t.closest('.tw') || t.closest('.lab')) return;
    var w = D.createElement('div'); w.className = 'tw'; if (t.closest('.wide-t')) w.className += ' w'; t.parentNode.insertBefore(w, t); w.appendChild(t); w.tabIndex = 0;
    if (t.tHead && t.tBodies[0] && t.tBodies[0].rows.length > 5) $$('th', t.tHead).forEach(function (th, i) {
      th.classList.add('so'); th.tabIndex = 0; th.setAttribute('role', 'button');
      function go() {
        var dir = th.dataset.d === '1' ? -1 : 1; $$('th', t.tHead).forEach(function (x) { delete x.dataset.d; }); th.dataset.d = dir;
        var num = function (s) { var m = /-?\d[\d,]*\.?\d*/.exec(s); return m ? parseFloat(m[0].replace(/,/g, '')) : NaN; };
        [].slice.call(t.tBodies[0].rows).sort(function (a, b) { var x = a.cells[i].textContent.trim(), y = b.cells[i].textContent.trim(), p = num(x), q = num(y); return dir * ((!isNaN(p) && !isNaN(q)) ? p - q : x.localeCompare(y)); }).forEach(function (r) { t.tBodies[0].appendChild(r); });
      }
      th.addEventListener('click', go); th.addEventListener('keydown', function (e) { if (e.key === 'Enter') go(); });
    });
  });

  /* ---- copy buttons ---- */
  $$('.prose div.highlighter-rouge, .prose figure.highlight').forEach(function (b) {
    var lang = (/language-([\w+-]+)/.exec(b.className) || [])[1]; if (!lang || lang === 'text' || lang === 'plaintext') return;
    var x = D.createElement('button'); x.className = 'copy'; x.type = 'button'; x.textContent = 'copy'; x.setAttribute('aria-label', 'Copy code');
    x.addEventListener('click', function () { navigator.clipboard.writeText($('pre', b).textContent).then(function () { x.textContent = 'copied'; setTimeout(function () { x.textContent = 'copy'; }, 1200); }); });
    b.dataset.lang = lang; b.appendChild(x);
  });

  /* ---- glossary: first use of each term on the page becomes a popover ---- */
  var G = null, pop = $('#pop');
  function hidePop() { pop.hidden = true; }
  function showPop(el) {
    var g = G[+el.dataset.g]; if (!g) return;
    pop.innerHTML = '<b>' + esc(g.t) + '</b><p>' + esc(g.d) + '</p>' + (g.u ? '<a href="' + K.base + g.u + '">Where it is explained</a>' : '');
    pop.hidden = false; var r = el.getBoundingClientRect(), w = pop.offsetWidth, h = pop.offsetHeight;
    pop.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.left)) + 'px';
    pop.style.top = (r.bottom + h + 12 > innerHeight ? r.top - h - 8 : r.bottom + 8) + 'px';
  }
  D.addEventListener('click', function (e) { var t = e.target.closest('.gt'); if (t) { showPop(t); e.stopPropagation(); } else if (!e.target.closest('#pop')) hidePop(); });
  D.addEventListener('mouseover', function (e) { var t = e.target.closest && e.target.closest('.gt'); if (t) showPop(t); });
  addEventListener('scroll', hidePop, { passive: true });
  function linkTerms() {
    var art = $('.prose'); if (!art || D.body.classList.contains('no-terms')) return;
    var map = {}, names = [], exact = {};
    G.forEach(function (g, i) { [g.t].concat(g.a || []).forEach(function (n) { map[n.toLowerCase()] = i; if (/[A-Z]/.test(n.slice(1))) exact[n.toLowerCase()] = n; names.push(n.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')); }); });
    names.sort(function (a, b) { return b.length - a.length; });
    var re = new RegExp('(^|[^\\w-])(' + names.join('|') + ')(?![\\w-])', 'i'), used = {}, nodes = [];
    $$('p, li', art).forEach(function (p) {
      if (p.closest('.ten, .refs, .lab, .plate, nav, summary, .no-terms')) return;
      var w = D.createTreeWalker(p, 4), n; while ((n = w.nextNode())) if (!n.parentNode.closest('a, code, .gt, b.nt, h2, h3')) nodes.push(n);
    });
    nodes.forEach(function (n) {
      var guard = 0; while (n && guard++ < 6) {
        var m = re.exec(n.data); if (!m) return; var i = map[m[2].toLowerCase()], at = m.index + m[1].length;
        var rest = n.splitText(at + m[2].length);
        var ex = exact[m[2].toLowerCase()]; if (!used[i] && (!ex || ex === m[2])) { used[i] = 1; var t = n.splitText(at), s = D.createElement('button'); s.type = 'button'; s.className = 'gt'; s.dataset.g = i; s.textContent = m[2]; t.parentNode.replaceChild(s, t); }
        n = rest;
      }
    });
  }
  fetch(K.base + '/assets/glossary.json').then(function (r) { return r.json(); }).then(function (g) { G = g; linkTerms(); }).catch(function () {});

  /* ---- search ---- */
  var f = $('#find'), fi = $('#findIn'), fo = $('#findOut'), IX = null, sel = 0, hits = [], back = null;
  function openFind() { back = D.activeElement; f.hidden = false; fi.value = ''; fi.focus(); draw(); if (!IX) fetch(K.base + '/assets/search.json').then(function (r) { return r.json(); }).then(function (x) { IX = x; draw(); }); }
  function closeFind() { f.hidden = true; if (back) back.focus(); }
  function draw() {
    var q = fi.value.trim().toLowerCase(), ws = q.split(/\s+/).filter(Boolean); hits = [];
    (IX || []).forEach(function (p) {
      var t = p.t.toLowerCase(), b = (p.x || '').toLowerCase(), s = 0;
      if (!ws.length) { if (p.n) hits.push({ p: p, s: 1, sn: p.d }); return; }
      if (!ws.every(function (w) { return t.indexOf(w) > -1 || b.indexOf(w) > -1; })) return;
      ws.forEach(function (w) { if (t.indexOf(w) > -1) s += 10; s += Math.min(4, b.split(w).length - 1); }); if (t === q) s += 20;
      var i = b.indexOf(ws[0]); hits.push({ p: p, s: s, sn: i > -1 ? (i > 40 ? '…' : '') + p.x.slice(Math.max(0, i - 40), i + 110) : p.d });
    });
    if (ws.length) hits.sort(function (a, b) { return b.s - a.s; }); hits = hits.slice(0, 14); sel = 0;
    fo.innerHTML = hits.map(function (h, i) { return '<li><a href="' + K.base + h.p.u + '" class="' + (i ? '' : 'on') + '"><b>' + esc(h.p.t) + '</b><span>' + esc(h.sn || '') + '</span></a></li>'; }).join('') || '<li class="none">' + (IX ? 'Nothing matches. Try a shorter word.' : 'Loading the index…') + '</li>';
  }
  fi.addEventListener('input', draw);
  f.addEventListener('click', function (e) { if (e.target === f) closeFind(); });
  $('#searchBtn').addEventListener('click', openFind);
  D.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') { if (!f.hidden) closeFind(); openPrefs(false); openNav(false); hidePop(); return; }
    var typing = /INPUT|TEXTAREA|SELECT/.test((D.activeElement || {}).tagName || '');
    if ((e.key === '/' && !typing) || (e.key === 'k' && (e.metaKey || e.ctrlKey))) { e.preventDefault(); openFind(); return; }
    if (f.hidden) return;
    var as = $$('a', fo); if (!as.length) return;
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') { e.preventDefault(); as[sel].classList.remove('on'); sel = (sel + (e.key === 'ArrowDown' ? 1 : as.length - 1)) % as.length; as[sel].classList.add('on'); as[sel].scrollIntoView({ block: 'nearest' }); }
    if (e.key === 'Enter') { e.preventDefault(); as[sel].click(); }
  });
})();
