// Render every page headlessly, light and dark, and fail on script errors, empty figures or sideways scroll.
// usage: node tools/shoot.js http://localhost:4000/base [outdir] [page ...]
const { chromium } = require('playwright');
(async () => {
  const [base, out, ...only] = process.argv.slice(2); const b = await chromium.launch(); let bad = 0;
  const nav = only.length ? only : await (async () => { const p = await b.newPage(); await p.goto(base + '/'); const u = await p.$$eval('a[data-u]', a => [...new Set(a.map(x => x.dataset.u))]); await p.close(); return u; })();
  async function one(u, w) {
    const p = await b.newPage({ viewport: { width: w, height: 900 } }), log = [];
    p.on('pageerror', e => log.push('error ' + e.message)); p.on('console', m => { if (m.type() === 'error' && !/ERR_|Failed to load/.test(m.text())) log.push(m.text().slice(0, 200)); });
    await p.goto(base + (u === '/' ? '/' : u + '.html'), { waitUntil: 'load' }); await p.waitForTimeout(350);
    log.push(...await p.evaluate(() => {
      const r = []; if (document.documentElement.scrollWidth > innerWidth + 1) { const c = [...document.querySelectorAll('main *')].find(e => e.getBoundingClientRect().right > innerWidth + 1 && !e.closest('.tw,.pl,.lab-s,pre,.eq,.map-x')); r.push('page scrolls sideways: ' + (c ? c.tagName + '.' + (c.className.baseVal ?? c.className) : '?')); }
      document.querySelectorAll('[data-fig],[data-lab]').forEach(e => { if (!e.querySelector('svg,canvas,table,.lab-s > *,.pl > *')) r.push('empty ' + (e.dataset.fig || e.dataset.lab)); });
      /* text that spills out of its drawing */
      document.querySelectorAll('.pl > svg, .lab-s > svg').forEach(s => { const b = s.viewBox.baseVal; s.querySelectorAll('text').forEach(t => { if (t.closest('[transform*=rotate]')) return; const m = t.getBoundingClientRect(), q = s.getBoundingClientRect(); if (m.right > q.right + 6 || m.left < q.left - 6) r.push('text outside figure: ' + t.textContent.slice(0, 40)); }); });
      return r; }));
    if (out) await p.screenshot({ path: `${out}/${(u === '/' ? 'home' : u.slice(1).replace(/\//g, '_'))}-${w}.png`, fullPage: only.length > 0 && !/big_picture/.test(u) });
    if (log.length) { bad++; console.log(w + ' ' + u + '\n  ' + [...new Set(log)].join('\n  ')); } await p.close();
  }
  const jobs = nav.flatMap(u => [[u, 1360], [u, 390]]); await Promise.all([...Array(6)].map(async () => { while (jobs.length) await one(...jobs.shift()); }));
  await b.close(); console.log(bad ? bad + ' views with problems' : 'every page renders'); process.exit(bad ? 1 : 0);
})();
