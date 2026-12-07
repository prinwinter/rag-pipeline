(function () {
  const { SOURCE, doc, chunks, setArticle, useExcerpts, split, config, defaultQuery, examples, entities, edges, io, inspect, promptMessages } = window.RAG;
  const canvas = document.getElementById('canvas');
  const svg = document.getElementById('wires');
  const buildBtn = document.getElementById('build');
  const restartBtn = document.getElementById('restart');
  const inferBtn = document.getElementById('infer');
  const answerBox = document.getElementById('answer-box');
  const answerBy = document.getElementById('answer-by');
  const sourcesEl = document.getElementById('sources');
  const NS = 'http://www.w3.org/2000/svg';

  /* =========================================================
     Search engines
     ========================================================= */
  // --- decorative vectors for keyword mode (fixed seeds) ---
  function rand(seed) {
    let s = seed >>> 0;
    return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
  }
  const noise = (seed) => { const r = rand(seed); return Array.from({ length: config.dimsShown }, () => r() * 2 - 1); };
  const hash = (t) => [...t].reduce((h, ch) => (Math.imul(h, 31) + ch.charCodeAt(0)) >>> 0, 7);
  let fakeChunkVecs = [];

  // --- keyword engine: TF-IDF + cosine (fallback when the model can't load) ---
  const STOP = new Set('a an the is are am be to of in on for and or i my me you your we our us can do does did how what whats when where who which it its this that with at by from as about many much any have has get got will would should could there their they them if not no'.split(' '));
  const stem = (w) => (w.length > 4 ? w.replace(/(ing|ed|es|s)$/, '') : w);
  const tok = (t) => (t.toLowerCase().replace(/[’']/g, '').match(/[a-z0-9]+/g) || []).filter((w) => !STOP.has(w)).map(stem);
  const df = new Map();
  const idf = (t) => Math.log((chunks.length + 1) / ((df.get(t) || 0) + 1)) + 1;
  const tfidf = (ts) => {
    const m = new Map();
    ts.forEach((t) => m.set(t, (m.get(t) || 0) + 1));
    m.forEach((v, t) => m.set(t, v * idf(t)));
    return m;
  };
  const cosine = (a, b) => {
    let dot = 0, na = 0, nb = 0;
    a.forEach((v, t) => { na += v * v; if (b.has(t)) dot += v * b.get(t); });
    b.forEach((v) => { nb += v * v; });
    return na && nb ? dot / Math.sqrt(na * nb) : 0;
  };
  let chunkTfidf = [];
  // rebuilt whenever the chunks are (re)made on Indexing
  function buildKeyword() {
    const chunkToks = chunks.map((ch) => tok(`${ch.title} ${ch.text}`));
    df.clear();
    chunkToks.forEach((ts) => new Set(ts).forEach((t) => df.set(t, (df.get(t) || 0) + 1)));
    chunkTfidf = chunkToks.map(tfidf);
    fakeChunkVecs = chunks.map((ch) => noise(101 + ch.i * 37));
  }

  function keywordSearch(q) {
    const qv = tfidf(tok(q));
    const scores = chunkTfidf.map((cv) => cosine(qv, cv));
    const best = scores.indexOf(Math.max(...scores));
    // decorative query vector: drifts toward the best chunk as the match gets stronger
    const w = Math.min(1, scores[best] * 1.6);
    const qvec = noise(hash(q)).map((x, d) => w * fakeChunkVecs[best][d] + (1 - w) * x);
    return { scores, qvec, qfull: null };
  }

  // --- embedding engine: all-MiniLM-L6-v2 running in the browser ---
  let extractor = null;
  let chunkEmb = null;                      // one 384-d vector per chunk, computed on Indexing
  const embed = async (texts) => (await extractor(texts, { pooling: 'mean', normalize: true })).tolist();

  async function loadModel() {
    try {
      const { pipeline } = await import(config.lib);
      const files = new Map();
      extractor = await pipeline('feature-extraction', config.model, {
        progress_callback: (p) => {
          if (p.status !== 'progress' || !p.total) return;
          files.set(p.file, [p.loaded, p.total]);
          let loaded = 0, total = 0;
          files.forEach(([l, t]) => { loaded += l; total += t; });
          const pct = Math.floor((100 * loaded) / total);
          if (pct !== S.modePct) { S.modePct = pct; render('model'); }
        },
      });
      return true;
    } catch (err) {
      console.warn('Embedding model unavailable — falling back to keyword matching.', err);
      return false;
    }
  }

  async function embeddingSearch(q) {
    const [qe] = await embed([q]);
    const scores = chunkEmb.map((ce) => ce.reduce((s, x, d) => s + x * qe[d], 0)); // normalized → dot = cosine
    return { scores, qvec: qe.slice(0, config.dimsShown), qfull: qe };
  }

  // the vectors that go into the DB (and how they are drawn)
  function indexVectors() {
    if (S.mode === 'model') {
      const chunkVecs = chunkEmb.map((v) => v.slice(0, config.dimsShown));
      const scale = Math.max(...chunkVecs.flat().map(Math.abs)) || 1;
      return { chunkVecs, chunkFull: chunkEmb, scale, cutoff: config.cutoff.model, margin: config.margin.model };
    }
    return { chunkVecs: fakeChunkVecs, scale: 1, cutoff: config.cutoff.keyword, margin: config.margin.keyword };
  }

  // scores → top-k → keep the strong ones → extractive answer
  function finish(q, r) {
    const keep = Math.max(S.cutoff, Math.max(...r.scores) - S.margin);
    const results = r.scores
      .map((score, i) => ({ ch: chunks[i], score, used: score >= keep }))
      .sort((a, b) => b.score - a.score)
      .slice(0, config.topK);
    const top = results.find((x) => x.used);
    const answer = top
      ? { text: '', ch: top.ch }                 // the sentence is picked in search()
      : { text: 'I can’t find that in the documents.', ch: null };
    return { query: q, qvec: r.qvec, qfull: r.qfull, scores: r.scores, keep, results, answer };
  }
  // no LLM: answer with the sentence of the best chunk that is closest to the question
  // a sentence ends at . ! ? … followed by a space — not inside "et al.", "e.g.", or a number like 3.5
  const ABBR = /\b(?:et al|e\.g|i\.e|etc|vs|cf|Fig|Eq)\./g;
  const sentences = (t) => (t.replace(ABBR, (m) => m.replace(/\./g, '\u2024')).match(/\S.*?(?:[.!?…]+["”’)]*(?=\s|$)|$)/g) || [t])
    .map((x) => x.replace(/\u2024/g, '.').trim()).filter((x) => x.split(/\s+/).length >= 4);
  async function closestSentence(q, r, ch) {
    const sents = sentences(ch.text);
    if (sents.length < 2) return sents[0] || ch.text;
    let scores;
    if (S.mode === 'model' && r.qfull) {
      scores = (await embed(sents)).map((e) => e.reduce((sum, x, d) => sum + x * r.qfull[d], 0));
    } else {
      const qv = tfidf(tok(q));
      scores = sents.map((x) => cosine(qv, tfidf(tok(x))));
    }
    return sents[scores.indexOf(Math.max(...scores))];
  }
  async function search(q) {
    const r = S.mode === 'model' ? await embeddingSearch(q) : keywordSearch(q);
    const out = finish(q, r);
    if (out.answer.ch) out.answer.text = await closestSentence(q, r, out.answer.ch);
    return out;
  }

  /* =========================================================
     State + rendering
     ========================================================= */
  const blank = () => ({
    stage: 0,                               // 0 raw doc · 1 split · 2 embedded · 3 stored = index ready
    query: '', qvec: null, chunkVecs: null, scale: 1,
    cutoff: config.cutoff.model, margin: config.margin.model, keep: null,
    results: null, answer: null, scores: null, qfull: null, chunkFull: null,
  });
  const S = { mode: 'loading', modePct: 0, llm: { state: 'off', pct: 0, device: '' }, ...blank() };
  let inspecting = null;                    // the step whose insides are shown (see "Look inside")

  const byId = {};
  entities.forEach((e, i) => {
    const el = document.createElement('div');
    el.className = 'entity' + (inspect[e.id] ? '' : ' plain');
    el.dataset.id = e.id;
    el.tabIndex = 0;
    el.setAttribute('role', 'button');
    el.style.gridColumn = e.col;
    el.style.gridRow = e.row;
    el.setAttribute('aria-label', inspect[e.id] ? `${e.name}: look inside` : e.name);
    el.innerHTML = `<div class="stage">${e.vis(S)}</div><span class="name">${e.name}${e.sub ? '<span class="sub"></span>' : ''}</span>`;
    canvas.appendChild(el);
    byId[e.id] = { ...e, el, i };
  });

  function render(id) {
    const e = byId[id];
    e.el.querySelector('.vis').outerHTML = e.vis(S);
    if (e.sub) e.el.querySelector('.sub').innerHTML = e.sub(S);
    if (id === inspecting) renderInspect();
    if (id === 'answer') {                  // the full answer lives in the band
      const { cls, html } = io.answer(S);
      answerBox.className = `box a ${cls}`;
      answerBox.innerHTML = html;
      answerBox.scrollTop = answerBox.scrollHeight;
      answerBy.innerHTML = io.by(S);
      sourcesEl.innerHTML = io.sources(S);
      renderRecap();
    }
  }
  const renderAll = () => entities.forEach((e) => render(e.id));
  renderAll();

  // example questions, under the question box
  const tryRow = document.getElementById('try');
  tryRow.innerHTML = '<span>Try</span><span class="chips">' + examples.map((x) => `<button type="button">${x}</button>`).join('') + '</span>';

  /* =========================================================
     Wires (steps)
     ========================================================= */
  edges.forEach((ed) => {
    ed.g = document.createElementNS(NS, 'g');
    ed.g.setAttribute('class', 'wire' + (ed.under ? ' alt' : ''));
    ed.line = document.createElementNS(NS, 'path');
    ed.line.setAttribute('class', 'line');
    ed.head = document.createElementNS(NS, 'path');
    ed.head.setAttribute('class', 'head');
    ed.g.append(ed.line, ed.head);
    svg.appendChild(ed.g);
    if (ed.label) {
      ed.lbl = document.createElement('span');
      ed.lbl.className = 'wire-label';
      ed.lbl.innerHTML = (ed.rag ? `<b>${ed.rag}</b>` : '') + ed.label;
      canvas.appendChild(ed.lbl);
    }
  });

  function layout() {
    const c = canvas.getBoundingClientRect();
    const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
    const rel = (r) => ({
      l: r.left - c.left, r: r.right - c.left, t: r.top - c.top, b: r.bottom - c.top,
      cx: (r.left + r.right) / 2 - c.left, cy: (r.top + r.bottom) / 2 - c.top,
    });
    const vis = (id) => rel(byId[id].el.querySelector('.vis').getBoundingClientRect());
    const whole = (id) => rel(byId[id].el.getBoundingClientRect());
    const gap = rem * 0.75;
    const place = (lbl, x, y) => { if (lbl) { lbl.style.left = `${x}px`; lbl.style.top = `${y}px`; } };

    svg.setAttribute('viewBox', `0 0 ${c.width} ${c.height}`);

    // "look inside" covers the band and may also use the free space under it, down to the canvas edge
    const insp = document.getElementById('inspect');
    insp.style.bottom = `${-Math.max(0, c.bottom - insp.parentElement.getBoundingClientRect().bottom)}px`;

    edges.forEach((ed) => {
      if (ed.under) {
        // the original question also goes into the prompt: route it under the query lane
        const a = whole(ed.from), b = whole(ed.to);
        const floor = Math.max(...entities.filter((e) => e.row === 3).map((e) => whole(e.id).b)) + rem * 1.3;
        const x1 = a.cx, y1 = a.b + rem * 0.5, x2 = b.cx, y2 = b.b + rem * 0.6, r = rem;
        ed.line.setAttribute('d', `M${x1},${y1} V${floor - r} Q${x1},${floor} ${x1 + r},${floor} H${x2 - r} Q${x2},${floor} ${x2},${floor - r} V${y2}`);
        ed.head.setAttribute('d', `M${x2 - 4.5},${y2 + 6} L${x2},${y2} L${x2 + 4.5},${y2 + 6}`);
        place(ed.lbl, (whole('qvec').r + x2) / 2, floor);
        return;
      }
      const a = vis(ed.from), b = vis(ed.to);
      let x1 = a.r + gap, y1 = a.cy, x2 = b.l - gap, y2 = b.cy;
      if (Math.abs(y1 - y2) < rem) {         // same row: a straight line, even if centres differ by a pixel
        y1 = y2 = Math.round((y1 + y2) / 2) + 0.5;
        ed.line.setAttribute('d', `M${x1},${y1} H${x2}`);
        place(ed.lbl, (x1 + x2) / 2, y1 - rem * 1.1);
      } else {
        const k = (x2 - x1) * 0.55;
        ed.line.setAttribute('d', `M${x1},${y1} C${x1 + k},${y1} ${x2 - k},${y2} ${x2},${y2}`);
        place(ed.lbl, (x1 + x2) / 2, (y1 + y2) / 2);
      }
      ed.head.setAttribute('d', `M${x2 - 6},${y2 - 4.5} L${x2},${y2} L${x2 - 6},${y2 + 4.5}`);
    });
  }
  new ResizeObserver(layout).observe(canvas);
  if (document.fonts) document.fonts.ready.then(layout);
  window.addEventListener('load', layout);

  /* =========================================================
     Highlight a whole phase while its button is hovered (null clears it)
     ========================================================= */
  edges.forEach((ed) => { ed.phase = byId[ed.from].lane === 'query' || byId[ed.to].lane === 'query' ? 'query' : 'index'; });

  // a phase: its entities (incl. the shared embedding model and vector DB) and its arrows
  function showPhase(p) {
    canvas.classList.toggle('focus', !!p);
    edges.forEach((ed) => {
      ed.g.classList.toggle('on', ed.phase === p);
      if (ed.lbl) ed.lbl.classList.toggle('on', ed.phase === p);
    });
    Object.values(byId).forEach((e) => {
      e.el.classList.toggle('near', !!p && (e.lane === p || e.lane === 'both'));
    });
  }

  Object.values(byId).forEach((e) => {
    e.el.addEventListener('click', (ev) => {
      if (ev.target.closest('.load-llm')) { loadLLM(); return; }   // the switch after the LLM's name
      toggleInspect(e.id);
    });
    e.el.addEventListener('keydown', (ev) => {
      if (ev.target !== e.el) return;
      if (ev.key === 'Enter' || ev.key === ' ') { ev.preventDefault(); toggleInspect(e.id); }
    });
  });


  /* =========================================================
     Look inside: the concrete contents of one step, over the question/answer band
     ========================================================= */
  const panel = document.getElementById('inspect');
  const recap = panel.querySelector('.recap');

  // the question and answer, one line each side, above the open step
  function renderRecap() {
    if (!inspecting) return;
    recap.querySelector('.rq').textContent = input.value.trim() || '—';
    recap.querySelector('.ra').textContent = S.answer ? answerBox.textContent : '—';
  }
  function renderInspect() {
    if (!inspecting) return;
    const e = byId[inspecting];
    const { sub = '', body } = inspect[inspecting](S);
    panel.querySelector('.io-label').innerHTML = `${e.name}<span>${sub}</span>`;
    const box = panel.querySelector('.inspect-body');
    const keep = box.scrollTop;
    box.innerHTML = body;
    box.scrollTop = keep;
    renderRecap();
  }
  function openInspect(id) {
    if (inspecting) byId[inspecting].el.classList.remove('inspected');
    inspecting = id && inspect[id] ? id : null;
    panel.hidden = !inspecting;
    if (!inspecting) return;
    byId[inspecting].el.classList.add('inspected');
    panel.querySelector('.inspect-body').scrollTop = 0;
    renderInspect();
  }
  const toggleInspect = (id) => openInspect(inspecting === id ? null : id);
  panel.querySelector('.close').addEventListener('click', () => openInspect(null));
  recap.addEventListener('click', () => openInspect(null));
  panel.addEventListener('click', (ev) => { if (ev.target.closest('.load-llm')) loadLLM(); });

  /* =========================================================
     Phases: ① build the index (offline) → ② ask (online)
     ========================================================= */
  const input = document.getElementById('q');
  input.value = defaultQuery;
  input.placeholder = 'Ask about LLM agents…';

  let runId = 0;
  let building = null;                      // the index build in progress (a promise), if any
  let inferring = false;

  // both buttons look the same; "…" while running. Reset sits next to Indexing once the index exists.
  function updatePhase() {
    buildBtn.classList.toggle('busy', !!building);
    inferBtn.classList.toggle('busy', inferring);
    restartBtn.hidden = S.stage < 3 || !!building;
  
    inferBtn.disabled = S.stage < 3 || !!building;
  
    showPhase(S.stage < 3 ? 'index' : 'query');
  }

  // ① offline, once: split → embed → store. Resolves true once the index exists.
  function buildIndex() {
    if (S.stage >= 3) return Promise.resolve(true);
    if (!building) {
      building = doBuild().finally(() => { building = null; updatePhase(); });
      updatePhase();
    }
    return building;
  }

  // progress shows under "Indexing" only while it runs
  const when = buildBtn.querySelector('.when');
  const WHEN = when.textContent;
  const progress = (t) => { when.textContent = t || WHEN; };
  const paint = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));   // let the page redraw

  // split → embed → store, then everything appears at once
  async function doBuild() {
    progress('fetching article…');
    await paint();
    await docReady;                         // the article (or the offline excerpts)
    split();
    buildKeyword();
    progress('loading model…');
    await modelReady;                       // embed every chunk (the model may still be downloading)
    if (S.mode === 'model' && (!chunkEmb || chunkEmb.length !== chunks.length)) {
      try {
        const texts = chunks.map((ch) => `${ch.title}. ${ch.text}`);
        const out = [];
        for (let k = 0; k < texts.length; k += 4) {   // a few at a time, so the page can show progress
          progress(`embedding ${k}/${texts.length}`);
          await paint();
          out.push(...(await embed(texts.slice(k, k + 4))));
        }
        chunkEmb = out;
      } catch (err) {
        console.warn('Embedding failed — falling back to keyword matching.', err);
        S.mode = 'keyword';
        render('model');
      }
    }
    progress();
    Object.assign(S, indexVectors());
    S.stage = 3;                            // chunks, vectors and the vector DB are all filled now
    renderAll();
    layout();
    return true;
  }

  // Reset: back to the first screen (empty index, no answer) — the downloaded models stay
  restartBtn.addEventListener('click', () => {
    if (building) return;
    runId++;                                // a run still in progress stops where it is
    inferring = false;
    Object.assign(S, blank());
    updatePhase();
    renderAll();
    layout();
    buildBtn.focus();                       // ① is next again
  });

  // ① Indexing: build the index once (the documents don't change, so there is nothing to redo)
  buildBtn.addEventListener('click', () => {
    if (building) return;
    buildIndex().then((ok) => {
      if (!ok) return;
      input.focus();                        // ② is next: the question box
      input.setSelectionRange(input.value.length, input.value.length);
    });
  });
  // ② Inference: answer the question in the box
  inferBtn.addEventListener('click', () => {
    if (!input.value.trim()) input.value = defaultQuery;
    run(input.value);
  });
  [[buildBtn, 'index'], [inferBtn, 'query']].forEach(([b, p]) => {
  const on = () => {
    if (!b.disabled) showPhase(p);
  };
    b.addEventListener('mouseenter', on);
    b.addEventListener('focus', on);
    b.addEventListener('mouseleave', updatePhase);
    b.addEventListener('blur', () => {
      if (!b.matches(':hover')) updatePhase();
    });
  });

  /* =========================================================
     Run a query through the pipeline
     ========================================================= */
  // search → retrieve → augment → generate, then every step appears at once
  async function run(q) {
    q = q.trim();
    if (!q) return;
    const id = ++runId;
    inferring = true;
    updatePhase();
    if (S.stage < 3 && !(await buildIndex())) return;   // asked before indexing: ① runs first, then ②
    if (id !== runId) return;
    updatePhase();
    const next = await search(q);
    if (id !== runId) return;               // a newer query started meanwhile

    // real LLM loaded + at least one chunk kept → let it write the answer
    const used = next.results.filter((r) => r.used);
    let writing = null;
    if (S.llm.state === 'ready' && used.length) {
      next.answer = { by: 'llm', text: '', ch: used[0].ch, sources: used.map((r) => r.ch), live: true };
      writing = generate(id, q, used);
    }
    Object.assign(S, next);
    renderAll();
    layout();
    if (writing) {                          // the LLM keeps streaming into the answer box
      await writing;
      if (id !== runId) return;
      S.answer.live = false;
      render('answer');
      render('llm');
      layout();
    }
    if (id !== runId) return;
    inferring = false;
    updatePhase();
  }

  /* =========================================================
     Optional real LLM — downloaded only on request, runs in a Web Worker
     ========================================================= */
  let worker = null;
  const waiting = new Map();                // run id → resolve()

  function generate(id, q, used) {
    return new Promise((resolve) => {
      waiting.set(id, resolve);
      worker.postMessage({ type: 'generate', id, messages: promptMessages(q, used), maxTokens: config.llm.maxTokens });
    });
  }

  function failLLM(message) {
    console.warn('LLM unavailable:', message);
    if (worker) worker.terminate();
    worker = null;
    S.llm = { ...S.llm, state: 'error', pct: 0, device: '' };
    waiting.forEach((resolve) => resolve());
    waiting.clear();
    render('llm');
  }

  function loadLLM() {
    if (S.llm.state === 'loading' || S.llm.state === 'ready') return;
    S.llm = { ...S.llm, state: 'loading', pct: 0, device: '' };
    render('llm');
    worker = new Worker('llm-worker.js', { type: 'module' });
    worker.onerror = (e) => failLLM(e.message || 'worker error');
    worker.onmessage = ({ data: m }) => {
      if (m.type === 'progress') {
        if (m.pct !== S.llm.pct) { S.llm.pct = m.pct; render('llm'); }
      } else if (m.type === 'ready') {
        S.llm = { ...S.llm, state: 'ready', pct: 100, device: m.device };
        render('llm');
        if (S.results) run(input.value || S.query);   // same question again, now with a real answer
      } else if (m.type === 'error') {
        failLLM(m.message);
      } else if (m.type === 'token') {
        if (m.id !== runId || !S.answer || S.answer.by !== 'llm') return;
        S.answer.text += m.t;
        render('answer');
      } else if (m.type === 'done') {
        const resolve = waiting.get(m.id);
        if (resolve) { waiting.delete(m.id); resolve(); }
      }
    };
    worker.postMessage({ type: 'load', libUrl: config.lib, model: config.llm.model, dtype: config.llm.dtype });
  }

  input.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && !ev.shiftKey) { ev.preventDefault(); run(input.value); }
    if (ev.key === 'Escape') input.blur();
  });
  tryRow.addEventListener('click', (ev) => {
    const b = ev.target.closest('button');
    if (!b) return;
    ev.stopPropagation();
    input.value = b.textContent;
    run(b.textContent);
  });

  // Esc closes the look-inside panel
  document.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape' && !ev.target.closest('textarea, input')) openInspect(null);
  });

  /* =========================================================
     Start: phase 1 is open; the embedding model downloads in the background
     ========================================================= */
  updatePhase();
  // the document exists before Indexing: fetch the whole article now (offline → the short excerpts)
  const docReady = fetch(SOURCE.url)
    .then((r) => (r.ok ? r.text() : Promise.reject(new Error(`HTTP ${r.status}`))))
    .then(setArticle)
    .catch((err) => { console.warn('Article unavailable — using the built-in excerpts.', err); useExcerpts(); })
    .finally(() => render('docs'));
  const modelReady = loadModel().then((ok) => {
    S.mode = ok ? 'model' : 'keyword';
    render('model');
  });

  // The LLM was downloaded on an earlier visit → its file is still in the browser's cache
  // (transformers.js keeps it there), so load it again without asking: no download, just a few seconds.
  async function llmCached() {
    try {
      if (!window.caches) return false;
      const file = `${config.llm.model}/resolve/main/onnx/model_${config.llm.dtype}.onnx`;
      const keys = await (await caches.open('transformers-cache')).keys();
      return keys.some((r) => r.url.endsWith(file));
    } catch (_) {
      return false;
    }
  }
  llmCached().then((yes) => { if (yes) loadLLM(); });
})();
