/* =========================================================
   RAG pipeline — content
   - doc/chunks: the knowledge base — a blog post, fetched in full (excerpts if offline), cut into chunks
   - entities: nouns in the diagram (grid position + drawing, optional sub line under the name)
   - edges:    steps = arrows between entities
   Drawings are functions of the live state S (see app.js); "look inside" shows the details.
   ========================================================= */
window.RAG = (function () {
  /* ---------- knowledge base: one blog post ----------
     app.js fetches the full article from its page when the site opens; Indexing splits it into chunks.
     If the page can't be reached, short verbatim excerpts stand in ("…" = text skipped). */
  const SOURCE = {
    title: 'LLM Powered Autonomous Agents',
    author: 'Lilian Weng',
    year: 2023,
    url: 'https://lilianweng.github.io/posts/2023-06-23-agent/',
  };
  // offline stand-in: short verbatim excerpts, one chunk each
  const excerpts = [
    { title: 'Task decomposition', text: 'The model is instructed to “think step by step” to utilize more test-time computation to decompose hard tasks … Task decomposition can be done (1) by LLM with simple prompting like … (3) with human inputs.' },
    { title: 'Self-reflection', text: 'Self-reflection is a vital aspect that allows autonomous agents to improve iteratively … ReAct integrates reasoning and acting within LLM by extending the action space … Reflexion has a standard RL setup, in which the reward model provides a simple binary reward …' },
    { title: 'Memory', text: 'Sensory memory as learning embedding representations for raw inputs, including text, image or other modalities; … Short-term memory as in-context learning. It is short and finite, … Long-term memory as the external vector store that the agent can attend to at query time, accessible via fast retrieval.' },
    { title: 'Vector search', text: 'A standard practice is to save the embedding representation of information into a vector store database … To optimize the retrieval speed, the common choice is the approximate nearest neighbors (ANN) algorithm … A couple common choices of ANN algorithms for fast MIPS: LSH … ANNOY … HNSW … FAISS … ScaNN' },
    { title: 'Tool use', text: 'A MRKL system is proposed to contain a collection of “expert” modules and the general-purpose LLM works as a router … Toolformer … fine-tune a LM to learn to use external tool APIs. … HuggingGPT … is a framework to use ChatGPT as the task planner to select models available in HuggingFace platform …' },
    { title: 'Challenges', text: 'The restricted context capacity limits the inclusion of historical information … LLMs struggle to adjust plans when faced with unexpected errors, making them less robust compared to humans … Current agent system relies on natural language as an interface between LLMs and external components …' },
  ];

  // the document as sections of paragraphs (kind: loading → full | excerpts); chunks are cut from it on Indexing
  const doc = { kind: 'loading', sections: [], words: 0 };
  const chunks = [];                        // refilled in place by split(), so every view sees the same array
  const wordCount = (t) => t.split(/\s+/).filter(Boolean).length;

  // the article page → its prose, section by section (code, figures, tables and references left out)
  function setArticle(html) {
    const body = new DOMParser().parseFromString(html, 'text/html').querySelector('.post-content');
    if (!body) throw new Error('article body not found');
    body.querySelectorAll('.toc, pre, figure, table, script, style, img, .anchor').forEach((n) => n.remove());
    const sections = [];
    let cur = null;
    for (const el of body.querySelectorAll('h1, h2, h3, p, li')) {
      if (el.parentElement.closest('p, li')) continue;            // already inside an outer block
      const text = el.textContent.replace(/\s+/g, ' ').replace(/\s*#$/, '').trim();
      if (!text) continue;
      if (/^H[1-3]$/.test(el.tagName)) {
        if (/^(Citation|References)$/i.test(text)) break;
        cur = { title: text.replace(/^Component \w+: /, ''), paras: [] };
        sections.push(cur);
      } else {
        if (!cur) { cur = { title: 'Introduction', paras: [] }; sections.push(cur); }
        cur.paras.push(el.tagName === 'LI' ? `• ${text}` : text);
      }
    }
    const kept = sections.filter((x) => x.paras.length);
    const words = kept.reduce((n, x) => n + x.paras.reduce((m, q) => m + wordCount(q), 0), 0);
    if (words < 1000) throw new Error('the article text looks incomplete');
    Object.assign(doc, { kind: 'full', sections: kept, words });
  }
  function useExcerpts() {
    Object.assign(doc, {
      kind: 'excerpts',
      sections: excerpts.map((x) => ({ title: x.title, paras: [x.text] })),
      words: excerpts.reduce((n, x) => n + wordCount(x.text), 0),
    });
  }

  // chunking: about CHUNK_WORDS words each, cut at paragraph ends (a very long paragraph at sentence ends),
  // never mixing two sections — the usual recipe. Each excerpt is short, so it stays one chunk.
  const CHUNK_WORDS = 150;
  const bySentence = (para, max) => {
    const out = [];
    let buf = '';
    (para.match(/[^.!?]+[.!?]+["”’)]*\s*|[^.!?]+$/g) || [para]).forEach((sent) => {
      if (buf && wordCount(buf) + wordCount(sent) > max) { out.push(buf.trim()); buf = ''; }
      buf += sent;
    });
    if (buf.trim()) out.push(buf.trim());
    return out;
  };
  function split() {
    const out = [];
    // a very short section (an intro line under a heading) is carried into the next one
    const secs = [];
    let carry = [];
    doc.sections.forEach((sec, k) => {
      const paras = [...carry, ...sec.paras];
      const short = paras.reduce((m, q) => m + wordCount(q), 0) < 60 && k < doc.sections.length - 1;
      if (short) carry = paras; else { secs.push({ title: sec.title, paras }); carry = []; }
    });
    secs.forEach((sec) => {
      const pieces = sec.paras.flatMap((q) => (wordCount(q) <= CHUNK_WORDS * 1.3 ? [q] : bySentence(q, CHUNK_WORDS)));
      const parts = [];
      let buf = [];
      const size = () => buf.reduce((m, q) => m + wordCount(q), 0);
      pieces.forEach((q) => {
        if (buf.length && size() + wordCount(q) > CHUNK_WORDS * 1.2) { parts.push(buf.join(' ')); buf = []; }
        buf.push(q);
      });
      if (buf.length) {
        // a short leftover at the end of a section joins the piece before it
        if (parts.length && size() < 60) parts[parts.length - 1] += ` ${buf.join(' ')}`; else parts.push(buf.join(' '));
      }
      parts.forEach((text, k) => out.push({ title: parts.length > 1 ? `${sec.title} · ${k + 1}` : sec.title, sec: sec.title, part: parts.length > 1 ? k + 1 : 0, text }));
    });
    chunks.length = 0;
    out.forEach((ch, i) => chunks.push({ ...ch, i }));
  }

  const config = {
    topK: 3,
    dimsShown: 12,
    model: 'Xenova/all-MiniLM-L6-v2',
    lib: 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1',
    // a chunk is used as evidence only if score ≥ cutoff AND it is within `margin` of the best match
    cutoff: { model: 0.3, keyword: 0.1 },
    margin: { model: 0.1, keyword: 1 },
    llm: {                                  // optional, downloaded only when the user asks for it
      model: 'onnx-community/Qwen2.5-0.5B-Instruct',
      label: 'Qwen2.5-0.5B',
      dtype: 'q4',       // 4-bit weights, 32-bit math: q8 gives gibberish, q4f16 broke on some WebGPU drivers
      size: '≈790 MB',
      maxTokens: 96,
      system: 'Answer the question using only the context below. If the context does not contain the answer, reply "I don\'t know." Answer in one or two sentences and cite the source number, like [1].',
    },
  };

  const defaultQuery = 'What is Task Decomposition?';
  const examples = [
    'Which algorithms make vector search fast?',
    'How can an LLM use outside services?',
    'Who invented the transformer?',
  ];

  /* ---------- drawing helpers ---------- */
  // every drawing (except the query vector) fills the same frame: --fw × --fh in styles.css
  const esc = (t) => t.replace(/[&<>"]/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[ch]));
  const lines = (n) => '<i></i>'.repeat(n);
  const clamp = (x) => Math.max(-1, Math.min(1, x));
  const strip = (v, scale) =>
    `<span class="strip">${v.map((x) => `<i style="opacity:${(0.1 + 0.9 * (clamp(x / scale) + 1) / 2).toFixed(2)}"></i>`).join('')}</span>`;
  const emptyStrip = () => `<span class="strip empty">${lines(config.dimsShown)}</span>`;
  // the chunks and vectors drawings have ROWS rows: every chunk if they fit, else the first ones + "+ n more"
  const ROWS = 6;
  const rows = (draw, more) => (chunks.length <= ROWS
    ? chunks.map(draw)
    : [...chunks.slice(0, ROWS - 1).map(draw), more(chunks.length - ROWS + 1)]).join('');
  // a chunk's name in a thumbnail: a long section name ends in "…", but its part number always shows
  const tname = (ch) => `<span class="sec">${esc(ch.sec || ch.title)}</span>${ch.part ? `<span class="part">&nbsp;·&nbsp;${ch.part}</span>` : ''}`;
  const usedSet = (S) => new Set((S.results || []).filter((r) => r.used).map((r) => r.ch.i));
  const loadBtn = (label) => `<button type="button" class="load-llm" title="Download ${config.llm.model} and run it in your browser">${label}</button>`;
  // in brackets after the LLM's name: the switch to a real model → download % → which model is loaded
  // under each model's name: which model it is (the LLM also: how to load it / how far it has got)
  const modelSub = (S) => (S.mode === 'keyword' ? 'unavailable · keyword match instead' : config.model.split('/')[1]);
  const llmSub = (L) => config.llm.label + {
    off: () => ` · ${loadBtn(`load ${config.llm.size}`)}`,
    loading: () => ` · ${L.pct > 0 && L.pct < 100 ? `${L.pct}%` : 'starting…'}`,
    ready: () => '',
    error: () => ` · ${loadBtn('retry')}`,
  }[L.state]();

  // both models are neural networks (transformers): the same drawing, the LLM just much bigger
  const net = (...layers) => {
    const link = (A, B) => A.flatMap(([x1, y1]) => B.map(([x2, y2]) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`)).join('');
    const links = layers.slice(1).map((L, k) => link(layers[k], L)).join('');
    const dots = layers.flat().map(([x, y]) => `<circle cx="${x}" cy="${y}" r="2.6"/>`).join('');
    return `<svg class="net" viewBox="0 0 40 40" aria-hidden="true"><g class="links">${links}</g><g class="nodes">${dots}</g></svg>`;
  };
  const col = (x, n, gap = 9) => Array.from({ length: n }, (_, k) => [x, 20 + (k - (n - 1) / 2) * gap]);
  const MODEL = net(col(10, 2, 14), col(20, 3, 12), col(30, 2, 14));   // ≈22 M parameters
  const LLM = net(col(4, 3, 10.5), col(14.7, 4, 10.5), col(25.3, 4, 10.5), col(36, 3, 10.5));   // ≈500 M parameters

  const USER = `<svg viewBox="0 0 40 40" aria-hidden="true"><circle cx="20" cy="14" r="7"/><path d="M7 36C7 28 12.5 23.5 20 23.5S33 28 33 36"/></svg>`;

  // vector DB: one slot per chunk (3 × 2); the retrieved ones turn black
  const db = (S) => {
    const used = usedSet(S);
    // six slots stand for the stored rows; as many as were retrieved light up
    const pills = Array.from({ length: 6 }, (_, k) => {
      const x = 19 + (k % 3) * 29, y = 43 + Math.floor(k / 3) * 21;
      const cls = S.stage < 3 ? 'slot' : k < used.size ? 'hit' : 'kept';
      return `<rect class="${cls}" x="${x}" y="${y}" width="24" height="10" rx="5"/>`;
    }).join('');
    return `<div class="vis db"><svg viewBox="0 0 120 102" aria-hidden="true">
      <path class="body" d="M8 14V88A52 12 0 0 0 112 88V14"/>
      <ellipse class="lid" cx="60" cy="14" rx="52" ry="12"/>${pills}</svg></div>`;
  };

  /* ---------- entities, in walk-through order ---------- */
  // col 1 holds the phase buttons · row: 1 = indexing lane (top) · 2 = shared middle · 3 = query lane (bottom)
  // the question box and the full answer live in the band under the diagram (see `io` below)
  const entities = [
    { id: 'docs', name: 'Documents', col: 2, row: 1, lane: 'index',
      vis: () => `<div class="vis docs"><span class="page p3"></span><span class="page p2"></span><span class="page p1">${lines(6)}</span></div>` },
    { id: 'chunks', name: 'Chunks', col: 3, row: 1, lane: 'index',
      vis: (S) => `<div class="vis chunks">${S.stage >= 1
        ? rows((ch) => `<span class="blk">${tname(ch)}</span>`, (n) => `<span class="blk more"><span class="sec">+ ${n} more</span></span>`)
        : '<span class="blk empty"></span>'.repeat(ROWS)}</div>` },
    { id: 'model', name: 'Embedding Model', col: 4, row: 2, lane: 'both',
      vis: () => `<div class="vis tile model">${MODEL}</div>`,
      sub: modelSub },
    { id: 'vecs', name: 'Vectors', col: 5, row: 1, lane: 'index',
      vis: (S) => `<div class="vis vecs">${S.stage >= 2
        ? rows((ch) => strip(S.chunkVecs[ch.i], S.scale), (n) => `<span class="strip more">+ ${n} more</span>`)
        : emptyStrip().repeat(ROWS)}</div>` },
    { id: 'db', name: 'Vector DB', col: 6, row: 2, lane: 'both',
      vis: db },
    { id: 'user', name: 'User', col: 2, row: 3, lane: 'query',
      vis: () => `<div class="vis tile user">${USER}</div>` },
    { id: 'query', name: 'Query', col: 3, row: 3, lane: 'query',
      vis: () => `<div class="vis qicon">${lines(3)}</div>` },
    { id: 'qvec', name: 'Query Vector', col: 5, row: 3, lane: 'query',
      vis: (S) => `<div class="vis vecs one">${S.qvec ? strip(S.qvec, S.scale) : emptyStrip()}</div>` },
    { id: 'topk', name: 'Top-k Chunks', col: 7, row: 2, lane: 'query',
      vis: (S) => `<div class="vis topk">${S.results
        ? S.results.map((r) => `<span class="hit${r.used ? ' used' : ''}"><span class="t">${tname(r.ch)}</span><span class="s"><span class="bar"><i style="width:${Math.max(0, Math.round(r.score * 100))}%"></i></span><em>${r.score.toFixed(2)}</em></span></span>`).join('')
        : '<span class="hit empty"></span>'.repeat(config.topK)}</div>` },
    { id: 'prompt', name: 'Prompt', col: 8, row: 2, lane: 'query',
      vis: (S) => {
        const used = (S.results || []).filter((r) => r.used);
        const slots = Array.from({ length: config.topK }, (_, k) => (used[k]
          ? `<span class="blk">${lines(1)}</span>`
          : '<span class="blk empty"></span>')).join('');
        return `<div class="vis prompt"><i class="ln"></i><i class="ln s"></i>${slots}<i class="ln q"></i></div>`;
      } },
    { id: 'llm', name: 'LLM', col: 9, row: 2, lane: 'query',
      vis: () => `<div class="vis tile llm">${LLM}</div>`,
      sub: (S) => llmSub(S.llm) },
    { id: 'answer', name: 'Answer', col: 10, row: 2, lane: 'query',
      vis: (S) => {
        const a = S.answer;
        const dots = '<b></b>'.repeat(sourcesOf(a).length);
        return `<div class="vis aicon${!a ? ' empty' : !a.ch ? ' none' : ''}">${lines(3)}<span class="dots">${dots}</span></div>`;
      } },
  ];

  /* ---------- the answer, in full (the band under the diagram) ---------- */
  function sourcesOf(a) {
    if (!a || !a.ch) return [];
    return a.by === 'llm' ? a.sources : [a.ch];
  }
  const io = {
    // → { cls, html } for the answer box
    answer(S) {
      const a = S.answer;
      // empty: a first-run guide, gone once there is an answer (and back after Reset)
      if (!a) return { cls: 'empty', html: `${S.stage < 3 ? 'Press 1 Indexing, then 2 Inference.' : 'Now press 2 Inference, or Enter in the question box.'} The answer appears here.<br>Click any picture above to see what’s inside it.` };
      if (!a.ch) return { cls: 'none', html: a.text };
      if (a.by === 'llm') {
        const words = a.text.replace(/\[\d+\]/g, '');
        const blank = !a.live && !/[a-z]/i.test(words);
        // answers about this English corpus are plain text: broken bytes or mostly non-Latin = garbage
        const garbled = /\uFFFD/.test(words) || (words.length > 12 && (words.match(/[^\x00-\x7F’‘“”–—…]/g) || []).length > words.length * 0.2);
        if (garbled) return { cls: 'none', html: 'The model’s output was unreadable on this device.' };
        if (blank) return { cls: 'none', html: `The model returned no answer${a.text.trim() ? ` (only “${esc(a.text.trim())}”)` : ''}.` };
        return { cls: a.live ? 'live' : '', html: esc(a.text) };
      }
      return { cls: '', html: `${esc(a.text)} <b>[1]</b>` };              // no LLM loaded: a quote from the best chunk
    },
    // next to the "Answer" label: who wrote it
    by(S) {
      const a = S.answer;
      if (!a || !a.ch) return '';
      return a.by === 'llm' ? `written by ${config.llm.label}` : 'no LLM loaded, so this quotes the closest sentence of the top chunk';
    },
    sources: (S) => sourcesOf(S.answer)
      .map((c, k) => `<span class="src"><b>[${k + 1}]</b> ${esc(c.title)}</span>`).join(''),
  };

  /* ---------- the prompt that goes to the LLM (also shown in "look inside") ---------- */
  const promptMessages = (q, used) => [
    { role: 'system', content: config.llm.system },
    { role: 'user', content: `Context:\n${used.map((r, k) => `[${k + 1}] ${r.ch.title}: ${r.ch.text}`).join('\n')}\n\nQuestion: ${q}` },
  ];

  /* ---------- look inside: what each step holds, concretely ---------- */
  const fmt = (x) => (x < 0 ? '−' : '') + Math.abs(x).toFixed(3);
  const preview = (v) => `[${v.slice(0, 3).map(fmt).join(', ')}, …]`;
  const heat = (v, scale) => `<span class="heat">${v.map((x) => `<i style="opacity:${(0.06 + 0.94 * (clamp(x / scale) + 1) / 2).toFixed(2)}"></i>`).join('')}</span>`;
  const maxAbs = (rows) => Math.max(...rows.flat().map(Math.abs)) || 1;
  const words = (t) => t.split(/\s+/).length;
  const wait = (msg) => ({ body: `<p class="wait">${msg}</p>` });
  const noModel = (S) => S.mode !== 'model' && wait('The embedding model could not load, so this page falls back to keyword matching (no real vectors).');

  const inspect = {
    docs: () => (doc.kind === 'loading' ? wait('Fetching the article from its page…') : {
      sub: `<a href="${SOURCE.url}" target="_blank" rel="noopener">“${SOURCE.title}”, ${SOURCE.author} ${SOURCE.year}</a> · ${doc.kind === 'full'
        ? `the full article, fetched from its page · ${doc.words.toLocaleString('en')} words (code, figures and references left out)`
        : 'the page could not be reached, so short excerpts stand in · “…” marks skipped text'}`,
      body: `<div class="doc-text">${doc.sections.map((sec) => `<h5>${esc(sec.title)}</h5>${sec.paras.map((q) => `<p>${esc(q)}</p>`).join('')}`).join('')}</div>`,
    }),
    chunks: (S) => (S.stage < 1 ? wait('Not split yet — press <b>Indexing</b>.') : {
      sub: `the document cut into ${chunks.length} pieces${doc.kind === 'full' ? ` of about ${CHUNK_WORDS} words, at paragraph ends, never across sections` : ', one per excerpt'} · each piece is embedded and retrieved on its own`,
      body: `<div class="cgrid">${chunks.map((ch) => `<div><b>#${ch.i + 1} ${esc(ch.title)}</b> <span class="dim">${words(ch.text)} words</span><p>${esc(ch.text)}</p></div>`).join('')}</div>`,
    }),
    model: (S) => ({
      sub: 'turns any text into 384 numbers; texts with similar meaning get similar numbers',
      body: `<dl class="facts">
        <dt>Model</dt><dd>${config.model.split('/')[1]} (sentence-transformers), ≈23 MB, running in your browser</dd>
        <dt>Steps</dt><dd>text → tokens → 6 transformer layers → average over tokens → scale to length 1</dd>
        <dt>Output</dt><dd>384 numbers per text${S.chunkFull ? ` — e.g. “${esc(chunks[0].title)}” → ${preview(S.chunkFull[0])}` : ''}</dd>
        <dt>Used</dt><dd>twice: for every chunk while indexing, and for every question</dd></dl>`,
    }),
    vecs: (S) => (S.stage < 2 ? wait('No vectors yet — press <b>Indexing</b>.') : noModel(S) || {
      sub: 'one vector per chunk: 384 numbers each (darker = larger) · the diagram shows only the first 12',
      body: (() => {
        const sc = maxAbs(S.chunkFull);
        return `<div class="vrows">${chunks.map((ch) => `<div class="vrow"><span class="vt">#${ch.i + 1} ${esc(ch.title)}</span>${heat(S.chunkFull[ch.i], sc)}<span class="vn">${preview(S.chunkFull[ch.i])}</span></div>`).join('')}</div>`;
      })(),
    }),
    db: (S) => (S.stage < 3 ? wait('Empty — press <b>Indexing</b> to store the vectors.') : {
      sub: 'each row keeps the vector (to search by meaning) next to the original text (to put in the prompt)',
      body: (() => {
        const used = usedSet(S);
        const sc = S.chunkFull ? maxAbs(S.chunkFull) : 1;
        return `<div class="vrows">${chunks.map((ch) => `<div class="vrow db-row${used.has(ch.i) ? ' hit' : ''}"><span class="vt">id ${ch.i + 1}</span>${S.chunkFull ? heat(S.chunkFull[ch.i], sc) : ''}<span class="dt">${esc(ch.text)}</span></div>`).join('')}</div>`;
      })(),
    }),
    query: (S) => ({
      sub: 'used twice: embedded into the query vector, and copied word for word into the prompt',
      body: S.query ? `<p class="said">“${esc(S.query)}”</p>` : '<p class="wait">Type a question below and press <b>Ask</b>.</p>',
    }),
    qvec: (S) => (!S.results ? wait('No question yet — ask one below.') : noModel(S) || {
      sub: `your question as ${S.qfull.length} numbers (darker = larger), made by the same model as the chunk vectors · Top-k compares it with each of them`,
      body: `<div class="vrows"><div class="vrow q"><span class="vt">your question</span>${heat(S.qfull, maxAbs([S.qfull]))}<span class="vn"></span></div></div>
        <p class="nums">[${S.qfull.map(fmt).join(', ')}]</p>`,
    }),
    topk: (S) => (!S.results ? wait('No question yet — ask one below.') : {
      sub: `all ${chunks.length} chunks ranked by similarity · top ${config.topK} are retrieved, then kept only if ≥ ${S.keep.toFixed(2)} (= max(${S.cutoff.toFixed(2)}, best − ${S.margin.toFixed(2)}))`,
      body: `<div class="krows">${chunks.map((ch) => ({ ch, score: S.scores[ch.i] })).sort((a, b) => b.score - a.score).map((r, k) => {
        const kept = k < config.topK && r.score >= S.keep;
        const why = kept ? 'kept' : k >= config.topK ? `not in top ${config.topK}` : `below ${S.keep.toFixed(2)}`;
        return `<div class="krow${kept ? ' used' : ''}"><span class="rk">${k + 1}</span><span class="kt">${esc(r.ch.title)}</span><span class="bar"><i style="width:${Math.max(0, Math.round(r.score * 100))}%"></i></span><em>${r.score.toFixed(2)}</em><span class="why">${why}</span><span class="dt">${esc(r.ch.text)}</span></div>`;
      }).join('')}</div>`,
    }),
    prompt: (S) => {
      if (!S.results) return wait('No question yet — ask one below.');
      const used = S.results.filter((r) => r.used);
      if (!used.length) return wait('No chunk was similar enough, so no prompt is built — the app answers “I can’t find that in the documents.”');
      return {
        sub: `exactly what the LLM receives: the rules, ${used.length} retrieved chunk${used.length > 1 ? 's' : ''}, and your question`,
        body: `<div class="msgs">${promptMessages(S.query, used).map((m) => `<div class="msg"><span class="role">${m.role}</span><pre>${esc(m.content)}</pre></div>`).join('')}</div>`,
      };
    },
    llm: (S) => ({
      sub: 'reads the prompt and writes the answer, one token at a time',
      body: `<dl class="facts">
        <dt>Model</dt><dd>${config.llm.model.split('/')[1]} · 4-bit · ${config.llm.size} · runs in your browser (WebGPU, else CPU)</dd>
        <dt>Settings</dt><dd>greedy (always the most likely next token), at most ${config.llm.maxTokens} new tokens</dd>
        <dt>Now</dt><dd>${{
          ready: () => `loaded · ${S.llm.device === 'webgpu' ? 'WebGPU' : 'CPU'}`,
          loading: () => `downloading${S.llm.pct > 0 && S.llm.pct < 100 ? ` ${S.llm.pct}%` : '…'}`,
          error: () => `failed to load · ${loadBtn('retry')}`,
          off: () => `not loaded, so the answer quotes the top chunk instead · ${loadBtn(`load it (${config.llm.size})`)}`,
        }[S.llm.state]()}</dd></dl>`,
    }),
    answer: (S) => {
      const a = S.answer;
      if (!a) return wait('No answer yet — ask a question below.');
      const src = sourcesOf(a);
      return {
        sub: a.by === 'llm' ? `written by ${config.llm.label} from the retrieved chunks` : a.ch ? 'no LLM loaded: the sentence of the best chunk closest to your question' : 'no chunk matched',
        body: `<p class="said">${io.answer(S).html}</p>${src.length ? `<div class="krows">${src.map((c, k) => `<div class="krow"><span class="rk">[${k + 1}]</span><span class="kt">${esc(c.title)}</span><span class="dt">${esc(c.text)}</span></div>`).join('')}</div>` : ''}`,
      };
    },
  };

  /* ---------- steps = arrows between entities ---------- */
  const edges = [
    { from: 'docs', to: 'chunks', label: 'split' },
    { from: 'chunks', to: 'model', label: 'embed' },
    { from: 'model', to: 'vecs' },
    { from: 'vecs', to: 'db', label: 'store' },
    { from: 'user', to: 'query', label: 'ask' },
    { from: 'query', to: 'model', label: 'embed' },
    { from: 'model', to: 'qvec' },
    { from: 'qvec', to: 'db', label: 'search' },
    { from: 'db', to: 'topk', label: 'retrieve', rag: 'R' },
    { from: 'topk', to: 'prompt', label: 'augment', rag: 'A' },
    { from: 'prompt', to: 'llm', label: 'generate', rag: 'G' },
    { from: 'llm', to: 'answer' },
    { from: 'query', to: 'prompt', label: '+ question', under: true },
  ];

  return { SOURCE, doc, chunks, setArticle, useExcerpts, split, config, defaultQuery, examples, entities, edges, io, inspect, promptMessages };
})();
