/* =========================================================
   Small instruction-tuned LLM, running in a Web Worker
   so the page stays responsive while it generates.
   Messages in:  { type: 'load', libUrl, model, dtype }
                 { type: 'generate', id, messages, maxTokens }
   Messages out: progress · ready · error · token · done
   ========================================================= */
let lib = null;
let generator = null;
let stopper = null;
let latest = 0;
let queue = Promise.resolve();

async function hasWebGPU() {
  try { return !!(self.navigator.gpu && (await self.navigator.gpu.requestAdapter())); } catch { return false; }
}

// some GPUs/drivers return garbage from a model that is fine elsewhere → ask something with a known answer
async function selfTest() {
  const out = await generator(
    [{ role: 'user', content: 'What is the capital of France? Answer in one word.' }],
    { max_new_tokens: 8, do_sample: false },
  );
  const reply = out[0].generated_text.at(-1).content;
  return /paris/i.test(reply);
}

async function load({ libUrl, model, dtype }) {
  lib = await import(libUrl);
  stopper = new lib.InterruptableStoppingCriteria();

  // WebGPU is much faster; the CPU (WebAssembly) build is the fallback.
  // Both use the same 4-bit file, so falling back does not download it again.
  const devices = (await hasWebGPU()) ? ['webgpu', 'wasm'] : ['wasm'];
  let lastError = new Error('no device available');
  for (const device of devices) {
    const files = new Map();
    const progress_callback = (p) => {
      if (p.status !== 'progress' || !p.total) return;
      files.set(p.file, [p.loaded, p.total]);
      let loaded = 0, total = 0;
      files.forEach(([l, t]) => { loaded += l; total += t; });
      self.postMessage({ type: 'progress', pct: Math.floor((100 * loaded) / total) });
    };
    try {
      generator = await lib.pipeline('text-generation', model, { device, dtype, progress_callback });
      self.postMessage({ type: 'progress', pct: 100 });
      if (await selfTest()) {
        self.postMessage({ type: 'ready', device });
        return;
      }
      lastError = new Error(`unreadable output on ${device}`);
      console.warn(lastError.message, '— trying the next device');
      await generator.dispose();
      generator = null;
    } catch (err) {
      lastError = err;
    }
  }
  throw lastError;
}

function generate({ id, messages, maxTokens }) {
  latest = id;
  stopper.interrupt();                      // stop any answer that is still being written
  queue = queue.then(async () => {
    if (id !== latest) { self.postMessage({ type: 'done', id }); return; }
    stopper.reset();
    const streamer = new lib.TextStreamer(generator.tokenizer, {
      skip_prompt: true,
      skip_special_tokens: true,
      callback_function: (t) => self.postMessage({ type: 'token', id, t }),
    });
    try {
      await generator(messages, { max_new_tokens: maxTokens, do_sample: false, streamer, stopping_criteria: stopper });
    } catch (err) {
      self.postMessage({ type: 'token', id, t: ' [generation failed]' });
      console.error(err);
    }
    self.postMessage({ type: 'done', id });
  });
}

self.onmessage = async ({ data }) => {
  if (data.type === 'load') {
    try { await load(data); } catch (err) { self.postMessage({ type: 'error', message: String((err && err.message) || err) }); }
  } else if (data.type === 'generate') {
    generate(data);
  }
};
