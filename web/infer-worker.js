// The recognizers of the static site, run by ONNX Runtime Web in a worker so that inference never
// blocks hand tracking on the page. Used only without a server (see browserBackend in app.js).
//   {op: "load", id, name, url}                  -> {id}
//   {op: "run", id, name, features, frames}      -> {id, data: Float32Array [steps * vocab], steps, vocab}
// Messages run one at a time, in order.
const ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
// Loaded inside the handler: onmessage must be set before the first message arrives.
const ortReady = import(`${ORT}ort.wasm.min.mjs`).then((ort) => {
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = 1;  // threads need cross-origin isolation, which static hosts like GitHub Pages lack
  return ort;
});
const sessions = new Map();

async function handle(msg) {
  const ort = await ortReady;
  if (msg.op === "load") {
    sessions.set(msg.name, await ort.InferenceSession.create(msg.url, { executionProviders: ["wasm"] }));
    return {};
  }
  const session = sessions.get(msg.name);
  if (!session) throw new Error(`model ${msg.name} is not loaded`);
  const out = await session.run({
    features: new ort.Tensor("float32", msg.features, [1, msg.frames, msg.features.length / msg.frames]),
    lengths: new ort.Tensor("int64", BigInt64Array.of(BigInt(msg.frames)), [1]),
  });
  const data = Float32Array.from(out.log_probs.data);
  return { data, steps: out.log_probs.dims[1], vocab: out.log_probs.dims[2], transfer: [data.buffer] };
}

let queue = Promise.resolve();
self.onmessage = ({ data: msg }) => {
  queue = queue.then(async () => {
    try {
      const { transfer = [], ...result } = await handle(msg);
      self.postMessage({ id: msg.id, ...result }, transfer);
    } catch (e) {
      self.postMessage({ id: msg.id, error: String(e?.message ?? e) });
    }
  });
};
