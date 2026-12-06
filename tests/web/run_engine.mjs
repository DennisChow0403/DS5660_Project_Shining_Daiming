// Runs web/engine.js on the cases written by scripts/web_parity.py, with ONNX Runtime for Node.
//   node tests/web/run_engine.mjs <cases.json> <results.json>
import { readFileSync, writeFileSync } from "node:fs";
import * as ort from "onnxruntime-node";
import { Coach } from "../../web/engine.js";

const [casesPath, outPath] = process.argv.slice(2);
const spec = JSON.parse(readFileSync(casesPath, "utf8"));

async function model({ onnx, tokens, stride }) {
  const session = await ort.InferenceSession.create(onnx);
  const infer = async (features, frames) => {
    const out = await session.run({
      features: new ort.Tensor("float32", features, [1, frames, features.length / frames]),
      lengths: new ort.Tensor("int64", BigInt64Array.of(BigInt(frames)), [1]),
    });
    return { data: out.log_probs.data, steps: out.log_probs.dims[1], vocab: out.log_probs.dims[2] };
  };
  return { tokens, stride, infer };
}

const coach = new Coach({
  model: await model(spec.model),
  calibration: spec.calibration,
  preview: spec.preview ? await model(spec.preview) : null,
});
const results = [];
for (const c of spec.cases) {
  try {
    if (c.kind === "frames") results.push(await coach.scoreFrames(c.target, c.frames));
    else if (c.kind === "sample") results.push(await coach.scoreSample(spec.samples[c.sample], c.target, c.sample));
    else results.push(await coach.previewText(c.frames));
  } catch (e) {
    results.push({ error: e.message });
  }
}
writeFileSync(outPath, JSON.stringify(results));
