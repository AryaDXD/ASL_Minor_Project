import fs from 'node:fs';
import path from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-web';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, '..');
const modelsDir = path.resolve(frontendDir, 'public/models');
const wasmDir = path.resolve(frontendDir, 'public/wasm');

function percentile(sorted, p) {
  if (sorted.length === 0) return 0;
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  const frac = idx - lo;
  return sorted[lo] * (1 - frac) + sorted[hi] * frac;
}

async function benchmarkModel(name, filename, dims, warmup = 30, iterations = 200) {
  const modelPath = path.join(modelsDir, filename);
  const stat = fs.statSync(modelPath);
  const modelBytes = fs.readFileSync(modelPath);

  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });

  const numel = dims.reduce((a, b) => a * b, 1);
  const data = new Float32Array(numel);
  for (let i = 0; i < numel; i++) {
    data[i] = ((i % 17) - 8) * 0.05;
  }
  const inputTensor = new ort.Tensor('float32', data, dims);
  const feeds = { input: inputTensor };

  for (let i = 0; i < warmup; i++) {
    await session.run(feeds);
  }

  const times = [];
  for (let i = 0; i < iterations; i++) {
    const t0 = performance.now();
    await session.run(feeds);
    const t1 = performance.now();
    times.push(t1 - t0);
  }

  await session.release();

  const sorted = [...times].sort((a, b) => a - b);
  const meanMs = times.reduce((a, b) => a + b, 0) / times.length;
  const p50 = percentile(sorted, 50);
  const p95 = percentile(sorted, 95);
  const p99 = percentile(sorted, 99);

  return {
    model: name,
    file: filename,
    artifact_bytes: stat.size,
    input_shape: dims,
    warmup,
    iterations,
    p50_ms: Number(p50.toFixed(4)),
    p95_ms: Number(p95.toFixed(4)),
    p99_ms: Number(p99.toFixed(4)),
    mean_ms: Number(meanMs.toFixed(4)),
    fps_equivalent: Number((meanMs > 0 ? 1000 / meanMs : 0).toFixed(2)),
  };
}

async function main() {
  const args = process.argv.slice(2);
  let warmup = 30;
  let iterations = 200;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--warmup' && args[i + 1]) {
      warmup = Number.parseInt(args[++i], 10);
    } else if (args[i] === '--iterations' && args[i + 1]) {
      iterations = Number.parseInt(args[++i], 10);
    }
  }

  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.wasmPaths = wasmDir + path.sep;

  const pkgJson = JSON.parse(fs.readFileSync(path.join(frontendDir, 'package.json'), 'utf-8'));
  const ortWebVersion = pkgJson.dependencies?.['onnxruntime-web'] ?? 'unknown';

  const models = [
    await benchmarkModel('alphabet_mlp', 'alphabet_mlp.onnx', [1, 128], warmup, iterations),
    await benchmarkModel('dynamic_jz', 'dynamic_jz.onnx', [1, 24, 140], warmup, iterations),
    await benchmarkModel('wlasl100_classifier', 'wlasl100_classifier.onnx', [1, 32, 140], warmup, iterations),
  ];

  const payload = {
    runtime: 'onnxruntime-web-wasm',
    onnxruntime_web_version: ortWebVersion,
    node_version: process.version,
    wasm_config: {
      numThreads: ort.env.wasm.numThreads,
      simd: ort.env.wasm.simd,
    },
    models,
  };

  process.stdout.write(JSON.stringify(payload, null, 2) + '\n');
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
