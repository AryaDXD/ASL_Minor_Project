import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendDir = path.resolve(__dirname, '..');
const destDir = path.join(frontendDir, 'public', 'wasm');

fs.mkdirSync(destDir, { recursive: true });

const mediapipeWasmDir = path.join(
  frontendDir,
  'node_modules',
  '@mediapipe',
  'tasks-vision',
  'wasm',
);
if (fs.existsSync(mediapipeWasmDir)) {
  for (const file of fs.readdirSync(mediapipeWasmDir)) {
    fs.copyFileSync(path.join(mediapipeWasmDir, file), path.join(destDir, file));
  }
}

const ortDistDir = path.join(frontendDir, 'node_modules', 'onnxruntime-web', 'dist');
if (fs.existsSync(ortDistDir)) {
  for (const file of fs.readdirSync(ortDistDir)) {
    if (file.startsWith('ort-wasm') && (file.endsWith('.wasm') || file.endsWith('.mjs'))) {
      fs.copyFileSync(path.join(ortDistDir, file), path.join(destDir, file));
    }
  }
}
