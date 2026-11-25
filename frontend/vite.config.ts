/// <reference types="vitest" />
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function wasmStaticServer(): Plugin {
  return {
    name: 'wasm-static-server',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (req.url && req.url.startsWith('/wasm/')) {
          const cleanUrl = req.url.split('?')[0];
          const filePath = path.join(__dirname, 'public', cleanUrl);
          if (fs.existsSync(filePath)) {
            if (filePath.endsWith('.wasm')) {
              res.setHeader('Content-Type', 'application/wasm');
            } else if (filePath.endsWith('.mjs') || filePath.endsWith('.js')) {
              res.setHeader('Content-Type', 'text/javascript');
            }
            fs.createReadStream(filePath).pipe(res);
            return;
          }
        }
        next();
      });
    },
  };
}

export default defineConfig({
  plugins: [react(), wasmStaticServer()],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  test: {
    globals: true,
    environment: 'node',
  },
});
