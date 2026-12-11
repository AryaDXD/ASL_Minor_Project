/// <reference types="vitest" />
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

function wasmStaticServer(): Plugin {
  const wasmDir = path.resolve(__dirname, 'public', 'wasm');
  return {
    name: 'wasm-static-server',
    configureServer(server) {
      server.middlewares.use((req, res, next) => {
        if (req.url && req.url.startsWith('/wasm/')) {
          let cleanPath: string;
          try {
            cleanPath = decodeURIComponent(req.url.split('?')[0]);
          } catch {
            res.statusCode = 400;
            res.end('Bad Request');
            return;
          }
          const relativePath = cleanPath.replace(/^\/wasm\/+/, '');
          const resolvedPath = path.resolve(wasmDir, relativePath);
          // Confine strictly to public/wasm directory and allow regular static files only
          if (!resolvedPath.startsWith(wasmDir + path.sep)) {
            res.statusCode = 403;
            res.end('Forbidden');
            return;
          }
          if (!fs.existsSync(resolvedPath) || !fs.statSync(resolvedPath).isFile()) {
            res.statusCode = 404;
            res.end('Not Found');
            return;
          }
          if (resolvedPath.endsWith('.wasm')) {
            res.setHeader('Content-Type', 'application/wasm');
          } else if (resolvedPath.endsWith('.mjs') || resolvedPath.endsWith('.js')) {
            res.setHeader('Content-Type', 'text/javascript');
          } else {
            res.statusCode = 403;
            res.end('Forbidden');
            return;
          }
          fs.createReadStream(resolvedPath).pipe(res);
          return;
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
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  test: {
    globals: true,
    environment: 'node',
  },
});
