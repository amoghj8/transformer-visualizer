import { defineConfig } from 'vite';

// The GPT-4 tokenizer vocabulary is ~1 MB, which is expected.
export default defineConfig({ build: { chunkSizeWarningLimit: 1500 } });
