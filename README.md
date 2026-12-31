# Transformer Visualizer

Type a sentence and follow it through a tiny transformer, one step at a time.

## The 8 steps

1. **Tokenizer → token IDs → embedding table** — real GPT-4 tokenizer (`cl100k_base`); the same token always starts with the same vector.
2. **Positional encoding (RoPE)** — rotation dials per position, and a *dog bites man* vs *man bites dog* demo.
3. **Attention** — clickable attention matrix with a causal-mask toggle; q · k → softmax → weighted mix of V.
4. **KV cache** — step through generation and watch K/V rows being reused instead of recomputed.
5. **Feed-forward** — hand-made, readable detectors (`desk + lamp?`) with sliders.
6. **Residual connections** — add vs replace, and what a smart-home assistant's `control_device(...)` command loses.
7. **Generation** — autoregressive loop; greedy decoding gets stuck repeating itself.
8. **Sampling and temperature** — live softmax with a temperature slider and a 100-roll histogram.

It's a toy: vectors have 8 numbers, and the attention weights are seeded at random rather than trained.
The mechanics are real; the specific patterns are not.

## Tech stack

- **Vite** + vanilla JS
- **js-tiktoken** for real tokenization
- **Vercel** for hosting and analytics

## Local development

```bash
npm install
npm run dev
```

## Deployment

Connected to Vercel: pushing to `main` deploys automatically.
