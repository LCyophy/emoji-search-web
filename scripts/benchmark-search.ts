import { performance } from "node:perf_hooks";
import { exactSearch, normalizeVector } from "../src/exact";

function numberArg(name: string, fallback: number): number {
  const index = process.argv.indexOf(`--${name}`);
  const value = index >= 0 ? Number(process.argv[index + 1]) : fallback;
  if (!Number.isFinite(value) || value <= 0) throw new Error(`--${name} 必须是正数`);
  return Math.floor(value);
}

function pseudoRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => ((state = (state * 1664525 + 1013904223) >>> 0) / 0x100000000);
}

const vectorCount = numberArg("vectors", 20_000);
const dimension = numberArg("dimension", 512);
const topK = Math.min(vectorCount, numberArg("top-k", 200));
const runs = numberArg("runs", 12);
const random = pseudoRandom(20260801);
const vectors = new Float32Array(vectorCount * dimension);

for (let row = 0; row < vectorCount; row += 1) {
  let norm = 0;
  const offset = row * dimension;
  for (let col = 0; col < dimension; col += 1) {
    const value = random() * 2 - 1;
    vectors[offset + col] = value;
    norm += value * value;
  }
  const scale = 1 / (Math.sqrt(norm) || 1);
  for (let col = 0; col < dimension; col += 1) vectors[offset + col] *= scale;
}

const query = normalizeVector(Float32Array.from({ length: dimension }, () => random() * 2 - 1));
for (let i = 0; i < 3; i += 1) exactSearch(query, vectors, dimension, topK);

const samples: number[] = [];
for (let i = 0; i < runs; i += 1) {
  const started = performance.now();
  exactSearch(query, vectors, dimension, topK);
  samples.push(performance.now() - started);
}
samples.sort((a, b) => a - b);
const percentile = (p: number) => samples[Math.min(samples.length - 1, Math.floor(samples.length * p))];
const mean = samples.reduce((sum, value) => sum + value, 0) / samples.length;

console.log(JSON.stringify({
  backend: "typed-array-exact",
  vectorCount,
  dimension,
  topK,
  runs,
  vectorBytes: vectors.byteLength,
  meanMs: Number(mean.toFixed(2)),
  p50Ms: Number(percentile(0.5).toFixed(2)),
  p95Ms: Number(percentile(0.95).toFixed(2)),
  minMs: Number(samples[0].toFixed(2)),
  maxMs: Number(samples.at(-1)!.toFixed(2)),
}, null, 2));
