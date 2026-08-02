#!/usr/bin/env node
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { decodeHnsw, decodeVectors } from "../src/binary.ts";
import { exactSearch } from "../src/exact.ts";
import { searchHnsw } from "../src/hnsw.ts";
import { createEmbedder } from "./embed.ts";

const searchDir = resolve(process.argv[2] ?? "artifacts/chinesebqb/search");
const queries = ["社畜", "上班", "工作", "下班", "放假", "又要去公司卖命了", "今天不想搬砖", "工位上灵魂出窍", "牛马的一天"];
const efValues = [200, 400, 800, 1600, 3200];
const arrayBuffer = async (name: string) => {
  const bytes = await readFile(resolve(searchDir, name));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
};
const { dimension, vectors } = decodeVectors(await arrayBuffer("vectors.bin"));
const graph = decodeHnsw(await arrayBuffer("hnsw.bin"));
const embed = await createEmbedder("transformers");

const aggregate = new Map<number, { recall: number[]; ms: number[] }>();
for (const query of queries) {
  const vector = await embed(query);
  const exact = exactSearch(vector, vectors, dimension, 200);
  const truth = new Set(exact.map((hit) => hit.vectorIndex));
  const row = [];
  for (const ef of efValues) {
    const started = performance.now();
    const hits = searchHnsw(vector, graph, vectors, 200, ef);
    const elapsed = performance.now() - started;
    const recall = hits.filter((hit) => truth.has(hit.vectorIndex)).length / 200;
    const values = aggregate.get(ef) ?? { recall: [], ms: [] };
    values.recall.push(recall); values.ms.push(elapsed); aggregate.set(ef, values);
    row.push(`ef=${ef} ${(recall * 100).toFixed(1)}%/${elapsed.toFixed(1)}ms`);
  }
  console.log(`${query}: ${row.join(" | ")}`);
}
console.log("\n平均：");
for (const ef of efValues) {
  const values = aggregate.get(ef)!;
  const mean = (items: number[]) => items.reduce((a, b) => a + b, 0) / items.length;
  console.log(`ef=${ef}: Recall@200 ${(mean(values.recall) * 100).toFixed(1)}%, ${mean(values.ms).toFixed(1)}ms`);
}
