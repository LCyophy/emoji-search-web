#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { decodeHnsw, decodeKeywordIndex, decodeVectorMap, decodeVectors } from "../src/binary.ts";
import { SEARCH_CONFIG } from "../src/config.ts";
import { exactSearch } from "../src/exact.ts";
import { searchHnsw } from "../src/hnsw.ts";
import { searchKeywords } from "../src/keyword.ts";
import { aggregateSemantic, rankImages } from "../src/ranking.ts";
import type { PublicEmoji } from "../src/types.ts";
import { createEmbedder } from "./embed.ts";

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  return resolve(index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback);
}
async function buffer(path: string): Promise<ArrayBuffer> {
  const bytes = await readFile(path);
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}
async function loadQueries(paths: string[]): Promise<Record<string, string>[]> {
  const rows: Record<string, string>[] = [];
  for (const path of paths) {
    const payload = JSON.parse(await readFile(resolve(path), "utf8")) as { splits: Record<string, Record<string, string>[]> };
    for (const [split, items] of Object.entries(payload.splits)) rows.push(...items.map((item) => ({ ...item, split })));
  }
  return rows;
}
function direct(query: string, image: PublicEmoji): boolean {
  return [image.ocr_text_clean, image.filename_text_clean, image.vision_text_clean, image.category_text_clean]
    .some((value) => value.includes(query));
}

const searchDir = arg("search-dir", "artifacts/multi-repo/search");
const output = arg("output", "artifacts/multi-repo/evaluation.json");
const efIndex = process.argv.indexOf("--ef-search");
const efSearch = efIndex >= 0 ? Number(process.argv[efIndex + 1]) : SEARCH_CONFIG.hnsw.efSearch;
const rankExact = process.argv.includes("--rank-exact");
const queryIndex = process.argv.indexOf("--queries");
const queryPaths = queryIndex >= 0
  ? process.argv.slice(queryIndex + 1).filter((value) => !value.startsWith("--"))
  : ["evaluation/workplace-queries.json", "evaluation/workplace-positive-queries.json"];
const images = JSON.parse(await readFile(resolve(searchDir, "index.json"), "utf8")) as PublicEmoji[];
const keyword = decodeKeywordIndex(await buffer(resolve(searchDir, "keyword-index.bin")));
const { vectors, dimension } = decodeVectors(await buffer(resolve(searchDir, "vectors.bin")));
const map = decodeVectorMap(await buffer(resolve(searchDir, "vector-map.bin")));
const graph = decodeHnsw(await buffer(resolve(searchDir, "hnsw.bin")));
const queries = await loadQueries(queryPaths);
const embed = await createEmbedder("transformers");
const results = [];
for (const row of queries) {
  const embeddingStarted = performance.now();
  const queryVector = await embed(row.query);
  const embeddingMs = performance.now() - embeddingStarted;
  const exactStarted = performance.now();
  const exact = exactSearch(queryVector, vectors, dimension, SEARCH_CONFIG.semanticVectorTopK);
  const exactMs = performance.now() - exactStarted;
  const hnswStarted = performance.now();
  const approximate = searchHnsw(queryVector, graph, vectors, SEARCH_CONFIG.semanticVectorTopK, efSearch);
  const hnswMs = performance.now() - hnswStarted;
  const exactIds = new Set(exact.map((hit) => hit.vectorIndex));
  const recall = approximate.filter((hit) => exactIds.has(hit.vectorIndex)).length / exact.length;
  const ranked = rankImages(row.query, images, searchKeywords(row.query, keyword), aggregateSemantic(rankExact ? exact : approximate, map), "hybrid");
  results.push({
    ...row,
    corpus_direct_phrase_count: images.filter((image) => direct(row.query, image)).length,
    embedding_ms: Number(embeddingMs.toFixed(2)), exact_ms: Number(exactMs.toFixed(2)),
    hnsw_ms: Number(hnswMs.toFixed(2)), hnsw_recall_at_200: Number(recall.toFixed(4)),
    results: ranked.slice(0, 10).map((hit, index) => ({
      rank: index + 1, id: hit.image.id, collection: hit.image.collection,
      score: Number(hit.score.toFixed(4)), semantic_score: Number(hit.semanticScore.toFixed(4)),
      lexical_score: Number(hit.lexicalScore.toFixed(4)), reasons: hit.reasons,
      direct_phrase: direct(row.query, hit.image), ocr: hit.image.ocr_text_clean,
      filename: hit.image.filename_text_clean, vision: hit.image.vision_text_clean,
      image_url: hit.image.image_url,
    })),
  });
  const first = results.at(-1)!.results[0];
  console.log(`${row.query}: ${first?.collection ?? "-"} / ${first?.ocr || first?.vision || "-"}`);
}
await writeFile(output, JSON.stringify({ generated_at: new Date().toISOString(), image_count: images.length, vector_count: map.length, dimension, queries: results }, null, 2));
console.log(`评测完成：${output}`);
