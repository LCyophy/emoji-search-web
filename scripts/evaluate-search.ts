#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { decodeHnsw, decodeKeywordIndex, decodeVectorMap, decodeVectors } from "../src/binary.ts";
import { exactSearch } from "../src/exact.ts";
import { searchHnsw } from "../src/hnsw.ts";
import { searchKeywords } from "../src/keyword.ts";
import { aggregateSemantic, rankImages } from "../src/ranking.ts";
import { SEARCH_CONFIG } from "../src/config.ts";
import type { PublicEmoji, SearchHit } from "../src/types.ts";
import { createEmbedder } from "./embed.ts";

const searchDir = resolve(process.argv[2] ?? "artifacts/chinesebqb/search");
const reportPath = resolve(process.argv[3] ?? "artifacts/chinesebqb/evaluation.json");
const queries = [
  "社畜", "上班", "工作", "下班", "放假",
  "又要去公司卖命了", "今天不想搬砖", "什么时候才能回家",
  "周末终于可以躺平了", "想请一天假休息", "被老板压榨的一天",
  "工位上灵魂出窍", "假期结束不想回公司", "到点赶紧跑路", "牛马的一天",
];

const arrayBuffer = async (name: string) => {
  const bytes = await readFile(resolve(searchDir, name));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
};
const images = JSON.parse(await readFile(resolve(searchDir, "index.json"), "utf8")) as PublicEmoji[];
const keywordIndex = decodeKeywordIndex(await arrayBuffer("keyword-index.bin"));
const { dimension, vectors } = decodeVectors(await arrayBuffer("vectors.bin"));
const vectorMap = decodeVectorMap(await arrayBuffer("vector-map.bin"));
const hnsw = decodeHnsw(await arrayBuffer("hnsw.bin"));
const embed = await createEmbedder("transformers");

function directPhrase(query: string, image: PublicEmoji): boolean {
  return [image.ocr_text_clean, image.filename_text_clean, image.vision_text_clean, image.category_text_clean]
    .some((text) => text.includes(query));
}
function hitRecord(hit: SearchHit, rank: number) {
  return {
    rank,
    id: hit.image.id,
    raw_id: hit.image.id.split(":").at(-1),
    score: Number(hit.score.toFixed(4)),
    semantic_score: Number(hit.semanticScore.toFixed(4)),
    lexical_score: Number(hit.lexicalScore.toFixed(4)),
    reasons: hit.reasons,
    direct_phrase: false,
    ocr: hit.image.ocr_text_clean,
    filename: hit.image.filename_text_clean,
    vision: hit.image.vision_text_clean,
    category: hit.image.category_text_clean,
    output_path: hit.image.output_path,
    original_paths: hit.image.original_paths,
  };
}

const results = [];
for (const query of queries) {
  const queryStarted = performance.now();
  const queryVector = await embed(query);
  const embeddingMs = performance.now() - queryStarted;
  const exactStarted = performance.now();
  const exactHits = exactSearch(queryVector, vectors, dimension, SEARCH_CONFIG.semanticVectorTopK);
  const exactMs = performance.now() - exactStarted;
  const hnswStarted = performance.now();
  const hnswHits = searchHnsw(queryVector, hnsw, vectors, SEARCH_CONFIG.semanticVectorTopK, SEARCH_CONFIG.hnsw.efSearch);
  const hnswMs = performance.now() - hnswStarted;
  const exactSet = new Set(exactHits.map((hit) => hit.vectorIndex));
  const recall = hnswHits.filter((hit) => exactSet.has(hit.vectorIndex)).length / Math.max(1, exactHits.length);
  const lexical = searchKeywords(query, keywordIndex);
  const ranked = rankImages(query, images, lexical, aggregateSemantic(hnswHits, vectorMap), "hybrid");
  const rows = ranked.slice(0, 10).map((hit, index) => ({
    ...hitRecord(hit, index + 1),
    direct_phrase: directPhrase(query, hit.image),
  }));
  results.push({
    query,
    corpus_direct_phrase_count: images.filter((image) => directPhrase(query, image)).length,
    embedding_ms: Number(embeddingMs.toFixed(2)),
    exact_ms: Number(exactMs.toFixed(2)),
    hnsw_ms: Number(hnswMs.toFixed(2)),
    hnsw_recall_at_200: Number(recall.toFixed(4)),
    results: rows,
  });
  console.log(`${query}: HNSW ${hnswMs.toFixed(1)}ms / recall ${(recall * 100).toFixed(1)}% / #1 ${rows[0]?.ocr || rows[0]?.filename}`);
}

await writeFile(reportPath, JSON.stringify({
  generated_at: new Date().toISOString(),
  image_count: images.length,
  vector_count: vectorMap.length,
  dimension,
  queries: results,
}, null, 2));
console.log(`评测结果：${reportPath}`);
