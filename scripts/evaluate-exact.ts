#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { decodeKeywordIndex, decodeVectorMap, decodeVectors } from "../src/binary.ts";
import { exactSearch } from "../src/exact.ts";
import { searchKeywords } from "../src/keyword.ts";
import { aggregateSemantic, rankImages } from "../src/ranking.ts";
import { SEARCH_CONFIG } from "../src/config.ts";
import type { PublicEmoji } from "../src/types.ts";
import { createEmbedder } from "./embed.ts";

const searchDir = resolve(process.argv[2] ?? "artifacts/chinesebqb/search");
const inputReport = resolve(process.argv[3] ?? "artifacts/chinesebqb/evaluation.json");
const outputReport = resolve(process.argv[4] ?? "artifacts/chinesebqb/evaluation-exact.json");
const arrayBuffer = async (name: string) => {
  const bytes = await readFile(resolve(searchDir, name));
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
};
const images = JSON.parse(await readFile(resolve(searchDir, "index.json"), "utf8")) as PublicEmoji[];
const keyword = decodeKeywordIndex(await arrayBuffer("keyword-index.bin"));
const { dimension, vectors } = decodeVectors(await arrayBuffer("vectors.bin"));
const map = decodeVectorMap(await arrayBuffer("vector-map.bin"));
const queryReport = JSON.parse(await readFile(inputReport, "utf8")) as { queries: { query: string }[] };
const embed = await createEmbedder("transformers");
const output = [];
for (const { query } of queryReport.queries) {
  const hits = exactSearch(await embed(query), vectors, dimension, SEARCH_CONFIG.semanticVectorTopK);
  const ranked = rankImages(query, images, searchKeywords(query, keyword), aggregateSemantic(hits, map), "hybrid");
  const results = ranked.slice(0, 10).map((hit, index) => ({
    rank: index + 1,
    id: hit.image.id,
    score: Number(hit.score.toFixed(4)),
    semantic_score: Number(hit.semanticScore.toFixed(4)),
    lexical_score: Number(hit.lexicalScore.toFixed(4)),
    reasons: hit.reasons,
    ocr: hit.image.ocr_text_clean,
    filename: hit.image.filename_text_clean,
    vision: hit.image.vision_text_clean,
    output_path: hit.image.output_path,
  }));
  output.push({ query, results });
  console.log(`${query}: ${results.slice(0, 3).map((x) => x.ocr || x.filename).join(" | ")}`);
}
await writeFile(outputReport, JSON.stringify({ queries: output }, null, 2));
