#!/usr/bin/env node
import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { encodeHnsw, encodeKeywordIndex, encodeVectorMap, encodeVectors, decodeVectorMap, decodeVectors } from "../src/binary.ts";
import { MODEL_CONFIG, NORMALIZER_VERSION, SEARCH_CONFIG } from "../src/config.ts";
import { buildHnsw } from "../src/hnsw.ts";
import { buildKeywordIndex } from "../src/keyword.ts";
import { derivePublicEmoji } from "../src/normalize.ts";
import type { PublicEmoji, SearchManifest, VectorField, VectorMapEntry } from "../src/types.ts";
import { createEmbedder } from "./embed.ts";
import { ingestPayload } from "./ingest.ts";

interface Args {
  input: string;
  output: string;
  collection: string;
  sourceRepository: string;
  embedder: "transformers" | "fixture";
}

function parseArgs(argv: string[]): Args {
  const values = new Map<string, string>();
  for (let i = 0; i < argv.length; i += 1) if (argv[i].startsWith("--")) values.set(argv[i].slice(2), argv[++i]);
  if (!values.get("input")) throw new Error("缺少 --input <index.json>");
  return {
    input: resolve(values.get("input")!),
    output: resolve(values.get("output") ?? "public/search"),
    collection: values.get("collection") ?? "emoji",
    sourceRepository: values.get("source-repository") ?? "",
    embedder: values.get("embedder") === "fixture" ? "fixture" : "transformers",
  };
}

function sha(value: string | Uint8Array): string {
  return createHash("sha256").update(value).digest("hex");
}

function stableId(collection: string, rawId: unknown, index: number): string {
  const numeric = Number(rawId);
  if (Number.isSafeInteger(numeric) && numeric >= 0) return `${collection}:${String(numeric).padStart(12, "0")}`;
  return `${collection}:${String(index + 1).padStart(12, "0")}`;
}

function fingerprint(image: PublicEmoji, embedder: "transformers" | "fixture"): string {
  return sha([
    NORMALIZER_VERSION, MODEL_CONFIG.revision, embedder, image.ocr_text_clean,
    image.filename_text_clean, image.vision_text_clean, image.category_text_clean,
  ].join("\u001f"));
}

function exactArrayBuffer(bytes: Uint8Array): ArrayBuffer {
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) as ArrayBuffer;
}

async function previousVectors(output: string, embedder: "transformers" | "fixture"): Promise<Map<string, Float32Array>> {
  try {
    const previousManifest = JSON.parse(await readFile(resolve(output, "manifest.json"), "utf8")) as SearchManifest;
    if (previousManifest.embedder !== embedder || previousManifest.embedding_revision !== MODEL_CONFIG.revision) return new Map();
    const previousImages = JSON.parse(await readFile(resolve(output, "index.json"), "utf8")) as PublicEmoji[];
    const decoded = decodeVectors(exactArrayBuffer(await readFile(resolve(output, "vectors.bin"))));
    const map = decodeVectorMap(exactArrayBuffer(await readFile(resolve(output, "vector-map.bin"))));
    const result = new Map<string, Float32Array>();
    map.forEach((entry, vectorIndex) => {
      const image = previousImages[entry.imageIndex];
      if (!image) return;
      result.set(`${image.id}:${image.content_fingerprint}:${entry.field}`,
        decoded.vectors.slice(vectorIndex * decoded.dimension, (vectorIndex + 1) * decoded.dimension));
    });
    return result;
  } catch {
    return new Map();
  }
}

async function writeArtifact(output: string, name: string, data: Uint8Array | string): Promise<{ bytes: number; sha256: string }> {
  const bytes = typeof data === "string" ? new TextEncoder().encode(data) : data;
  await writeFile(resolve(output, name), bytes);
  return { bytes: bytes.byteLength, sha256: sha(bytes) };
}

export async function build(args: Args): Promise<SearchManifest> {
  const payload = JSON.parse(await readFile(args.input, "utf8")) as unknown;
  const raw = ingestPayload(payload, { collection: args.collection, sourceRepository: args.sourceRepository });
  const images = raw.map((record, index) => {
    const collection = String(record.collection || args.collection).replace(/[^\w-]+/g, "-").toLowerCase();
    const image = derivePublicEmoji(record, stableId(collection, record.id, index));
    image.content_fingerprint = fingerprint(image, args.embedder);
    return image;
  });
  const filenameFrequency = new Map<string, number>();
  for (const image of images) {
    if (image.filename_text_clean) filenameFrequency.set(image.filename_text_clean, (filenameFrequency.get(image.filename_text_clean) ?? 0) + 1);
  }
  const oldVectors = await previousVectors(args.output, args.embedder);
  const embed = await createEmbedder(args.embedder);
  const vectorRows: Float32Array[] = [];
  const vectorMap: VectorMapEntry[] = [];
  let reused = 0;
  for (let imageIndex = 0; imageIndex < images.length; imageIndex += 1) {
    const image = images[imageIndex];
    const fields: [VectorField, string][] = [
      ["ocr", image.ocr_text_clean],
      ["filename", (filenameFrequency.get(image.filename_text_clean) ?? 0) <= SEARCH_CONFIG.maxFilenameVectorFrequency ? image.filename_text_clean : ""],
      ["vision", image.vision_text_clean],
    ];
    for (const [field, text] of fields) {
      if (!text) continue;
      const key = `${image.id}:${image.content_fingerprint}:${field}`;
      const previous = oldVectors.get(key);
      const vector = previous?.length === MODEL_CONFIG.dimension ? previous : await embed(text);
      if (previous) reused += 1;
      if (vector.length !== MODEL_CONFIG.dimension) throw new Error(`${image.id}/${field} 向量维度 ${vector.length} 错误`);
      vectorRows.push(vector);
      vectorMap.push({ imageIndex, field });
    }
  }
  const vectors = new Float32Array(vectorRows.length * MODEL_CONFIG.dimension);
  vectorRows.forEach((row, index) => vectors.set(row, index * MODEL_CONFIG.dimension));
  const graph = buildHnsw(vectors, MODEL_CONFIG.dimension, SEARCH_CONFIG.hnsw);
  await mkdir(args.output, { recursive: true });
  const indexJson = JSON.stringify(images, null, 2);
  const artifacts: Record<string, { bytes: number; sha256: string }> = {};
  artifacts["index.json"] = await writeArtifact(args.output, "index.json", indexJson);
  artifacts["keyword-index.bin"] = await writeArtifact(args.output, "keyword-index.bin", encodeKeywordIndex(buildKeywordIndex(images)));
  artifacts["vectors.bin"] = await writeArtifact(args.output, "vectors.bin", encodeVectors(vectors, MODEL_CONFIG.dimension));
  artifacts["vector-map.bin"] = await writeArtifact(args.output, "vector-map.bin", encodeVectorMap(vectorMap));
  artifacts["hnsw.bin"] = await writeArtifact(args.output, "hnsw.bin", encodeHnsw(graph));
  const vectorPolicy = JSON.stringify({ maxFilenameVectorFrequency: SEARCH_CONFIG.maxFilenameVectorFrequency });
  const vectorSelection = vectorMap.map((entry) => `${entry.imageIndex}:${entry.field}`).join("|");
  const dataVersion = sha(images.map((image) => image.content_fingerprint).join("") + args.embedder + vectorPolicy + vectorSelection).slice(0, 20);
  const manifest: SearchManifest = {
    schema_version: 1,
    data_version: dataVersion,
    built_at: new Date().toISOString(),
    embedding_model: MODEL_CONFIG.repository,
    embedding_revision: MODEL_CONFIG.revision,
    embedding_model_dtype: MODEL_CONFIG.dtype,
    embedding_dimension: MODEL_CONFIG.dimension,
    embedding_dtype: "float32",
    pooling: MODEL_CONFIG.pooling,
    normalized: MODEL_CONFIG.normalize,
    query_prefix: MODEL_CONFIG.queryPrefix,
    max_length: MODEL_CONFIG.maxLength,
    normalizer_version: NORMALIZER_VERSION,
    image_count: images.length,
    vector_count: vectorMap.length,
    embedder: args.embedder,
    files: artifacts,
  };
  await writeFile(resolve(args.output, "manifest.json"), `${JSON.stringify(manifest, null, 2)}\n`);
  console.log(`索引完成：${images.length} 张图片，${vectorMap.length} 个向量，复用 ${reused} 个。`);
  return manifest;
}

const invoked = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invoked) build(parseArgs(process.argv.slice(2))).catch((error) => {
  console.error(error instanceof Error ? error.stack : error);
  process.exitCode = 1;
});
