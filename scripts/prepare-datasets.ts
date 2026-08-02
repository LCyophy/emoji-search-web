#!/usr/bin/env node
import { createReadStream } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { basename, dirname, extname, resolve } from "node:path";
import { createInterface } from "node:readline";

interface DatasetSpec {
  collection: string;
  source_repository: string;
  index_jsonl: string;
  image_root?: string;
  image_base_url: string;
  image_path_field?: "original_path" | "output_path";
}
interface DatasetConfig { schema_version: number; datasets: DatasetSpec[] }
type Raw = Record<string, unknown>;

function argument(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  return resolve(index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback);
}
function text(value: unknown): string { return value === undefined || value === null ? "" : String(value); }
function joinedUrl(base: string, path: string): string {
  return `${base.replace(/\/$/, "")}/${path.replace(/\\/g, "/").replace(/^\//, "")}`;
}
function richness(record: Raw): number {
  const understanding = (record.understanding ?? {}) as Raw;
  const originals = Array.isArray(record.original_paths) ? record.original_paths : [];
  return text(record.ocr_text).length * 2 + text(understanding.description).length * 2
    + originals.map(text).join(" ").length
    + (Array.isArray(understanding.tags) ? understanding.tags.length * 8 : 0);
}
async function records(spec: DatasetSpec): Promise<Raw[]> {
  const result: Raw[] = [];
  const reader = createInterface({ input: createReadStream(resolve(spec.index_jsonl), { encoding: "utf8" }), crlfDelay: Infinity });
  for await (const line of reader) {
    if (!line.trim()) continue;
    const raw = JSON.parse(line) as Raw;
    if (raw.status !== "ok") continue;
    const understanding = (raw.understanding ?? {}) as Raw;
    const originalPaths = Array.isArray(raw.original_paths) ? raw.original_paths.map(text) : [];
    const firstOriginal = originalPaths[0] ?? "";
    const filename = firstOriginal ? basename(firstOriginal, extname(firstOriginal)) : "";
    const category = firstOriginal ? dirname(firstOriginal).replace(/\\/g, "/").replace(/^\.$/, "") : "";
    result.push({
      ...raw,
      original_paths: originalPaths,
      original_path: firstOriginal,
      original_filename: filename,
      category_path: category,
      description: understanding.description,
      emotion: understanding.emotion,
      objects: understanding.objects,
      tags: understanding.tags,
      safety: understanding.safety,
      collection: spec.collection,
      source_repository: spec.source_repository,
      source_index_jsonl: spec.index_jsonl,
      image_source_root: spec.image_root ?? "",
      image_url: joinedUrl(spec.image_base_url, spec.image_path_field === "original_path" ? firstOriginal : text(raw.output_path)),
    });
  }
  return result;
}

const configPath = argument("config", "config/datasets.json");
const outputPath = argument("output", "artifacts/multi-repo/input.json");
const reportPath = argument("report", "artifacts/multi-repo/dataset-report.json");
const config = JSON.parse(await readFile(configPath, "utf8")) as DatasetConfig;
const bySha = new Map<string, Raw>();
const sourcesBySha = new Map<string, string[]>();
const sourceCounts: Record<string, number> = {};
let duplicateCount = 0;
for (const spec of config.datasets) {
  const input = await records(spec);
  sourceCounts[spec.collection] = input.length;
  for (const record of input) {
    const sha = text(record.sha256);
    const key = sha || `${spec.collection}:${text(record.id)}`;
    const sources = sourcesBySha.get(key) ?? [];
    if (!sources.includes(spec.collection)) sources.push(spec.collection);
    sourcesBySha.set(key, sources);
    const previous = bySha.get(key);
    if (!previous || richness(record) > richness(previous)) bySha.set(key, record);
    if (previous) duplicateCount += 1;
  }
}
const output = [...bySha.entries()].map(([key, record]) => ({ ...record, source_collections: sourcesBySha.get(key) }));
await mkdir(dirname(outputPath), { recursive: true });
await writeFile(outputPath, JSON.stringify(output), "utf8");
const report = { schema_version: 1, generated_at: new Date().toISOString(), config: configPath, source_counts: sourceCounts, output_count: output.length, duplicate_records_removed: duplicateCount };
await writeFile(reportPath, JSON.stringify(report, null, 2), "utf8");
console.log(JSON.stringify(report, null, 2));
