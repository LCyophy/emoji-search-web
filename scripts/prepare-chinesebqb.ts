#!/usr/bin/env node
import { createReadStream, createWriteStream } from "node:fs";
import { mkdir } from "node:fs/promises";
import { basename, dirname, extname, resolve } from "node:path";
import { createInterface } from "node:readline";

const input = resolve(process.argv[2] ?? "E:/emoji/processed-repositories/ChineseBQB/index.jsonl");
const output = resolve(process.argv[3] ?? "artifacts/chinesebqb/input.json");
await mkdir(dirname(output), { recursive: true });

const writer = createWriteStream(output, { encoding: "utf8" });
writer.write("[\n");
let count = 0;
const reader = createInterface({ input: createReadStream(input, { encoding: "utf8" }), crlfDelay: Infinity });

for await (const line of reader) {
  if (!line.trim()) continue;
  const raw = JSON.parse(line) as Record<string, unknown>;
  const understanding = (raw.understanding ?? {}) as Record<string, unknown>;
  const originalPaths = Array.isArray(raw.original_paths) ? raw.original_paths.map(String) : [];
  const firstOriginal = originalPaths[0] ?? "";
  const filename = firstOriginal ? basename(firstOriginal, extname(firstOriginal)) : "";
  const category = firstOriginal ? dirname(firstOriginal).replace(/\\/g, "/") : "";
  const record = {
    id: raw.id,
    sha256: raw.sha256,
    output_path: raw.output_path,
    source_format: raw.source_format,
    output_format: raw.output_format,
    width: raw.width,
    height: raw.height,
    output_width: raw.output_width,
    output_height: raw.output_height,
    source_bytes: raw.source_bytes,
    output_bytes: raw.output_bytes,
    status: raw.status,
    original_paths: originalPaths,
    original_path: firstOriginal,
    original_filename: filename,
    category_path: category,
    ocr_text: raw.ocr_text,
    description: understanding.description,
    emotion: understanding.emotion,
    objects: understanding.objects,
    tags: understanding.tags,
    safety: understanding.safety,
    collection: "ChineseBQB",
    source_repository: "zhaoolee/ChineseBQB",
    image_url: raw.output_path,
  };
  writer.write(`${count ? ",\n" : ""}${JSON.stringify(record)}`);
  count += 1;
}
writer.end("\n]\n");
await new Promise<void>((resolveDone, reject) => {
  writer.on("finish", resolveDone);
  writer.on("error", reject);
});
console.log(`已转换 ${count} 条：${output}`);
