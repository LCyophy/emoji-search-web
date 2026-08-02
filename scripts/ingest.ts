import type { RawEmoji } from "../src/types.ts";

type AnyRecord = Record<string, unknown>;

function asText(value: unknown): string | undefined {
  if (value === undefined || value === null) return undefined;
  if (Array.isArray(value)) return value.map(String).join("/");
  return String(value);
}

function first(record: AnyRecord, keys: string[]): unknown {
  for (const key of keys) if (record[key] !== undefined && record[key] !== null) return record[key];
  return undefined;
}

export function extractArray(payload: unknown): AnyRecord[] {
  if (Array.isArray(payload)) return payload as AnyRecord[];
  if (!payload || typeof payload !== "object") throw new Error("输入 JSON 必须是数组或对象");
  const root = payload as AnyRecord;
  for (const key of ["data", "items", "assets", "memes", "results"]) {
    if (Array.isArray(root[key])) return root[key] as AnyRecord[];
  }
  throw new Error("未找到 data/items/assets/memes/results 数组");
}

export function mapInputRecord(
  source: AnyRecord,
  defaults: { collection: string; sourceRepository: string },
): RawEmoji {
  const filename = first(source, ["original_filename", "filename", "name", "title"]);
  const path = first(source, ["original_path", "path", "url", "image_url", "raw_url"]);
  const category = first(source, ["category_path", "category", "folder"]);
  return {
    ...source,
    id: first(source, ["id", "asset_id", "image_id"]) as string | number | undefined,
    original_filename: asText(filename),
    original_path: asText(path),
    original_paths: Array.isArray(source.original_paths) ? source.original_paths.map(String) : undefined,
    category_path: Array.isArray(category) ? category.map(String).join("/") : asText(category),
    ocr_text: asText(first(source, ["ocr_text", "ocr", "text"])),
    description: asText(first(source, ["description", "caption", "vision_description"])),
    emotion: first(source, ["emotion", "emotions"]) as string | string[] | undefined,
    objects: source.objects as string | string[] | undefined,
    tags: first(source, ["tags", "labels"]) as string | string[] | undefined,
    collection: asText(first(source, ["collection", "source"])) ?? defaults.collection,
    source_repository: asText(first(source, ["source_repository", "repository"])) ?? defaults.sourceRepository,
    image_url: asText(first(source, ["image_url", "url", "raw_url", "original_path", "path"])),
  };
}

export function ingestPayload(
  payload: unknown,
  defaults: { collection: string; sourceRepository: string },
): RawEmoji[] {
  return extractArray(payload).map((record) => mapInputRecord(record, defaults));
}
