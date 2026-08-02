import { createHash } from "node:crypto";
import { readFile, writeFile, mkdir } from "node:fs/promises";
import path from "node:path";

type VectorField = "ocr" | "filename" | "vision";

interface CuratedPositiveGroup {
  id: string;
  domain: "work" | "collaboration" | "chat";
  scenario: string;
  intent: string;
  bucket: "general" | "positive" | "negative" | "contrast";
  priority: "high" | "medium";
  queries: string[];
  positive: {
    image_id: string;
    field: VectorField;
    text: string;
  };
  rationale: string;
}

interface CuratedDataset {
  schema_version: number;
  version: string;
  purpose: string;
  policy: string[];
  groups: CuratedPositiveGroup[];
}

interface IndexedImage {
  id: string;
  collection?: string;
  ocr_text_clean?: string;
  filename_text_clean?: string;
  vision_text_clean?: string;
}

const FIELD_KEY: Record<VectorField, keyof IndexedImage> = {
  ocr: "ocr_text_clean",
  filename: "filename_text_clean",
  vision: "vision_text_clean",
};

function argument(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  return index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback;
}

function normalizeQuery(value: string): string {
  return value.trim().replace(/\s+/g, " ").toLowerCase();
}

function collectHoldoutQueries(payload: unknown): string[] {
  if (!payload || typeof payload !== "object") return [];
  const data = payload as Record<string, unknown>;
  if (Array.isArray(data.items)) {
    return data.items.flatMap((item) => {
      const query = (item as Record<string, unknown>)?.query;
      return typeof query === "string" ? [query] : [];
    });
  }
  if (data.splits && typeof data.splits === "object") {
    const splits = data.splits as Record<string, unknown>;
    return ["validation", "test"].flatMap((split) => {
      const rows = splits[split];
      return Array.isArray(rows)
        ? rows.flatMap((item) => {
            const query = (item as Record<string, unknown>)?.query;
            return typeof query === "string" ? [query] : [];
          })
        : [];
    });
  }
  return [];
}

export function validateAndExpand(
  dataset: CuratedDataset,
  images: IndexedImage[],
  holdoutQueries: string[],
) {
  const errors: string[] = [];
  const imageById = new Map(images.map((image) => [image.id, image]));
  const holdout = new Set(holdoutQueries.map(normalizeQuery));
  const groupIds = new Set<string>();
  const queryOwners = new Map<string, string>();
  const rows: Array<Record<string, unknown>> = [];
  const collections = new Map<string, number>();
  const domains = new Map<string, number>();
  const scenarios = new Map<string, number>();
  const buckets = new Map<string, number>();
  const holdoutOverlaps: string[] = [];

  for (const group of dataset.groups) {
    if (groupIds.has(group.id)) errors.push(`重复 group id：${group.id}`);
    groupIds.add(group.id);
    if (group.queries.length < 2) errors.push(`${group.id} 至少需要两个查询变体`);
    const image = imageById.get(group.positive.image_id);
    if (!image) {
      errors.push(`${group.id} 图片不存在：${group.positive.image_id}`);
      continue;
    }
    const actual = String(image[FIELD_KEY[group.positive.field]] ?? "");
    if (!actual) errors.push(`${group.id} 指定字段为空：${group.positive.field}`);
    if (actual !== group.positive.text) {
      errors.push(`${group.id} 正例文本与索引不一致：expected=${JSON.stringify(group.positive.text)} actual=${JSON.stringify(actual)}`);
    }
    collections.set(image.collection ?? "unknown", (collections.get(image.collection ?? "unknown") ?? 0) + 1);
    domains.set(group.domain, (domains.get(group.domain) ?? 0) + 1);
    scenarios.set(group.scenario, (scenarios.get(group.scenario) ?? 0) + 1);
    buckets.set(group.bucket, (buckets.get(group.bucket) ?? 0) + group.queries.length);

    for (const query of group.queries) {
      const normalized = normalizeQuery(query);
      if (normalized.length < 2 || normalized.length > 96) errors.push(`${group.id} 查询长度非法：${query}`);
      const owner = queryOwners.get(normalized);
      if (owner) errors.push(`重复查询：${query}（${owner} / ${group.id}）`);
      queryOwners.set(normalized, group.id);
      if (holdout.has(normalized)) holdoutOverlaps.push(query);
      rows.push({
        id: `curated-positive-${String(rows.length + 1).padStart(4, "0")}`,
        query,
        bucket: group.bucket,
        known_positive_image_id: group.positive.image_id,
        known_positive_text: group.positive.text,
        known_positive_field: group.positive.field,
        source: `curated-positive:${dataset.version}:${group.id}`,
        positive_confidence: "reviewed",
        split: "train",
        domain: group.domain,
        scenario: group.scenario,
        intent: group.intent,
        priority: group.priority,
      });
    }
  }

  if (holdoutOverlaps.length) errors.push(`与冻结验证/测试精确重合：${holdoutOverlaps.join("、")}`);
  const fingerprint = createHash("sha256").update(JSON.stringify(rows)).digest("hex");
  return {
    errors,
    output: {
      schema_version: 1,
      source_version: dataset.version,
      query_fingerprint: fingerprint,
      groups: dataset.groups.length,
      queries: rows,
    },
    report: {
      schema_version: 1,
      source_version: dataset.version,
      group_count: dataset.groups.length,
      query_count: rows.length,
      unique_query_count: queryOwners.size,
      image_count: new Set(dataset.groups.map((group) => group.positive.image_id)).size,
      field_counts: Object.fromEntries(
        ["ocr", "filename", "vision"].map((field) => [field, dataset.groups.filter((group) => group.positive.field === field).length]),
      ),
      domain_counts: Object.fromEntries([...domains].sort()),
      scenario_counts: Object.fromEntries([...scenarios].sort()),
      bucket_query_counts: Object.fromEntries([...buckets].sort()),
      collection_counts: Object.fromEntries([...collections].sort()),
      exact_holdout_overlap_count: holdoutOverlaps.length,
      query_fingerprint: fingerprint,
      errors,
    },
  };
}

async function main() {
  const datasetPath = path.resolve(argument("dataset", "evaluation/workplace-chat-curated-positives.json"));
  const indexPath = path.resolve(argument("index", "artifacts/distilled-final-search/index.json"));
  const outputPath = path.resolve(argument("output", "artifacts/distillation/curated-positive-queries.json"));
  const reportPath = path.resolve(argument("report", "artifacts/distillation-report/curated-positives-validation.json"));
  const holdoutPaths = argument(
    "holdouts",
    "evaluation/chat-workplace-selftest.json,evaluation/workplace-queries.json,evaluation/workplace-positive-queries.json",
  ).split(",").filter(Boolean).map((value) => path.resolve(value));
  const [dataset, images, ...holdoutPayloads] = await Promise.all([
    readFile(datasetPath, "utf8").then((value) => JSON.parse(value) as CuratedDataset),
    readFile(indexPath, "utf8").then((value) => JSON.parse(value) as IndexedImage[]),
    ...holdoutPaths.map((holdoutPath) => readFile(holdoutPath, "utf8").then(JSON.parse)),
  ]);
  const result = validateAndExpand(dataset, images, holdoutPayloads.flatMap(collectHoldoutQueries));
  await Promise.all([mkdir(path.dirname(outputPath), { recursive: true }), mkdir(path.dirname(reportPath), { recursive: true })]);
  await Promise.all([
    writeFile(outputPath, `${JSON.stringify(result.output, null, 2)}\n`, "utf8"),
    writeFile(reportPath, `${JSON.stringify(result.report, null, 2)}\n`, "utf8"),
  ]);
  console.log(JSON.stringify(result.report, null, 2));
  if (result.errors.length) process.exitCode = 1;
}

const entry = process.argv[1] ? path.resolve(process.argv[1]) : "";
if (entry && import.meta.url === new URL(`file:///${entry.replace(/\\/g, "/")}`).href) {
  await main();
}

