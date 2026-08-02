import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";

type QueryRow = Record<string, unknown> & { query: string };

function arg(name: string, fallback: string): string {
  const index = process.argv.indexOf(`--${name}`);
  return resolve(index >= 0 && process.argv[index + 1] ? process.argv[index + 1] : fallback);
}

const generatedPath = arg("generated", "artifacts/distillation-v6/generated-queries.json");
const curatedPath = arg("curated", "artifacts/distillation/curated-positive-queries.json");
const previousPath = process.argv.includes("--previous") ? arg("previous", "") : "";
const outputPath = arg("output", "artifacts/distillation-v6/train-queries.json");
const reportPath = arg("report", "artifacts/distillation-v6/query-merge-report.json");

const generated = JSON.parse(await readFile(generatedPath, "utf8")) as { queries: QueryRow[]; query_fingerprint?: string };
const curated = JSON.parse(await readFile(curatedPath, "utf8")) as { queries: QueryRow[]; query_fingerprint?: string };
const previous = previousPath ? JSON.parse(await readFile(previousPath, "utf8")) as { queries: QueryRow[]; query_fingerprint?: string } : { queries: [] };
const rows: QueryRow[] = [];
const seen = new Set<string>();
let duplicateCount = 0;
for (const row of [...generated.queries, ...previous.queries, ...curated.queries]) {
  const key = [row.query.trim().toLowerCase(), String(row.bucket ?? ""), String(row.known_positive_image_id ?? "")].join("\\u001f");
  if (!key || seen.has(key)) {
    duplicateCount += 1;
    continue;
  }
  seen.add(key);
  rows.push(row);
}
const fingerprint = createHash("sha256").update(JSON.stringify(rows)).digest("hex");
const payload = {
  schema_version: 1,
  seed: 20260803,
  query_fingerprint: fingerprint,
  generated_query_fingerprint: generated.query_fingerprint ?? "",
  curated_query_fingerprint: curated.query_fingerprint ?? "",
  queries: rows,
};
await mkdir(resolve(outputPath, ".."), { recursive: true });
await writeFile(outputPath, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
const report = {
  schema_version: 1,
  query_fingerprint: fingerprint,
  generated_count: generated.queries.length,
  curated_count: curated.queries.length,
  previous_count: previous.queries.length,
  duplicate_count: duplicateCount,
  total_count: rows.length,
  bucket_counts: Object.fromEntries([...new Set(rows.map((row) => String(row.bucket)))].map((bucket) => [bucket, rows.filter((row) => row.bucket === bucket).length])),
};
await writeFile(reportPath, `${JSON.stringify(report, null, 2)}\n`, "utf8");
console.log(JSON.stringify(report, null, 2));
