import type { PublicEmoji, RawEmoji } from "./types";

const CONTROL = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\ufffd]/g;
const SPACE = /[\s\u00a0\u3000]+/g;
const HASH = /\b(?:[a-f0-9]{32,64}|[a-f0-9]{8}-[a-f0-9-]{27,})\b/gi;
const CAMERA = /\b(?:img|dsc|pxl)[_-]?\d{4,}\b/gi;
const EXTENSION = /\.(?:gif|jpe?g|png|webp|avif|bmp)$/i;
const MEANINGLESS = /^(?:image|img|photo|picture|未命名|下载|表情包?|emoji|pic)\d*$/i;
const TEMPLATE = /(?:这是一张表情包|图片中有一个角色|画面展示了|背景(?:是|中|里)[^，。；]*)/g;
const DIAGNOSTIC_KEYS = new Set([
  "ocr_boxes", "ocr_frames", "frame_ocr", "complexity", "metrics", "processing_time",
  "elapsed_ms", "duration_ms", "error", "errors", "error_stack", "stack", "traceback",
]);

export function cleanText(value: unknown): string {
  if (Array.isArray(value)) return value.map(cleanText).filter(Boolean).join(" ");
  if (value === null || value === undefined) return "";
  return String(value).normalize("NFKC").replace(CONTROL, "").replace(SPACE, " ").trim();
}

export function cleanOcr(value: unknown): string {
  const raw = Array.isArray(value) ? value.join("\n") : value === null || value === undefined ? "" : String(value);
  const seen = new Set<string>();
  return raw
    .split(/[\r\n|]+/)
    .map((line) => line.replace(CONTROL, "").replace(SPACE, " ").trim())
    .filter((line) => line && !seen.has(line) && Boolean(seen.add(line)))
    .join(" ");
}

export function cleanFilename(value: unknown): string {
  let text = cleanText(value).replace(EXTENSION, "").replace(HASH, " ").replace(CAMERA, " ");
  text = text.replace(/(^|[-_\s])(?:\d{4,}|[a-z]+)?\d{3,}(?=[-_\s]|$)/gi, "$1");
  text = text.replace(/([^\d\s])\d{3,}(?=[-_\s]|$)/gu, "$1");
  text = text.replace(/[【】[\](){}]+/g, " ").replace(/[_+\-—/\\]+/g, " ");
  text = cleanText(text);
  return !text || MEANINGLESS.test(text) || /^\d+$/.test(text) ? "" : text;
}

export function cleanVision(record: RawEmoji): string {
  const pieces = [
    cleanText(record.description).replace(TEMPLATE, ""),
    cleanText(record.emotion),
    cleanText(record.objects),
    cleanText(record.tags).replace(/\b表情包\b/g, ""),
  ];
  return [...new Set(pieces.map(cleanText).filter(Boolean))].join("，");
}

export function cleanCategory(value: unknown): string {
  return cleanText(value)
    .replace(/(^|[/\\])\d{2,}(?=[A-Za-z\u4e00-\u9fff])/g, "$1")
    .replace(/[_/\\]+/g, " ")
    .replace(/\bBQB\b/gi, " ")
    .replace(/[^\p{L}\p{N}\s\u{1F300}-\u{1FAFF}]+/gu, " ")
    .replace(SPACE, " ")
    .trim();
}

export function publicRawProjection(record: RawEmoji): RawEmoji {
  return Object.fromEntries(Object.entries(record).filter(([key]) => !DIAGNOSTIC_KEYS.has(key)));
}

export function derivePublicEmoji(record: RawEmoji, id: string): PublicEmoji {
  const projected = publicRawProjection(record);
  const original_filename = cleanText(record.original_filename);
  const ocr_text_clean = cleanOcr(record.ocr_text);
  const filename_text_clean = cleanFilename(record.original_filename);
  const vision_text_clean = cleanVision(record);
  const category_text_clean = cleanCategory(record.category_path);
  const lexical_text = [
    ocr_text_clean, filename_text_clean, vision_text_clean, category_text_clean, cleanText(record.collection),
  ].filter(Boolean).join(" ");
  return {
    ...projected,
    id,
    original_filename,
    original_path: cleanText(record.original_path),
    original_paths: Array.isArray(record.original_paths) ? record.original_paths.map(cleanText) : [],
    category_path: cleanText(record.category_path),
    ocr_text: cleanText(record.ocr_text),
    description: cleanText(record.description),
    emotion: Array.isArray(record.emotion) ? record.emotion.map(cleanText) : cleanText(record.emotion) ? [cleanText(record.emotion)] : [],
    objects: Array.isArray(record.objects) ? record.objects.map(cleanText) : cleanText(record.objects) ? [cleanText(record.objects)] : [],
    tags: Array.isArray(record.tags) ? record.tags.map(cleanText) : cleanText(record.tags) ? [cleanText(record.tags)] : [],
    collection: cleanText(record.collection),
    source_repository: cleanText(record.source_repository),
    image_url: cleanText(record.image_url || record.original_path),
    ocr_text_clean,
    filename_text_clean,
    vision_text_clean,
    category_text_clean,
    lexical_text,
    content_fingerprint: "",
  };
}
