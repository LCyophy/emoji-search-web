export const MODEL_CONFIG = {
  repository: "emoji-search/bge-small-zh-v1.5-workplace-distilled",
  revision: "673d377cee241ba3d7976bbadf259887ccd03da5",
  dtype: "q8" as const,
  dimension: 512,
  pooling: "cls" as const,
  normalize: true,
  maxLength: 512,
  queryPrefix: "",
} as const;

export const SEARCH_CONFIG = {
  topImages: 20,
  semanticVectorTopK: 200,
  exactScanMaxVectors: 40_000,
  maxFilenameVectorFrequency: 32,
  exactPhraseMinLength: 2,
  vectorWeights: { ocr: 1, filename: 0.95, vision: 0.85 },
  finalWeights: { semantic: 0.55, lexical: 0.25, exactPhrase: 0.15, sourceCategory: 0.05 },
  hnsw: { m: 16, efConstruction: 100, efSearch: 200, seed: 20260731 },
} as const;

export const FORMAT_VERSION = 1;
export const NORMALIZER_VERSION = 1;
const viteEnv = (import.meta as ImportMeta & { env?: Record<string, string> }).env;
export const SEARCH_BASE_URL = viteEnv?.VITE_SEARCH_BASE_URL ?? "./search";
export const MODEL_ASSET_BASE_URL = viteEnv?.VITE_MODEL_ASSET_BASE_URL ?? "./search/model";
export const MODEL_REMOTE_HOST = viteEnv?.VITE_HF_ENDPOINT?.replace(/\/?$/, "/") ?? "https://huggingface.co/";

