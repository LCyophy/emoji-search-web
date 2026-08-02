export type VectorField = "ocr" | "filename" | "vision";

export interface RawEmoji {
  [key: string]: unknown;
  id?: string | number;
  original_filename?: string;
  original_path?: string;
  original_paths?: string[];
  category_path?: string | string[];
  ocr_text?: string;
  description?: string;
  emotion?: string | string[];
  objects?: string | string[];
  tags?: string | string[];
  collection?: string;
  source_repository?: string;
  image_url?: string;
}

export interface PublicEmoji extends RawEmoji {
  id: string;
  original_filename: string;
  original_path: string;
  original_paths: string[];
  category_path: string;
  ocr_text: string;
  description: string;
  emotion: string[];
  objects: string[];
  tags: string[];
  collection: string;
  source_repository: string;
  image_url: string;
  ocr_text_clean: string;
  filename_text_clean: string;
  vision_text_clean: string;
  category_text_clean: string;
  lexical_text: string;
  content_fingerprint: string;
}

export interface VectorMapEntry { imageIndex: number; field: VectorField }
export interface KeywordIndex { terms: Map<string, Uint32Array> }

export interface SearchHit {
  image: PublicEmoji;
  score: number;
  semanticScore: number;
  lexicalScore: number;
  exactPhraseBonus: number;
  sourceCategoryBonus: number;
  reasons: string[];
  phase: "keyword" | "hybrid";
}

export interface SearchManifest {
  schema_version: number;
  data_version: string;
  built_at: string;
  embedding_model: string;
  embedding_revision: string;
  embedding_model_dtype: string;
  embedding_dimension: number;
  embedding_dtype: "float32";
  pooling: string;
  normalized: boolean;
  query_prefix: string;
  max_length: number;
  normalizer_version: number;
  image_count: number;
  vector_count: number;
  embedder: "transformers" | "fixture";
  files: Record<string, { bytes: number; sha256: string }>;
}

export type WorkerRequest =
  | { type: "init"; baseUrl: string }
  | { type: "search"; requestId: number; query: string }
  | { type: "retry-model" };

export type WorkerResponse =
  | { type: "status"; status: string; detail?: string; backend?: string }
  | { type: "ready"; manifest: SearchManifest }
  | { type: "results"; requestId: number; phase: "keyword" | "hybrid"; hits: SearchHit[]; elapsedMs: number; backend: string }
  | { type: "error"; message: string; recoverable: boolean };
