import { MODEL_CONFIG } from "../src/config.ts";
import { fixtureEmbed } from "../src/fixture-embed.ts";
import { normalizeVector } from "../src/exact.ts";

export type Embedder = (text: string) => Promise<Float32Array>;

interface TransformersWebModule {
  env: {
    allowLocalModels: boolean;
    localModelPath?: string;
    useBrowserCache: boolean;
    remoteHost: string;
    backends?: { onnx?: { wasm?: { numThreads?: number; simd?: boolean; proxy?: boolean; wasmPaths?: string } } };
  };
  pipeline: (...args: unknown[]) => Promise<(text: string, options: unknown) => Promise<{ data: Float32Array }>>;
}

async function loadTransformersWeb(): Promise<TransformersWebModule> {
  // Node 条件导出会绑定 onnxruntime-node。这里在加载 web distribution 的瞬间隐藏
  // Node 环境标志，使 Transformers.js 选择 onnxruntime-web/WASM；随后立即恢复。
  const descriptor = Object.getOwnPropertyDescriptor(globalThis, "process");
  Object.defineProperty(globalThis, "process", { value: undefined, configurable: true });
  try {
    const webBundle = new URL("../node_modules/@huggingface/transformers/dist/transformers.web.js", import.meta.url).href;
    return await import(webBundle) as TransformersWebModule;
  } finally {
    if (descriptor) Object.defineProperty(globalThis, "process", descriptor);
  }
}

export async function createEmbedder(kind: "transformers" | "fixture"): Promise<Embedder> {
  if (kind === "fixture") return async (text) => fixtureEmbed(text);
  const endpoint = process.env.HF_ENDPOINT;
  const localModelPath = process.env.MODEL_LOCAL_PATH;
  if (!("navigator" in globalThis)) {
    Object.defineProperty(globalThis, "navigator", { value: { hardwareConcurrency: 1, userAgent: "Node.js" } });
  }
  const { env, pipeline } = await loadTransformersWeb();
  const wasm = env.backends?.onnx?.wasm;
  if (wasm) {
    wasm.numThreads = 1;
    wasm.simd = true;
    wasm.proxy = false;
    wasm.wasmPaths = new URL("../node_modules/@huggingface/transformers/node_modules/onnxruntime-web/dist/", import.meta.url).href;
  }
  env.allowLocalModels = Boolean(localModelPath);
  if (localModelPath) env.localModelPath = localModelPath.replace(/\/?$/, "/");
  env.useBrowserCache = false;
  if (endpoint) env.remoteHost = endpoint.replace(/\/?$/, "/");
  const extractor = await pipeline("feature-extraction", MODEL_CONFIG.repository, {
    revision: MODEL_CONFIG.revision,
    dtype: MODEL_CONFIG.dtype,
    device: "wasm",
    local_files_only: Boolean(localModelPath),
  });
  return async (text) => {
    const output = await extractor(`${MODEL_CONFIG.queryPrefix}${text}`, {
      pooling: MODEL_CONFIG.pooling,
      normalize: MODEL_CONFIG.normalize,
      truncation: true,
      max_length: MODEL_CONFIG.maxLength,
    });
    return normalizeVector(Float32Array.from(output.data));
  };
}
