import * as ort from "onnxruntime-web";
import { env, pipeline } from "@huggingface/transformers";
import { MODEL_ASSET_BASE_URL, MODEL_CONFIG, MODEL_REMOTE_HOST } from "./config";
import { normalizeVector } from "./exact";
import { cacheModelResponse } from "./storage";

let singleton: Promise<(text: string) => Promise<Float32Array>> | undefined;
let fetchInstalled = false;

function workerRelativeRoot(productionPath: string, developmentPath: string): URL {
  const workerUrl = new URL(self.location.href);
  return new URL(workerUrl.pathname.includes("/assets/") ? productionPath : developmentPath, workerUrl);
}

function localModelRoot(): string {
  return `${MODEL_ASSET_BASE_URL.replace(/\/?$/, "/")}${MODEL_CONFIG.revision}/`;
}

function localRuntimeFiles(): { mjs: string; wasm: string } {
  const root = workerRelativeRoot("../runtime/", "../../runtime/");
  return {
    mjs: new URL("ort-wasm-simd-threaded.jsep.mjs", root).href,
    wasm: new URL("ort-wasm-simd-threaded.jsep.wasm", root).href,
  };
}

function configureRuntime(): void {
  const runtimeFiles = localRuntimeFiles();
  ort.env.wasm.numThreads = 1;
  (ort.env.wasm as unknown as { simd: boolean }).simd = true;
  ort.env.wasm.wasmPaths = runtimeFiles;
  const backend = env.backends?.onnx?.wasm as unknown as {
    numThreads?: number;
    simd?: boolean;
    proxy?: boolean;
    wasmPaths?: { mjs: string; wasm: string };
  };
  if (backend) {
    backend.numThreads = 1;
    backend.simd = true;
    backend.proxy = false;
    backend.wasmPaths = runtimeFiles;
  }
  env.allowLocalModels = true;
  env.allowRemoteModels = true;
  env.localModelPath = localModelRoot();
  env.remoteHost = MODEL_REMOTE_HOST;
  env.useBrowserCache = false;
}

function installModelFetchCache(): void {
  if (fetchInstalled || typeof self === "undefined" || typeof indexedDB === "undefined") return;
  fetchInstalled = true;
  const nativeFetch = globalThis.fetch.bind(globalThis);
  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
    if (!url.includes(MODEL_CONFIG.repository) && !url.includes("onnxruntime")) return nativeFetch(input, init);
    return cacheModelResponse(url, () => nativeFetch(input, init));
  }) as typeof fetch;
}

export function getTextEmbedder(): Promise<(text: string) => Promise<Float32Array>> {
  singleton ??= (async () => {
    configureRuntime();
    installModelFetchCache();
    const extractor = await pipeline("feature-extraction", MODEL_CONFIG.repository, {
      revision: MODEL_CONFIG.revision,
      dtype: MODEL_CONFIG.dtype,
      device: "wasm",
      local_files_only: false,
    } as never);
    return async (text: string) => {
      const output = await extractor(`${MODEL_CONFIG.queryPrefix}${text}`, {
        pooling: MODEL_CONFIG.pooling,
        normalize: MODEL_CONFIG.normalize,
        truncation: true,
        max_length: MODEL_CONFIG.maxLength,
      } as never);
      const data = (output as unknown as { data: Float32Array | number[] }).data;
      return normalizeVector(Float32Array.from(data));
    };
  })();
  return singleton;
}

export function resetModelForTests(): void {
  singleton = undefined;
}
