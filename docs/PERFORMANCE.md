# 性能目标与测量口径

“20 ms”指查询向量已经生成、索引已经加载并完成预热后，从 HNSW 召回到图片聚合与重排的耗时，
不包含首次下载、模型初始化和中文查询向量编码。两万张图片最多对应六万个独立向量，因此验收必须按
实际“向量数”而非仅按图片数测量。

- 目标设备：桌面级 x86-64 CPU，Chromium 稳定版，WASM SIMD，单线程。
- HNSW：默认召回 Top 200；两万图正式数据上以 P50 ≤ 20 ms 为目标，同时记录 P95。
- 精确扫描：它是兼容性与故障降级后端，不承诺 20 ms；记录 P50/P95 作为基线。
- 端到端：另行记录热模型查询编码、召回、聚合/重排和总耗时。查询编码通常比索引召回更慢。
- 首次加载：单独记录模型、索引下载与 IndexedDB 写入，不计入热查询指标。

Node 基线命令（默认 20,000 个 512 维向量、Top 200）：

```powershell
npx tsx scripts/benchmark-search.ts
npx tsx scripts/benchmark-search.ts --vectors 60000 --runs 20
```

此命令测量 TypedArray 精确扫描，用于确认最坏情况下的降级成本。HNSW 的 20 ms 验收应使用正式
数据构建出的 `public/search/hnsw.bin` 在浏览器 Worker 中测量，以免合成图结构给出误导结果。
