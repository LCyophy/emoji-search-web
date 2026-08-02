# 技术方案与验收基线

本文档在功能实现前确定，需求基线为
`emoji-compressor/docs/WEB_VECTOR_SEARCH_DESIGN.md`。项目不读取或修改压缩
管线的运行状态；离线 CLI 只消费显式传入的 JSON。

## 1. 技术选型

- UI：React 19 + TypeScript + Vite，单页静态应用。
- 推理：`@huggingface/transformers` + `onnxruntime-web` WASM；固定
  `emoji-search/bge-small-zh-v1.5-workplace-distilled` revision
  `673d377cee241ba3d7976bbadf259887ccd03da5`，使用 `q8`、
  CLS pooling、L2 normalize、最大长度 512、无查询前缀。
- 并发：关键词检索、模型初始化、向量推理、HNSW 与精确扫描都在一个
  Web Worker 中；主线程只负责渲染与消息调度。
- 缓存：IndexedDB 保存 manifest、公开索引二进制、图片元数据和模型
  HTTP 响应。模型请求由 Worker 内的 fetch 代理按 revision 缓存。
- 构建：Node.js/TypeScript CLI。正式模式使用与浏览器相同的
  Transformers.js pipeline；演示/测试模式允许显式选择确定性 fixture
  embedder，并在 manifest 中标记，不能混入正式索引。
- 测试：Vitest 单元/集成测试，Playwright 端到端测试。

## 2. 目录结构

```text
scripts/
  ingest.ts          输入结构识别和字段映射
  embed.ts           正式与 fixture 向量器
  build-index.ts     CLI、增量指纹、清单和二进制输出
src/
  config.ts          模型、HNSW、权重和文件格式集中配置
  normalize.ts       四类派生字段清洗
  keyword.ts         字符/二元组/短句/英文词倒排索引
  binary.ts          所有二进制编解码
  exact.ts           TypedArray 精确余弦扫描
  hnsw.ts            自有 HNSW 构建、查询和序列化
  ranking.ts         多向量聚合、混排与解释
  storage.ts         IndexedDB、哈希校验和版本失效
  model.ts           单例 Transformers.js 向量器
  worker/            分阶段搜索协议与降级状态机
  ui/                搜索页和结果卡
public/search/       发布索引
tests/               单元、集成和端到端测试
fixtures/            小型中文演示源数据
```

## 3. 输入字段映射

CLI 接受数组，或位于 `data`、`items`、`assets`、`memes`、`results` 的数组。
字段使用首个有效候选，且原字段不会被覆盖：

| 统一字段 | 输入候选 |
|---|---|
| `id` | `id`, `asset_id`, `image_id` |
| `original_filename` | `original_filename`, `filename`, `name`, `title` |
| `original_path` | `original_path`, `path`, `url`, `image_url` |
| `original_paths` | `original_paths` |
| `category_path` | `category_path`, `category`, `folder` |
| `ocr_text` | `ocr_text`, `ocr`, `text` |
| `description` | `description`, `caption`, `vision_description` |
| `emotion` | `emotion`, `emotions` |
| `objects` | `objects` |
| `tags` | `tags`, `labels` |
| `collection` | `collection`, `source`, CLI `--collection` |
| `source_repository` | `source_repository`, `repository`, CLI 参数 |
| 图片 URL | `image_url`, `url`, `raw_url`, `original_path` |

公开 `index.json` 仅保留展示所需原始字段、四个独立派生字段及来源信息。
OCR 框、逐帧结果、复杂度、耗时、错误与堆栈由拒绝名单排除。

## 4. 二进制格式

所有整数为小端，字符串为 UTF-8。每个文件都有 4 字节 magic、`u16`
版本、`u16` flags 和 payload 长度，解析器拒绝未知版本。

- `keyword-index.bin` / `EKW1`：词项表、posting 起始位置、长度和连续
  `Uint32` 图片编号数组。
- `vectors.bin` / `EVEC`：维度、数量、dtype 后接行优先连续
  `Float32Array`。向量不进入 JSON。
- `vector-map.bin` / `EMAP`：每项固定 8 字节：
  `u32 imageIndex + u8 field(ocr=1, filename=2, vision=3) + 3 bytes reserved`。
- `hnsw.bin` / `EHNS`：维度、M、efConstruction、入口、最大层级、节点
  level 表，以及按层连续保存的邻接 offset/邻居 `Uint32` 数组。

manifest 对上述文件和 `index.json` 记录字节数与 SHA-256。

## 5. HNSW 兼容方案

不读取 Python `hnswlib` 文件，也不依赖第三方私有序列化。Node 构建端和
浏览器查询端复用 `src/hnsw.ts` 与 `src/binary.ts`，并用二进制往返测试
证明兼容。HNSW 默认召回 200 个向量后以原始连续向量精确重排。任何解析、
版本、校验或查询错误都会切换到 `ExactSearchBackend`。精确扫描始终是
正确性基线和 2 万图片以内的可用后端。

## 6. 阶段与验收标准

1. 清洗/关键词/精确扫描：原字段不变，空字段不建向量，四类 token 可召回。
2. 模型：Node 与 Worker 使用同一 revision、dtype、pooling、normalize；
   ORT WASM 单线程，不使用 WebGPU。
3. HNSW：自有格式往返一致；固定评测集相对精确 Top-K 召回率达标。
4. Worker/缓存/降级：先返回关键词阶段；语义阶段增量更新；HNSW 和模型
   故障分别降级；manifest 版本只失效旧缓存。
5. UI：Top 20、命中原因、来源和加载/降级状态可见；搜索时主线程响应。
6. 交付：演示索引包含五个指定文件；单测、生产构建和端到端测试通过；
   README 覆盖开发、索引、部署、更新、模型许可与性能测量。

