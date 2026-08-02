# 表情雷达：纯 Web 中文表情包混合搜索

这是一个无后端、可静态部署的 TypeScript 应用。用户输入“无语”“别画饼了”
或“我裂开了”等中文短句，浏览器会综合 OCR、有效原始文件名、目录分类和
视觉理解描述返回相关表情包。

项目包含可直接运行的 8 张中文演示数据。在正式公开图片仓库接入前，也能完整
开发和验证关键词、HNSW、TypedArray 精确扫描、分阶段排序、缓存与降级流程。

## 特性

- React + Vite 单页静态应用，无 API、数据库或在线推理服务。
- 中文单字、二元字符词组、完整短句和英文词倒排索引。
- 每张图片最多三个独立向量：`ocr`、`filename`、`vision`；空字段不建向量。
- HNSW 默认召回 Top 200 向量，再映射并聚合到图片；保留连续 TypedArray
  精确余弦扫描作为基准和自动降级后端。
- Transformers.js + ONNX Runtime Web WASM SIMD，强制单线程 CPU，所有推理
  和检索都在 Web Worker，不依赖 WebGPU、COOP/COEP 或 `crossOriginIsolated`。
- 模型只初始化一次。manifest、图片元数据、二进制索引和模型 HTTP 响应按版本
  缓存到 IndexedDB。
- 模型未就绪时先返回关键词结果；语义完成后自动更新。HNSW 失败降级精确扫描，
  模型失败降级纯关键词。
- 搜索权重集中在 `src/config.ts`，结果展示主要命中字段和原因。

详细的选型、字段映射、二进制协议和验收标准见
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)。

## 环境要求

- Node.js 20.19+（推荐 Node.js 22 LTS）
- npm 10+
- 支持 WebAssembly SIMD 与 IndexedDB 的现代浏览器

## 本地开发

```bash
npm install
npm run index:demo
npm run dev
```

打开 Vite 输出的本地地址。演示索引用确定性 fixture 向量器构建，便于离线和 CI
快速复现；manifest 中会明确写入 `"embedder": "fixture"`，不会伪装成正式模型
向量。

常用验证命令：

```bash
npm run typecheck
npm test
npm run build
npm run test:e2e
```

## 构建正式索引

CLI 接受顶层数组，或对象中的 `data`、`items`、`assets`、`memes`、`results`
数组。图片和索引来源由命令参数与环境配置决定，不绑定当前演示数据。

```bash
npm run index:build -- \
  --input D:/data/index.json \
  --output public/search \
  --collection nailong \
  --source-repository owner/public-emoji-repo \
  --embedder transformers
```

正式模式与浏览器固定使用：

| 配置 | 值 |
|---|---|
| 模型 | `emoji-search/bge-small-zh-v1.5-workplace-distilled` |
| revision | `673d377cee241ba3d7976bbadf259887ccd03da5` |
| ONNX dtype | `q8`（`model_quantized.onnx`） |
| 维度 | 512 |
| pooling | CLS |
| normalize | L2 |
| query prefix | 空 |
| 最大长度 | 512 |
| 执行设备 | WASM CPU，单线程 |

首次正式构建会下载约 24 MB 的量化权重及 tokenizer。Node 构建环境和浏览器查询
环境必须保持同一模型 revision 与参数；任一项变化都应重建全部向量。

## 输入字段与数据原则

常见字段会映射到统一结构：

- 文件名：`original_filename` / `filename` / 
ame` / `title`
- 图片路径：`original_path` / `path` / `url` / `image_url` / `raw_url`
- 分类：`category_path` / `category` / `folder`
- OCR：`ocr_text` / `ocr` / `text`
- 视觉描述：`description` / `caption` / `vision_description`
- 标签：`tags` / `labels`

原始字段保留，清洗只生成 `ocr_text_clean`、`filename_text_clean`、
`vision_text_clean`、`category_text_clean` 和 `lexical_text`。OCR 框、逐帧结果、
复杂度指标、处理耗时、错误与堆栈不会进入公开 `index.json`。

## 发布文件

`public/search` 至少包含：

```text
manifest.json
index.json
keyword-index.bin
hnsw.bin
vectors.bin
vector-map.bin
```

向量不放进 JSON。四类二进制文件使用项目自有的小端格式（`EKW1`、`EHNS`、
`EVEC`、`EMAP`），Node 构建端与 Worker 查询端复用同一份 TypeScript 编解码器。
它不读取或假定兼容 Python `hnswlib` 文件。

`manifest.json` 记录模型 revision、规范化版本、维度、dtype、图片数、向量数、
每个发布文件的字节数和 SHA-256。浏览器下载后校验哈希。

## 增量更新

每张图片按以下内容生成 SHA-256 指纹：

```text
normalizer_version + embedding_revision
+ ocr_text_clean + filename_text_clean
+ vision_text_clean + category_text_clean
```

再次构建时，若现有 `index.json`、`vectors.bin` 与 `vector-map.bin` 可用且指纹未
变化，CLI 会复用对应字段向量。改变 OCR 或视觉描述只重算相关图片；改变模型
revision 或规范化版本会自然导致全部指纹失效。

## 可配置数据源

- 构建期：通过 `--input`、`--collection`、`--source-repository` 指定公开
  `index.json` 或本地测试数据。
- 运行期：设置 `VITE_SEARCH_BASE_URL` 指向同源静态目录或允许 CORS 的公开
  GitHub Pages/对象存储目录。
- 每张图片的 `image_url` 可使用相对路径，也可使用 GitHub Raw URL。跨域图片
  源需要允许浏览器直接读取。

示例：

```bash
VITE_SEARCH_BASE_URL=https://example.github.io/emoji-data/search npm run build
```

## 静态部署

```bash
npm run build
```

将 `dist/` 整体上传到 GitHub Pages、Cloudflare Pages、Netlify、Vercel 静态托管
或任意对象存储即可。Vite 的 `base` 为 `./`，支持部署在仓库子路径。无需配置
COOP/COEP 响应头。

## 缓存与失效

缓存键包含 `data_version`。新 manifest 到达后只删除旧的数据索引缓存；模型缓存
按完整 revision URL 保存，不会被无关的数据更新清空。哈希不匹配的缓存会被忽略
并重新下载。若要手工清理，可在浏览器开发工具中删除 `emoji-search-cache`
IndexedDB 数据库。

## 性能测量

建议在目标设备的浏览器中记录：

- 首次和缓存命中的索引/模型加载耗时；
- 查询向量耗时、HNSW 耗时和总查询耗时；
- HNSW 相对精确扫描的 Recall@K；
- 人工查询集的 Recall@20、MRR@20 和关键词命中率；
- 搜索期间的主线程长任务数量。

单元测试使用固定随机语料，将 HNSW Top-1 与精确扫描对照并要求召回率至少 90%。
大规模数据建议把 `efSearch`、M 和最终权重作为评测参数，不要在业务模块散落修改。

## 模型与演示数据许可

- `bge-small-zh-v1.5` 模型及 ONNX 转换版本的许可证以对应 Hugging Face 模型页
  为准；部署前应同时保留模型卡与许可证声明。
- Transformers.js、Orama（仅作技术调研参考）和参考项目各有独立许可证，本项目
  未复制它们的源码或序列化格式。
- `public/demo` 图片仅用于本地开发演示，来源字段保留在 fixture。正式公开部署前
  应确认原图片仓库授权，或替换为明确可再分发的数据集。

## 项目边界

本项目不会修改 `emoji-compressor` 的压缩、OCR 或五仓库批处理流程。离线 CLI
只读取显式传入的 JSON；所有生成物都写入本项目目录。

## 当前正式索引

默认静态索引现包含 qwen3-ocrfirst-v2 六库，共 11,396 张图片、26,088 个独立向量。旧三库索引仍保存在 `artifacts/public-search-before-qwen3-v2`，便于回滚和对照。

在当前规模下，TypedArray 精确扫描仍是浏览器默认后端，HNSW 保留为更大规模时的可替换后端。
## 蒸馏模型与实测报告

当前发布模型由 Qwen3-Embedding-4B 教师蒸馏到 BGE-small-zh-v1.5，保留通用、OCR、文件名和中英双语回放约束。最终 q8 模型约 24 MB，模型 revision、全量索引和 IndexedDB 缓存版本已同步更新。

完整的数据清洗、训练集/冻结测试集设计、教师与学生对比、量化质量、负鼠/doro 抽样、失败案例以及浏览器单线程速率见 [`artifacts/distillation-report/DISTILLATION_COMPARISON.md`](artifacts/distillation-report/DISTILLATION_COMPARISON.md)。当前 23,411 向量的真实 Edge Worker 查询中位约 25 ms、P95 约 46 ms；HNSW 虽约 3 ms，但当前 Recall@200 只有约 49.8%，因此默认仍使用精确扫描。

蒸馏完成后另增加了 60 条不回流训练的工作摸鱼闲聊盲测，单词、短语、句子各 20 条。查询定义在 [`evaluation/chat-workplace-selftest.json`](evaluation/chat-workplace-selftest.json)，逐项 Top 1 和蒸馏前后对比见 [`artifacts/distillation-report/CHAT_WORKPLACE_SELFTEST.md`](artifacts/distillation-report/CHAT_WORKPLACE_SELFTEST.md)。

同一套 60 条盲测的 Qwen3-Embedding-4B 教师对比见 [`artifacts/distillation-report/CHAT_QWEN_COMPARISON.md`](artifacts/distillation-report/CHAT_QWEN_COMPARISON.md)：Qwen 胜 7 条，学生胜 34 条，持平 19 条。

## qwen3-ocrfirst-v2 六库预向量化数据

当前 `public/search` 已切换为 `processed-repositories-qwen3-ocrfirst-v2` 的六库索引：ChineseBQB、Doro、负鼠职场、AcFun-Emoji、nailong 和 Phoebe-Hub，共 11,396 张图片、26,088 个字段向量。索引使用当前已验证的 q8 学生模型生成，可直接随静态站点部署，浏览器无需首次等待 Node 构建。

发布包包含 `index.json`、`keyword-index.bin`、`vectors.bin`、`vector-map.bin`、`hnsw.bin` 及模型文件；每个二进制文件的大小和 SHA-256 都记录在 [`public/search/manifest.json`](public/search/manifest.json)。原始六库输入配置见 [`config/datasets-qwen3-ocrfirst-v2.json`](config/datasets-qwen3-ocrfirst-v2.json)，可用 
pm run data:prepare -- --config config/datasets-qwen3-ocrfirst-v2.json` 重建输入，再通过 
pm run index:build` 生成索引。

本轮 Qwen3-Embedding-4B 监督蒸馏已在新视觉描述数据上完成多候选评测。困难负例候选提升了“上班/离职/加班”等负面职场意图，但会明显损伤“感谢/谢谢/麻烦了”等正向工作语料；在正向能力不回退的发布门槛下，暂不替换现有学生模型，预向量化数据仍使用已验证的 q8 模型。
## GitHub 双仓库发布

前端算法仓库与数据仓库分离：

- `LCyophy/emoji-search-web` 只保存 TypeScript/React 前端、Worker、索引构建 CLI、测试和文档；`public/search` 预向量化文件不进入此仓库。
- `LCyophy/emoji-dataset` 保存版本化的 `search/qwen3-ocrfirst-v2/`：`index.json`、关键词索引、向量、HNSW、vector-map、manifest，以及与 revision 完全匹配的 q8 ONNX 模型和 tokenizer。

发布站点时复制 `.env.example` 并设置 `VITE_SEARCH_BASE_URL` 与 `VITE_MODEL_ASSET_BASE_URL` 指向数据仓库的静态 URL。默认本地开发仍使用 `./search`，便于运行演示和 E2E。

模型发布范围仅包含约 24MB 的 q8 部署权重；Qwen3-Embedding-4B 教师、FP32 学生 checkpoint、GPU 文档矩阵和蒸馏监督文件不进入 GitHub 数据仓库。