# 数据集配置与更新

当前默认索引由三个只读来源构建：

| collection | 图片数 | OCR 向量 | 文件名向量 | 视觉向量 |
|---|---:|---:|---:|---:|
| ChineseBQB | 5,840 | 4,575 | 4,431 | 5,840 |
| doro | 3,276 | 2,075 | 1,024 | 3,276 |
| opossum-work-memes | 1,096 | 1,094 | 0 | 1,096 |
| 合计 | 10,212 | 7,744 | 5,455 | 10,212 |

总向量数为 23,411。负鼠的原始文件名均为 `opossum-work-NNN` 模板名，因此不生成文件名向量；目录分类仍进入关键词索引和来源/分类奖励。Doro 中高频模板文件名同样会被过滤。阈值集中配置在 `src/config.ts` 的 `maxFilenameVectorFrequency`。

## 配置

数据源位于 `config/datasets.json`。每项可配置：

- `index_jsonl`：只读输入索引；
- `collection` 与 `source_repository`：公开索引中的来源标识；
- `image_base_url`：静态部署时的图片根 URL；
- `image_path_field`：使用原始路径或处理后路径生成图片 URL；
- `image_root`：本地审计来源，不会写回该目录。

当前 Doro 和 ChineseBQB 图片 URL 指向 GitHub Raw。负鼠是本地整理集，压缩图复制到 `public/datasets/opossum-work-memes`；公开部署前应将它发布到具备明确授权和 CORS 的公开图片仓库，再修改 `image_base_url`。

## 重建

```powershell
npm run data:prepare
npm run index:build -- --input artifacts/multi-repo/input.json --output artifacts/multi-repo/search --collection multi-repo --source-repository local/multi-repo --embedder transformers
```

合并器以 SHA-256 去重，保留选中记录的全部原始字段。清洗字段由正式索引构建阶段独立派生；OCR 框、逐帧识别、复杂度、耗时和错误信息不会进入公开 `index.json`。

构建器按内容指纹复用未变化向量。本次调整图片 URL 后，23,411 条最终向量均可复用。

## 负鼠版本选择

`opossum-work-memes` 与 `opossum-work-memes-ocr-first` 都包含相同 SHA 顺序的 1,096 张图片，OCR 文本也逐条相同。正式索引只采用前者，因为它额外包含 1,096 条视觉理解描述，且处理图通常分辨率更高；两个版本不会重复合并。

## 发布前授权检查

数据进入索引不等于获得再分发授权。发布前须分别核对图片仓库许可证、二次创作素材权利和负鼠采集来源的公开分发条件。无法确认授权时，可保留索引构建能力，但不应把对应图片随站点公开发布。
