# vLLM & SGLang 社区优化精选（GitHub Actions + Gemini + 飞书）

**每周三、周五 北京时间早上 10:30**（`UTC 02:30`）自动抓取 `vllm-project/vllm` 与 `sgl-project/sglang` 主社区最新重要 PR 与 RFC/架构设计更新，调用 **Gemini API** 生成高信息密度的中文技术优化总结，并以 **飞书卡片（Card JSON 2.0）** 推送至飞书群。

- **无缝时间窗口**：默认开启 `auto` 智能回溯——**周三**自动覆盖过去 **120 小时（5 天，上周五 10:30 → 本周三 10:30）**，**周五**自动覆盖过去 **48 小时（2 天，本周三 10:30 → 本周五 10:30）**，既不漏掉周末更新也不重复刷屏。

## 功能特性

- **高信号抓取与去噪**：覆盖已合并 PR、高关注/性能优化方向 Open PR，以及活跃的 Open RFC / Roadmap / Design Issue；自动过滤 bot、纯 typo/文档小修/CI 维护及 `stale`/`inactive` 旧条目，并按 `merged_pr` / `rfc` / `open_pr` 独立配额均衡筛选。
- **推理系统视角总结**：使用 `google-genai` SDK（默认 `gemini-3.8-flash`），重点聚焦 Kernel/Attention（FlashAttention/FlashInfer/MLA）、调度与批处理、KV Cache/Prefix Caching/HiCache、PD 分离、投机解码（EAGLE/MTP）、量化（FP8/FP4）、MoE/EP 并行与硬件支持，并保留原始 PR/Issue 链接及 benchmark 数据。
- **飞书卡片可靠推送**：采用 Card JSON 2.0 原生 Markdown 渲染，支持可选 **HMAC-SHA256 签名校验**，内置 UTF-8 字节长度检测与自动分片（严格低于飞书 20 KB Webhook 限制），防止长文推送失败。
- **零成本免运维**：基于 GitHub Actions 定时运行，同时将每期 Markdown 报告写入 Actions Summary 并归档为 30 天 Artifact。

---

## 快速部署（4 步完成）

### 1. 创建飞书群自定义机器人

1. 打开目标飞书群 → 右上角 **设置** → **群机器人** → **添加机器人** → 选择 **自定义机器人**。
2. 设置名称（如 `vLLM/SGLang 社区助手`）后点击添加，复制生成的 **Webhook 地址**。
3. （推荐）在安全设置中勾选 **签名校验**，复制密钥留作后续配置 `FEISHU_WEBHOOK_SECRET`。（若改用「自定义关键词」，请包含 `vLLM` 或 `SGLang`）。

### 2. 获取 Gemini API Key

前往 [Google AI Studio](https://aistudio.google.com/apikey) 创建并复制 `GEMINI_API_KEY`。

### 3. 配置 GitHub Secrets

打开仓库页面 **Settings → Secrets and variables → Actions → Secrets → New repository secret**，添加以下配置：

| Secret 名称 | 是否必填 | 说明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 必填 | Google AI Studio 的 Gemini API Key |
| `FEISHU_WEBHOOK_URL` | 必填 | 飞书群自定义机器人的 Webhook URL |
| `FEISHU_WEBHOOK_SECRET` | 可选 | 仅当飞书机器人开启「签名校验」时填写 |

> 注：`GITHUB_TOKEN` 由 GitHub Actions 自动提供，无需手动配置。

如需自定义参数，可在 **Variables** 标签页添加（均为可选）：

| Variable 名称 | 默认值 | 说明 |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.8-flash` | 使用的 Gemini 模型 ID（例如 `gemini-3.5-flash-lite` 或 `gemini-4-neon`） |
| `TARGET_REPOS` | `vllm-project/vllm,sgl-project/sglang` | 追踪的仓库列表（英文逗号分隔） |
| `LOOKBACK_HOURS` | `auto` | `auto` 表示周三 120h / 周五 48h / 其他日期 72h；也可填固定小时数 |

### 4. 手动试跑验证

1. 打开仓库的 **Actions** 页面 → 选择左侧 **vLLM & SGLang Digest (Wed & Fri)**。
2. 点击右上角 **Run workflow**：
   - 可先勾选 `dry_run = true` 仅在 Actions Summary 查看排版效果；
   - 确认无误后取消勾选 `dry_run`，正式测试推送到飞书群。
3. 之后系统将在**每周三、周五北京时间 10:30** 自动触发（注：GitHub Actions 免费 cron 队列在高峰期可能有数分钟抖动）。

---

## 本地运行与测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

# 运行单元测试
pytest -v

# 本地试跑（不发飞书，仅规则汇总，无需任何 Key）
PYTHONPATH=src python -m digest.main --hours 48 --dry-run --no-llm --output output/digest.md

# 本地试跑（调用 Gemini 总结，不发飞书）
export GEMINI_API_KEY="your_key"
PYTHONPATH=src python -m digest.main --dry-run --output output/digest.md
```

## 项目结构

```text
.
├── .github/workflows/daily_digest.yml  # 每周三、周五北京时间 10:30 定时工作流
├── src/digest/
│   ├── config.py                       # 环境变量与周三/周五自动回溯窗口配置
│   ├── github_fetcher.py               # GitHub PR/RFC 抓取、去噪与配额排序
│   ├── summarizer.py                   # Gemini API 总结与规则回退实现
│   ├── feishu.py                       # 飞书 Card 2.0 组装、加签与 20KB 分片推送
│   └── main.py                         # CLI 主入口
├── tests/                              # 单元测试套件
├── requirements.txt
├── pyproject.toml
└── .env.example
```
