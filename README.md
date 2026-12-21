# vLLM & SGLang 社区每日优化日报（GitHub Actions + Gemini + 飞书）

每天**北京时间早上 10:30**（`UTC 02:30`）自动抓取 `vllm-project/vllm` 与 `sgl-project/sglang` 主社区过去 24 小时的重要 PR 与 RFC/架构设计更新，调用 **Gemini API** 生成高信息密度的中文技术优化总结，并以 **飞书卡片（Card JSON 2.0）** 推送至飞书群。

## 功能特性

- **高信号抓取与去噪**：覆盖已合并 PR、高关注/性能优化方向 Open PR，以及最近 48 小时活跃的 RFC / Roadmap / Design Issue；自动过滤 bot、纯 typo/文档小修/CI 维护噪声。
- **推理系统视角总结**：使用 `google-genai` SDK（默认 `gemini-3.8-flash`），重点聚焦 Kernel/Attention（FlashAttention/FlashInfer/MLA）、调度与批处理、KV Cache/Prefix Caching/HiCache、PD 分离、投机解码（EAGLE/MTP）、量化（FP8/FP4）、MoE/EP 并行与硬件支持，并保留原始 PR/Issue 链接及 benchmark 数据。
- **飞书卡片可靠推送**：采用 Card JSON 2.0 原生 Markdown 渲染，支持可选 **HMAC-SHA256 签名校验**，内置 UTF-8 字节长度检测与自动分片（严格低于飞书 20 KB Webhook 限制），防止长文推送失败。
- **零成本免运维**：基于 GitHub Actions 定时运行，同时将每日 Markdown 报告写入 Actions Summary 并归档为 30 天 Artifact。

---

## 快速部署（4 步完成）

### 1. 创建飞书群自定义机器人

1. 打开目标飞书群 → 右上角 **设置** → **群机器人** → **添加机器人** → 选择 **自定义机器人**。
2. 设置名称（如 `vLLM/SGLang 日报助手`）后点击添加，复制生成的 **Webhook 地址**。
3. （推荐）在安全设置中勾选 **签名校验**，复制密钥留作后续配置 `FEISHU_WEBHOOK_SECRET`。（若改用「自定义关键词」，请包含 `vLLM` 或 `SGLang`）。

### 2. 获取 Gemini API Key

前往 [Google AI Studio](https://aistudio.google.com/apikey) 创建并复制 `GEMINI_API_KEY`。

### 3. 推送到 GitHub 并配置 Secrets

将本项目推送到你的 GitHub 仓库（公开或私有仓库均可），然后打开仓库页面：
**Settings → Secrets and variables → Actions → Secrets → New repository secret**，添加以下配置：

| Secret 名称 | 是否必填 | 说明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 必填 | Google AI Studio 的 Gemini API Key |
| `FEISHU_WEBHOOK_URL` | 必填 | 飞书群自定义机器人的 Webhook URL |
| `FEISHU_WEBHOOK_SECRET` | 可选 | 仅当飞书机器人开启「签名校验」时填写 |

> 注：`GITHUB_TOKEN` 由 GitHub Actions 自动提供，无需手动配置。

如需自定义参数，可在 **Variables** 标签页添加（均为可选）：

| Variable 名称 | 默认值 | 说明 |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.8-flash` | 使用的 Gemini 模型 ID（例如也可切换 `gemini-3.5-flash-lite`） |
| `TARGET_REPOS` | `vllm-project/vllm,sgl-project/sglang` | 追踪的仓库列表（英文逗号分隔） |
| `LOOKBACK_HOURS` | `24` | 默认回溯小时数 |

### 4. 手动试跑验证

1. 打开仓库的 **Actions** 页面 → 选择左侧 **Daily vLLM & SGLang Digest**。
2. 点击右上角 **Run workflow**：
   - 可先勾选 `dry_run = true` 仅在 Actions Summary 查看排版效果；
   - 确认无误后取消勾选 `dry_run`，正式测试推送到飞书群。
3. 之后系统将在每天北京时间 10:30 自动触发（注：GitHub Actions 免费 cron 队列在整点/半点可能有 3~15 分钟左右抖动）。

---

## 本地运行与测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

# 运行单元测试
pytest -v

# 本地试跑（不发飞书，仅规则汇总，无需任何 Key）
PYTHONPATH=src python -m digest.main --hours 24 --dry-run --no-llm --output output/digest.md

# 本地试跑（调用 Gemini 总结，不发飞书）
export GEMINI_API_KEY="your_key"
PYTHONPATH=src python -m digest.main --hours 24 --dry-run --output output/digest.md
```

## 项目结构

```text
.
├── .github/workflows/daily_digest.yml  # 每日北京时间 10:30 定时工作流
├── src/digest/
│   ├── config.py                       # 环境变量与运行参数配置
│   ├── github_fetcher.py               # GitHub PR/RFC 抓取、去噪与打分排序
│   ├── summarizer.py                   # Gemini API 总结与规则回退实现
│   ├── feishu.py                       # 飞书 Card 2.0 组装、加签与 20KB 分片推送
│   └── main.py                         # CLI 主入口
├── tests/                              # 单元测试套件
├── requirements.txt
├── pyproject.toml
└── .env.example
```
