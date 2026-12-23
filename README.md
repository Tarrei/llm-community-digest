# vLLM & SGLang CUDA PR 推理加速精选、发版与官方博客监控（GitHub Actions + Gemini + 飞书）

本仓库通过**两个解耦的 GitHub Actions 工作流**，将发版与博客做到**每小时准实时检测**，同时保持 PR 精选按**周一/三/五 10:30** 成体系推送，三条消息**按主题独立推送至飞书群**：

### 工作流 1：每小时准实时监控（`.github/workflows/hourly_monitor.yml`，每小时 `:41` 错峰执行）
1. **消息 1 · 发版监控（橙色卡片，默认监控 `vllm-project/vllm`，零大模型费用）**
   - 每小时自动检测 `vllm-project/vllm` 最新正式 GitHub Release，并与 `state/releases.json` 比对；
   - **仅当检测到新发版时**，向飞书群推送**橙色发版提醒卡片**（新旧版本对比、发布时间、Release Notes 摘要、性能数据标红、直达 Release Notes & 代码 Diff 链接），并更新 `state/releases.json` 防重复推送。
2. **消息 3 · 官方技术博客监控与深度解读（紫色卡片，追踪 vLLM 与 SGLang/LMSYS 官方博客）**
   - 每小时增量监控 [vLLM Official Blog](https://blog.vllm.ai/) 与 [SGLang / LMSYS Blog](https://lmsys.org/blog/) 的 Sitemap，并通过 `state/blogs.json` 去重（**无新文时 0 次模型调用**）。
   - **不限原文硬件平台，聚焦 CUDA 生态可用技术**：不再按原文硬件（如 Ascend/Atlas 950、AMD MI355X、TPU、Intel 等）硬过滤，只跳过纯会议/招聘活动回顾；由大模型自动剥离非 CUDA 专属底层驱动细节，重点提炼可迁移至 CUDA 生态的核心架构、算子/量化算法、MoE/EPLB、PD 分离、KV Cache 与系统调度方法并给出 CUDA 落地建议（若整篇均无 CUDA 可用技术则静默跳过不推送）。
   - **有新文即刻解读并推送**：先将完整中文深度解读归档至 `reports/blogs/YYYY-MM-DD-HHMM.md`（按小时时间戳防同日多篇覆盖），再推送**紫色精简卡片**（`P0/P1/P2`、原文实测平台、`适用主流模型`、**加粗标红实测收益**、原文链接 + 深度报告链接）。
   - **兼任防漏推巡检**：若周一/三/五北京时间 10:30 之后检测到当天 PR 报告（`reports/YYYY-MM-DD.md`）因 GitHub cron 限流尚未生成，自动补跑消息 2，确保不漏推。

### 工作流 2：周一/三/五 PR 精选汇总（`.github/workflows/daily_digest.yml`，北京时间周一/三/五 10:17 主触发 + 11:13 / 12:19 幂等兜底）
3. **消息 2 · CUDA 生态 PR 推理加速精选（蓝色卡片，同时追踪 `vllm` 与 `sglang`，仅总结 PR）**
   - **防丢单 + 幂等防重**：避开全球最拥堵的 `:00/:30` 槽位，配置多档错峰兜底；定时运行自动检查 `reports/YYYY-MM-DD.md` 是否已存在，**绝不漏推也绝不重复推送**。
   - **无缝覆盖整周（`LOOKBACK_HOURS=auto`）**：**周一**自动回溯 **72 小时（3 天）**，**周三 / 周五**自动回溯 **48 小时（2 天）**，不漏周末也不重复。
   - **只总结 PR + 双重严格过滤非 CUDA 生态**：仅抓取已合并 PR 与高关注 Open PR（不抓 RFC/Issue），自动剔除 ROCm / AMD / MI300X / gfx / AITER、Ascend / NPU / CANN、Intel XPU / CPU / Xeon、TPU、Gaudi、MPS 等非 CUDA 专属提交，**只保留 CUDA 生态及可直接加速 CUDA 推理的优化 PR**。
   - **飞书群精简卡片（蓝色）**：跨 vLLM 与 SGLang 统一按加速价值排序（`P0` → `P1` → `P2`），每条标出社区来源、`适用主流模型` 与**加粗标红的量化性能收益**，底部附直达本期完整深度报告（`reports/YYYY-MM-DD.md`）的链接。

> **访问说明**：本仓库已设为公开仓库，飞书群内同事可直接点击卡片底部的深度报告链接阅读，无需单独申请权限；API Key 与飞书 Webhook 均保存在 GitHub Secrets 中，不随代码公开。

---

## 快速部署（4 步完成）

### 1. 创建飞书群自定义机器人

1. 打开目标飞书群 → 右上角 **设置** → **群机器人** → **添加机器人** → 选择 **自定义机器人**。
2. 设置名称（如 `vLLM/SGLang CUDA 加速精选`）后点击添加，复制生成的 **Webhook 地址**。
3. （推荐）在安全设置中勾选 **签名校验**，复制密钥留作后续配置 `FEISHU_WEBHOOK_SECRET`。（若改用「自定义关键词」，请包含 `vLLM`）。

### 2. 获取 Gemini API Key

前往 [Google AI Studio](https://aistudio.google.com/apikey) 创建并复制 `GEMINI_API_KEY`。默认 `GEMINI_MODEL=auto`：每次运行前会先查询当前 API Key 可用的所有 Gemini 文本模型，按模型能力从高到低排序并优先调用**最强可用模型**（若最高级模型在当前配额层不可用或遇 503 高峰，自动顺延调用次优模型）。

### 3. 配置 GitHub Secrets

打开仓库页面 **Settings → Secrets and variables → Actions → Secrets → New repository secret**，添加：

| Secret 名称 | 是否必填 | 说明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 必填 | Google AI Studio 的 Gemini API Key |
| `FEISHU_WEBHOOK_URL` | 必填 | 飞书群自定义机器人的 Webhook URL |
| `FEISHU_WEBHOOK_SECRET` | 可选 | 仅当飞书机器人开启「签名校验」时填写 |

> 注：`GITHUB_TOKEN` 由 GitHub Actions 自动提供（工作流已声明 `contents: write` 用于归档 `reports/` 与 `state/`），无需手动配置。

可选 **Variables**：

| Variable 名称 | 默认值 | 说明 |
| --- | --- | --- |
| `GEMINI_MODEL` | `auto` | `auto` 表示每次动态查询可用模型并调用最强可用模型；也可显式指定优先模型 ID |
| `TARGET_REPOS` | `vllm-project/vllm,sgl-project/sglang` | PR 总结追踪的仓库列表（英文逗号分隔） |
| `RELEASE_REPOS` | `vllm-project/vllm` | 发版监控追踪的仓库列表 |
| `BLOG_SOURCES` | `vllm,sglang` | 官方博客监控源（支持 `vllm`、`sglang`） |
| `LOOKBACK_HOURS` | `auto` | `auto` 表示周一 72h / 周三 48h / 周五 48h；也可填固定小时数 |

### 4. 手动试跑验证

1. 打开仓库的 **Actions** 页面：
   - **vLLM & SGLang Hourly Release & Blog Monitor (CUDA)**：可勾选 `dry_run = true` + `force_blog_notify = true` 或 `force_release_notify = true` 预览发版与博客卡片；
   - **vLLM & SGLang CUDA PR Digest (Mon/Wed/Fri)**：可随时手动触发 PR 精选汇总。

---

## 本地运行与测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

# 运行单元测试
pytest -v

# 本地试跑 PR 总结（不发飞书，仅规则汇总）
PYTHONPATH=src python -m digest.main --hours 48 --dry-run --no-llm \
  --output-brief output/brief.md --output-detail output/detail.md

# 本地试跑官方博客解读（取每个博客最新 1 篇 CUDA 文章预览，不发飞书）
PYTHONPATH=src python -m digest.blog_monitor --dry-run --no-llm --force-latest 1 \
  --output-brief output/blog_brief.md --output-detail output/blog_detail.md
```
