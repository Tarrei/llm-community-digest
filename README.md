# vLLM & SGLang 芯片推理加速精选与发版监控（GitHub Actions + Gemini + 飞书）

本仓库包含两条独立的 GitHub Actions 自动化流水线，共同服务于自研 AI 芯片团队跟踪 `vllm-project/vllm` 与 `sgl-project/sglang` 社区动态：

1. **每日发版监控（`release_monitor.yml` · 每天北京时间 10:00，零大模型费用）**
   - 每天自动检测 `vllm-project/vllm` 与 `sgl-project/sglang` 的最新正式 GitHub Release，并与 `state/releases.json` 中记录的历史版本比对；
   - **仅当检测到新发版时**，向飞书群推送醒目的**橙色发版提醒卡片**（版本号变更、发布时间、Release Notes 摘要、性能数据标红、直达 Release Notes & 代码 Diff 链接），并自动写回 `state/releases.json` 防止重复推送。
2. **PR / RFC 芯片加速精选（`daily_digest.yml` · 每周三、周五北京时间 10:30）**
   - **飞书群精简卡片**：跨社区统一按自研芯片加速价值从高到低排序（`<P0>` 直接可迁移 → `<P1>` 算子/量化借鉴 → `<P2>` 生态跟踪），每条标出**适用主流模型**与**加粗标红的量化性能收益**，底部附直达本期完整深度报告的链接。
   - **完整深度报告（`reports/YYYY-MM-DD.md`）**：工作流先将完整 Markdown 深度报告提交至仓库 `reports/` 目录，确认链接可访问后再推送飞书卡片。
   - **无缝时间窗口**：默认 `LOOKBACK_HOURS=auto`——**周三**回溯 **120 小时（5 天）**，**周五**回溯 **48 小时（2 天）**，不漏周末更新也不重复刷屏。

> **权限说明**：本仓库为私有仓库，飞书群内需要点开完整深度报告链接的同事，请将其添加为本仓库 Collaborator（或按需开启 GitHub Pages / 设为公开仓库）。

---

## 快速部署（4 步完成）

### 1. 创建飞书群自定义机器人

1. 打开目标飞书群 → 右上角 **设置** → **群机器人** → **添加机器人** → 选择 **自定义机器人**。
2. 设置名称（如 `vLLM/SGLang 芯片加速速递`）后点击添加，复制生成的 **Webhook 地址**。
3. （推荐）在安全设置中勾选 **签名校验**，复制密钥留作后续配置 `FEISHU_WEBHOOK_SECRET`。（若改用「自定义关键词」，请包含 `vLLM` 或 `SGLang`）。

### 2. 获取 Gemini API Key

前往 [Google AI Studio](https://aistudio.google.com/apikey) 创建并复制 `GEMINI_API_KEY`（默认模型 `gemini-3.8-flash` 支持免费层级 Free Tier，也支持使用 Google AI Ultra 每月赠送额度）。

### 3. 配置 GitHub Secrets

打开仓库页面 **Settings → Secrets and variables → Actions → Secrets → New repository secret**，添加：

| Secret 名称 | 是否必填 | 说明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 必填 | Google AI Studio 的 Gemini API Key |
| `FEISHU_WEBHOOK_URL` | 必填 | 飞书群自定义机器人的 Webhook URL |
| `FEISHU_WEBHOOK_SECRET` | 可选 | 仅当飞书机器人开启「签名校验」时填写 |

> 注：`GITHUB_TOKEN` 由 GitHub Actions 自动提供（工作流已声明 `contents: write` 用于归档 `reports/YYYY-MM-DD.md`），无需手动配置。

可选 **Variables**：

| Variable 名称 | 默认值 | 说明 |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.8-flash` | 使用的 Gemini 模型 ID（例如 `gemini-4-neon` / `gemini-3.5-flash-lite`） |
| `TARGET_REPOS` | `vllm-project/vllm,sgl-project/sglang` | 追踪的仓库列表（英文逗号分隔） |
| `LOOKBACK_HOURS` | `auto` | `auto` 表示周三 120h / 周五 48h / 其他日期 72h；也可填固定小时数 |

### 4. 手动试跑验证

1. 打开仓库的 **Actions** 页面 → 选择 **vLLM & SGLang Digest (Wed & Fri)**。
2. 点击右上角 **Run workflow**：
   - 可先勾选 `dry_run = true` 仅在 Actions Summary / Artifacts 查看精简版与完整报告效果；
   - 确认无误后取消勾选 `dry_run`，正式归档报告并推送至飞书群。

---

## 本地运行与测试

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest

# 运行单元测试
pytest -v

# 本地试跑（不发飞书，仅规则汇总）
PYTHONPATH=src python -m digest.main --hours 48 --dry-run --no-llm \
  --output-brief output/brief.md --output-detail output/detail.md
```
