# vLLM 芯片推理加速精选与发版监控（GitHub Actions + Gemini + 飞书）

本仓库通过**单个统一工作流**（`.github/workflows/daily_digest.yml`），**每天北京时间早上 10:30**（`UTC 02:30`）自动运行，聚焦跟踪 **`vllm-project/vllm`** 主社区动态（支持随时通过 `TARGET_REPOS` 变量扩展更多仓库），两条消息**分别独立推送至飞书群**：

1. **消息 1 · 每日发版监控（每天 10:30 执行，零大模型费用）**
   - 自动检测 `vllm-project/vllm` 最新正式 GitHub Release，并与 `state/releases.json` 比对；
   - **仅当检测到新发版时**，向飞书群推送**橙色发版提醒卡片**（新旧版本对比、发布时间、Release Notes 摘要、性能数据标红、直达 Release Notes & 代码 Diff 链接），并更新 `state/releases.json` 防重复推送。
2. **消息 2 · 每日 PR / RFC 芯片加速日报（每天 10:30 执行，默认回溯 24h）**
   - **飞书群精简卡片（蓝色）**：按自研芯片加速价值从高到低排序（`P0` → `P1` → `P2`），每条标出**适用主流模型**与**加粗标红的量化性能收益**，底部附直达本期完整深度报告的链接。
   - **完整深度报告（`reports/YYYY-MM-DD.md`）**：先自动提交至仓库 `reports/` 目录，确认链接可访问后再推送飞书卡片。

> **权限说明**：本仓库为私有仓库，飞书群内需要点开完整深度报告链接的同事，请将其添加为本仓库 Collaborator（或按需开启 GitHub Pages / 设为公开仓库）。

---

## 快速部署（4 步完成）

### 1. 创建飞书群自定义机器人

1. 打开目标飞书群 → 右上角 **设置** → **群机器人** → **添加机器人** → 选择 **自定义机器人**。
2. 设置名称（如 `vLLM 芯片加速速递`）后点击添加，复制生成的 **Webhook 地址**。
3. （推荐）在安全设置中勾选 **签名校验**，复制密钥留作后续配置 `FEISHU_WEBHOOK_SECRET`。（若改用「自定义关键词」，请包含 `vLLM`）。

### 2. 获取 Gemini API Key

前往 [Google AI Studio](https://aistudio.google.com/apikey) 创建并复制 `GEMINI_API_KEY`（默认模型 `gemini-3.8-flash`，遇 503 自动降级至 `gemini-3.6-flash` / `gemini-3.5-flash-lite`）。

### 3. 配置 GitHub Secrets

打开仓库页面 **Settings → Secrets and variables → Actions → Secrets → New repository secret**，添加：

| Secret 名称 | 是否必填 | 说明 |
| --- | --- | --- |
| `GEMINI_API_KEY` | 必填 | Google AI Studio 的 Gemini API Key |
| `FEISHU_WEBHOOK_URL` | 必填 | 飞书群自定义机器人的 Webhook URL |
| `FEISHU_WEBHOOK_SECRET` | 可选 | 仅当飞书机器人开启「签名校验」时填写 |

> 注：`GITHUB_TOKEN` 由 GitHub Actions 自动提供（工作流已声明 `contents: write` 用于归档 `reports/YYYY-MM-DD.md` 与 `state/releases.json`），无需手动配置。

可选 **Variables**：

| Variable 名称 | 默认值 | 说明 |
| --- | --- | --- |
| `GEMINI_MODEL` | `gemini-3.8-flash` | 使用的 Gemini 模型 ID（例如 `gemini-4-neon` / `gemini-3.5-flash-lite`） |
| `TARGET_REPOS` | `vllm-project/vllm` | 追踪的仓库列表（英文逗号分隔，如需恢复 SGLang 可填 `vllm-project/vllm,sgl-project/sglang`） |
| `LOOKBACK_HOURS` | `24` | 默认回溯小时数（每日推送默认 24h） |

### 4. 手动试跑验证

1. 打开仓库的 **Actions** 页面 → 选择 **vLLM Daily Monitor & Digest**。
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
