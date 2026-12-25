/**
 * Google Apps Script 定时触发器 -> GitHub Actions (workflow_dispatch)
 * 仓库: Tarrei/llm-community-digest
 *
 * 彻底绕开 GitHub Actions 自带 cron 限流与静默丢单问题：
 * 1. triggerPrDigest()      -> 每天北京时间 10:15 触发，自动判断周一/周三/周五并调用 daily_digest.yml（消息 2 · 蓝色 PR 卡片）
 * 2. triggerHourlyMonitor() -> 每 1 小时触发一次，调用 hourly_monitor.yml（消息 1 橙色发版卡片 + 消息 3 紫色官方博客卡片）
 *
 * ==================== 3 步快速启用 ====================
 * 1. 打开 https://script.google.com -> 新建项目，将本文件全部内容粘贴覆盖到 Code.gs 并保存。
 * 2. 点击左侧「项目设置（齿轮图标）」->「脚本属性」->「添加脚本属性」：
 *      属性名: GITHUB_PAT
 *      值:     你的 GitHub Fine-grained PAT（仅需授权本仓 Tarrei/llm-community-digest 的 Actions: Read and write 权限）
 * 3. 回到编辑器顶部函数下拉框，选择 `installTriggers` 点击「运行」（首次需授权 Google 账号），即可生效！
 *    可选：选择 `testPrDigestNow` 点击「运行」立即验证连通性并触发一次 PR 精选。
 */

const CONFIG = {
  OWNER: 'Tarrei',
  REPO: 'llm-community-digest',
  REF: 'main',
  TIMEZONE: 'Asia/Shanghai',

  // PR 精选触发配置：北京时间周一(1)、周三(3)、周五(5) 10:15
  PR_WORKFLOW_FILE: 'daily_digest.yml',
  PR_WEEKDAYS: [1, 3, 5], // ISO weekday: 1=周一, 2=周二, ..., 7=周日
  PR_HOUR: 10,
  PR_MINUTE: 15,

  // 每小时发版 + 官方博客监控触发配置（设为 false 可关闭每小时触发）
  ENABLE_HOURLY_MONITOR: true,
  HOURLY_WORKFLOW_FILE: 'hourly_monitor.yml',
  HOURLY_INTERVAL_HOURS: 1,
};

/**
 * 一键安装（或重置）定时触发器：
 * - 每天北京时间 10:15 检查周一/周三/周五并触发 PR 精选
 * - 每 1 小时触发发版与官方博客监控
 */
function installTriggers() {
  // 校验 Token 是否已配置，避免装完触发器后才发现漏配
  getGitHubToken_();

  removeAllTriggers();

  // 1. 每天北京时间 10:15 触发（由 triggerPrDigest 内部判断周一/三/五）
  ScriptApp.newTrigger('triggerPrDigest')
    .timeBased()
    .atHour(CONFIG.PR_HOUR)
    .nearMinute(CONFIG.PR_MINUTE)
    .everyDays(1)
    .inTimezone(CONFIG.TIMEZONE)
    .create();

  Logger.log(
    '已安装 PR 精选触发器: 每天 %s %02d:%02d（仅周一/周三/周五执行 %s）',
    CONFIG.TIMEZONE,
    CONFIG.PR_HOUR,
    CONFIG.PR_MINUTE,
    CONFIG.PR_WORKFLOW_FILE
  );

  // 2. 每小时触发一次发版与官方博客监控
  if (CONFIG.ENABLE_HOURLY_MONITOR) {
    ScriptApp.newTrigger('triggerHourlyMonitor')
      .timeBased()
      .everyHours(CONFIG.HOURLY_INTERVAL_HOURS)
      .create();

    Logger.log(
      '已安装每小时监控触发器: 每 %d 小时执行 %s',
      CONFIG.HOURLY_INTERVAL_HOURS,
      CONFIG.HOURLY_WORKFLOW_FILE
    );
  }
}

/**
 * 定时回调：仅在北京时间周一/周三/周五触发 CUDA PR 精选（带幂等防重）
 */
function triggerPrDigest() {
  const now = new Date();
  const isoWeekday = Number(Utilities.formatDate(now, CONFIG.TIMEZONE, 'u')); // 1=Mon..7=Sun
  const localStamp = Utilities.formatDate(now, CONFIG.TIMEZONE, 'yyyy-MM-dd HH:mm:ss');

  if (CONFIG.PR_WEEKDAYS.indexOf(isoWeekday) === -1) {
    Logger.log('[%s] 今天是周%d，非周一/周三/周五，跳过 PR 精选触发。', localStamp, isoWeekday);
    return;
  }

  Logger.log('[%s] 命中周%d 定时窗口，开始触发 %s ...', localStamp, isoWeekday, CONFIG.PR_WORKFLOW_FILE);
  dispatchGitHubWorkflow_(CONFIG.PR_WORKFLOW_FILE, {
    lookback_hours: 'auto',
    skip_if_exists: 'true',
    dry_run: 'false',
    no_llm: 'false',
  });
}

/**
 * 定时回调：每小时触发 vLLM 发版监控 & 官方博客解读
 */
function triggerHourlyMonitor() {
  const localStamp = Utilities.formatDate(new Date(), CONFIG.TIMEZONE, 'yyyy-MM-dd HH:mm:ss');
  Logger.log('[%s] 开始触发 %s ...', localStamp, CONFIG.HOURLY_WORKFLOW_FILE);
  dispatchGitHubWorkflow_(CONFIG.HOURLY_WORKFLOW_FILE, {
    run_release_check: 'true',
    run_blog_check: 'true',
    force_release_notify: 'false',
    force_blog_notify: 'false',
    include_prerelease: 'false',
    dry_run: 'false',
    no_llm: 'false',
  });
}

/**
 * 手动测试函数：立即触发一次 PR 精选（不跳过已存在报告，便于验证配置并直接推送）
 */
function testPrDigestNow() {
  dispatchGitHubWorkflow_(CONFIG.PR_WORKFLOW_FILE, {
    lookback_hours: 'auto',
    skip_if_exists: 'false',
    dry_run: 'false',
    no_llm: 'false',
  });
}

/**
 * 手动测试函数：立即触发一次发版与官方博客检查（无新版本/新博客时不会刷屏）
 */
function testHourlyMonitorNow() {
  triggerHourlyMonitor();
}

/**
 * 清除当前项目下所有已安装的定时触发器
 */
function removeAllTriggers() {
  const triggers = ScriptApp.getProjectTriggers();
  for (let i = 0; i < triggers.length; i++) {
    ScriptApp.deleteTrigger(triggers[i]);
  }
  Logger.log('已清理旧触发器数量: %d', triggers.length);
}

/**
 * 读取脚本属性中的 GITHUB_PAT
 */
function getGitHubToken_() {
  const token = PropertiesService.getScriptProperties().getProperty('GITHUB_PAT');
  if (!token || !token.trim()) {
    throw new Error(
      '未配置脚本属性 GITHUB_PAT！请前往「项目设置 -> 脚本属性」添加 GITHUB_PAT（GitHub Fine-grained PAT，需本仓 Actions: Read and write 权限）。'
    );
  }
  return token.trim();
}

/**
 * 调用 GitHub Actions workflow_dispatch API（含 3 次瞬时错误重试）
 */
function dispatchGitHubWorkflow_(workflowFile, inputs) {
  const token = getGitHubToken_();
  const url =
    'https://api.github.com/repos/' +
    CONFIG.OWNER +
    '/' +
    CONFIG.REPO +
    '/actions/workflows/' +
    encodeURIComponent(workflowFile) +
    '/dispatches';

  const payload = {
    ref: CONFIG.REF,
    inputs: inputs || {},
  };

  const options = {
    method: 'post',
    contentType: 'application/json',
    headers: {
      Authorization: 'Bearer ' + token,
      Accept: 'application/vnd.github+json',
      'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'llm-community-digest-gas-trigger/1.0',
    },
    payload: JSON.stringify(payload),
    muteHttpExceptions: true,
  };

  let lastErr = null;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const resp = UrlFetchApp.fetch(url, options);
      const code = resp.getResponseCode();
      if (code === 204) {
        Logger.log('成功触发 %s (HTTP 204), inputs=%s', workflowFile, JSON.stringify(inputs));
        return;
      }
      const body = resp.getContentText();
      if (code >= 500 || code === 429) {
        lastErr = 'HTTP ' + code + ': ' + body;
        Logger.log('触发 %s 遇瞬时错误 (尝试 %d/3): %s', workflowFile, attempt, lastErr);
        Utilities.sleep(attempt * 3000);
        continue;
      }
      throw new Error('GitHub API 拒绝触发 ' + workflowFile + ' (HTTP ' + code + '): ' + body);
    } catch (e) {
      lastErr = String(e);
      if (attempt < 3 && lastErr.indexOf('GitHub API 拒绝触发') === -1) {
        Logger.log('网络异常 (尝试 %d/3): %s', attempt, lastErr);
        Utilities.sleep(attempt * 3000);
        continue;
      }
      throw e;
    }
  }

  throw new Error('触发 ' + workflowFile + ' 在 3 次尝试后仍失败: ' + lastErr);
}
