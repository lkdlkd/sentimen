/**
 * src/crawler/comments.js
 * Logic fetch comments và replies cho từng video TikTok.
 */

const { crawlState, broadcast } = require("../state");

/**
 * Trích username từ profile URL.
 * vd: https://www.tiktok.com/@abc → @abc
 */
function extractUsername(profileUrl) {
  const m = profileUrl.match(/tiktok\.com\/@([^/?#]+)/);
  return m ? `@${m[1]}` : "@user";
}

/**
 * Mở trang video, lắng nghe API comment/reply, cuộn để lấy toàn bộ comment.
 */
async function fetchOneVideoComments(context, v, commentMap, cfg, idx, total, username) {
  const videoUrl = `https://www.tiktok.com/${username}/video/${v.videoId}`;
  const page = await context.newPage();

  try {
    let lastCommentTime = Date.now();

    const handler = async (response) => {
      const url = response.url();
      // Chỉ lấy comment gốc, bỏ qua reply
      if (!url.includes("/api/comment/list/") || url.includes("/api/comment/list/reply/")) return;
      try {
        const json     = await response.json();
        const comments = json?.comments ?? [];
        if (comments.length === 0) return;

        const awemeId = new URL(url).searchParams.get("aweme_id") ?? v.videoId;
        if (!commentMap[awemeId]) commentMap[awemeId] = [];
        comments.forEach((c) => {
          if (commentMap[awemeId].some((x) => x.cid === (c.cid ?? c.id))) return;
          commentMap[awemeId].push({
            cid:      c.cid ?? c.id ?? "",
            text:     c.text ?? "",
            nickname: c.user?.nickname ?? "",
            likes:    Number(c.digg_count ?? 0),
            time:     c.create_time ?? 0,
          });
        });
        lastCommentTime = Date.now();
      } catch { /**/ }
    };

    page.on("response", handler);
    await page.goto(videoUrl, { waitUntil: "domcontentloaded", timeout: 25000 });

    // Chờ batch đầu tiên (tối đa 12s)
    const waitFirst = Date.now();
    while ((commentMap[v.videoId] ?? []).length === 0 && Date.now() - waitFirst < 12000) {
      await page.waitForTimeout(500);
    }

    // Nếu chưa có comment, thử click icon mở panel
    if ((commentMap[v.videoId] ?? []).length === 0) {
      const commentSelectors = [
        '[data-e2e="comment-icon"]',
        '[data-e2e="browse-comment-icon"]',
        '[data-e2e="video-comment"]',
        'button[aria-label*="comment" i]',
        '[class*="CommentIconWrapper"]',
        '[class*="comment-icon"]',
      ];
      for (const sel of commentSelectors) {
        try {
          const el = await page.$(sel);
          if (el) {
            await el.scrollIntoViewIfNeeded();
            await el.click({ force: true });
            await page.waitForTimeout(3000);
            break;
          }
        } catch { /**/ }
      }
    }

    // Cuộn đến khi không còn comment mới
    let noNewRounds = 0;
    let pagesFetched = 0;
    while (true) {
      if (crawlState.stopRequested) break;
      if (cfg.maxCommentPages > 0 && pagesFetched >= cfg.maxCommentPages) break;
      const prevCount           = (commentMap[v.videoId] ?? []).length;
      const prevLastCommentTime = lastCommentTime;


      await page.evaluate(() => {
        const sels = [
          '[data-e2e="comment-list"]',
          '[class*="DivCommentListContainer"]',
          '[class*="CommentListContainer"]',
          '[class*="comment-list-container"]',
          '[class*="CommentList"]',
        ];
        let target = null;
        for (const s of sels) {
          const el = document.querySelector(s);
          if (el && el.scrollHeight > el.clientHeight) { target = el; break; }
        }
        if (!target) {
          const midX = window.innerWidth / 2;
          for (const el of document.querySelectorAll('*')) {
            const ov = window.getComputedStyle(el).overflowY;
            if ((ov === 'auto' || ov === 'scroll') && el.scrollHeight > el.clientHeight + 100) {
              const r = el.getBoundingClientRect();
              if (r.left > midX && r.width > 100 && r.height > 200) { target = el; break; }
            }
          }
        }
        if (target) {
          for (let i = 0; i < 5; i++) {
            target.dispatchEvent(new WheelEvent('wheel', { deltaY: 500, deltaMode: 0, bubbles: true, cancelable: true }));
          }
          const last = target.lastElementChild;
          if (last) last.scrollIntoView({ block: 'end' });
          return true;
        }
        return false;
      });

      const waitScroll = Date.now();
      while (lastCommentTime === prevLastCommentTime && Date.now() - waitScroll < 5000) {
        await page.waitForTimeout(300);
      }
      await page.waitForTimeout(800);

      pagesFetched++;
      if ((commentMap[v.videoId] ?? []).length === prevCount) {
        noNewRounds++;
        if (noNewRounds >= 5) break;
      } else {
        noNewRounds = 0;
      }
    }

    const count = (commentMap[v.videoId] ?? []).length;
    broadcast(`  [${idx}/${total}] ${v.videoId.slice(-8)} → ${count} comments`);
  } catch (err) {
    broadcast(`  [${idx}/${total}] ${v.videoId.slice(-8)} → Lỗi: ${err.message.slice(0, 60)}`, "warn");
  } finally {
    await page.close();
  }
}

/**
 * Worker pool: chạy N luồng song song để fetch comments cho nhiều video.
 */
async function fetchCommentsForVideos(context, videos, commentMap, cfg) {
  if (!cfg.fetchComments || videos.length === 0) return;

  const targets     = cfg.commentCount > 0 ? videos.slice(0, cfg.commentCount) : videos;
  const concurrency = Math.max(1, Math.min(cfg.commentConcurrency ?? 3, 8));
  const username    = extractUsername(cfg.profile);
  broadcast(`💬 Bắt đầu lấy comments: ${targets.length}/${videos.length} video, ${concurrency} luồng song song (user: ${username})`, "info");

  let cursor = 0;
  const total = targets.length;

  async function worker() {
    while (true) {
      if (crawlState.stopRequested) break;
      const idx = cursor++;
      if (idx >= total) break;
      await fetchOneVideoComments(context, targets[idx], commentMap, cfg, idx + 1, total, username);
    }
  }

  await Promise.all(Array.from({ length: concurrency }, () => worker()));

  const fetched = targets.filter((v) => (commentMap[v.videoId]?.length ?? 0) > 0).length;
  broadcast(`✅ Xong comments: ${fetched}/${total} video có comment.`, "success");
}

module.exports = { extractUsername, fetchCommentsForVideos };
