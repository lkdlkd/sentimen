/**
 * src/crawler/index.js
 * Hàm runCrawler: điều phối toàn bộ quá trình crawl TikTok.
 */

const { chromium } = require("playwright");
const fs           = require("fs");
const path         = require("path");
const { crawlState, broadcast }         = require("../state");
const { extractUsername, fetchCommentsForVideos } = require("./comments");

const ROOT        = path.join(__dirname, "..", "..");
const OUTPUT_JSON = path.join(ROOT, "videos_api.json");
const OUTPUT_TXT  = path.join(ROOT, "videos.txt");

async function runCrawler(cfg) {
  crawlState.running      = true;
  crawlState.stopRequested = false;
  crawlState.lastLog       = [];

  // Tạo thư mục riêng cho mỗi lần chạy
  const ts     = new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);
  const runDir = path.join(ROOT, "runs", ts);
  fs.mkdirSync(runDir, { recursive: true });

  const OUTPUT_JSON_RUN = path.join(runDir, "videos_api.json");
  const OUTPUT_TXT_RUN  = path.join(runDir, "videos.txt");
  const OUTPUT_CSV_RUN  = path.join(runDir, "videos.csv");
  const OUTPUT_CMT_RUN  = path.join(runDir, "comments.csv");

  broadcast(`🚀 Bắt đầu crawl: ${cfg.profile}`, "info");
  broadcast(`🖥️ Chế độ: ${cfg.headless ? "Headless (ẩn)" : "Hiện browser"}`, "info");
  broadcast(`📁 Thư mục lưu: runs/${ts}`, "info");

  const browser = await chromium.launch({
    headless: cfg.headless,
    args: ["--no-sandbox", "--disable-blink-features=AutomationControlled","--start-maximized"],
  });

  try {
    const context = await browser.newContext({
      userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36",
      locale:    "vi-VN",
      timezone:  "Asia/Saigon",
      viewport:  null,
    });

    const page       = await context.newPage();
    const allVideos  = [];
    const commentMap = {};
    let   pageCount  = 0;

    page.on("response", async (response) => {
      const url = response.url();

      if (url.includes("/api/post/item_list/") || url.includes("/api/creator/item_list/")) {
        try {
          const json  = await response.json();
          const items = json?.itemList ?? json?.data?.itemList ?? [];
          if (items.length === 0) return;
          pageCount++;
          broadcast(`📦 Trang #${pageCount}: ${items.length} video`, "info");
          items.forEach((item) => {
            const stats = item.stats ?? {};
            allVideos.push({
              videoId:     item.id,
              desc:        item.desc ?? "",
              views:       Number(stats.playCount    ?? 0),
              likes:       Number(stats.diggCount    ?? 0),
              comments:    Number(stats.commentCount ?? 0),
              shares:      Number(stats.shareCount   ?? 0),
              collects:    Number(stats.collectCount ?? 0),
              createTime:  item.createTime ?? 0,
              commentList: [],
            });
          });
          broadcast(`   ↳ Tổng tạm: ${allVideos.length} video`);
        } catch { /**/ }
        return;
      }

      if (url.includes("/api/comment/list/") && !url.includes("/api/comment/list/reply/")) {
        try {
          const json     = await response.json();
          const comments = json?.comments ?? [];
          if (comments.length === 0) return;
          const awemeId = new URL(url).searchParams.get("aweme_id");
          if (!awemeId) return;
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
          broadcast(`   💬 Video ${awemeId}: +${comments.length} comment`);
        } catch { /**/ }
      }
    });

    broadcast(`🌐 Đang mở: ${cfg.profile}`);
    await page.goto(cfg.profile, { waitUntil: "domcontentloaded", timeout: 30000 });

    try {
      await page.waitForSelector('[data-e2e="user-post-item"]', { timeout: 15000 });
      broadcast("✅ Trang đã tải xong, bắt đầu cuộn...", "success");
    } catch {
      broadcast("⚠️ Không tìm thấy lưới video (trang private hoặc không có video)", "warn");
    }

    let prevVideoCount = 0;
    let noNewCount     = 0;

    for (let scroll = 0; scroll < cfg.maxPages * 3; scroll++) {
      if (crawlState.stopRequested) {
        broadcast("🛑 Đã dừng theo yêu cầu.", "warn");
        break;
      }
      await page.evaluate(() => window.scrollBy(0, window.innerHeight * 2));
      await page.waitForTimeout(cfg.scrollDelay);

      if (pageCount >= cfg.maxPages) {
        broadcast(`⛔ Đã đạt giới hạn ${cfg.maxPages} trang API.`, "warn");
        break;
      }
      if (allVideos.length === prevVideoCount) {
        noNewCount++;
        if (noNewCount >= 5) {
          broadcast("📭 Không còn video mới sau 5 lần cuộn. Dừng.", "warn");
          break;
        }
      } else {
        noNewCount     = 0;
        prevVideoCount = allVideos.length;
      }
    }

    if (cfg.fetchComments) {
      await fetchCommentsForVideos(context, allVideos, commentMap, cfg);
    }

    allVideos.forEach((v) => {
      if (commentMap[v.videoId]) v.commentList = commentMap[v.videoId];
    });

    const unique = [...new Map(allVideos.map((v) => [v.videoId, v])).values()];

    const total = unique.reduce(
      (acc, v) => ({
        views:    acc.views    + v.views,
        likes:    acc.likes    + v.likes,
        comments: acc.comments + v.comments,
        shares:   acc.shares   + v.shares,
        collects: acc.collects + v.collects,
      }),
      { views: 0, likes: 0, comments: 0, shares: 0, collects: 0 }
    );

    const totalCommentsCrawled = unique.reduce((s, v) => s + (v.commentList?.length ?? 0), 0);

    broadcast(`\n========== KẾT QUẢ ==========`, "info");
    broadcast(`✅ Tổng video: ${unique.length}`, "success");
    broadcast(`👁 Lượt xem: ${total.views.toLocaleString()}`, "success");
    broadcast(`❤️ Thích: ${total.likes.toLocaleString()}`, "success");
    broadcast(`💬 Bình luận: ${total.comments.toLocaleString()}`, "success");
    broadcast(`🔗 Chia sẻ: ${total.shares.toLocaleString()}`, "success");
    broadcast(`📌 Lưu: ${total.collects.toLocaleString()}`, "success");
    broadcast(`💬 Comment đã crawl: ${totalCommentsCrawled.toLocaleString()}`, "success");

    // ── Lưu TXT ──
    const lines = unique.map((v) => {
      const header = `ID: ${v.videoId} | Xem: ${v.views} | Thích: ${v.likes} | Bình luận: ${v.comments} | Chia sẻ: ${v.shares} | Lưu: ${v.collects} | Mô tả: ${v.desc}`;
      if (!v.commentList || v.commentList.length === 0) return header;
      const cmts = v.commentList.map((c, i) =>
        `    [${i + 1}] ${c.nickname}: ${c.text} (❤️ ${c.likes})`
      ).join("\n");
      return `${header}\n  💬 Comments (${v.commentList.length}):\n${cmts}`;
    });
    lines.push("", "===== TỔNG HỢP =====",
      `Video: ${unique.length}`, `Xem: ${total.views}`, `Thích: ${total.likes}`,
      `Bình luận: ${total.comments}`, `Chia sẻ: ${total.shares}`, `Lưu: ${total.collects}`
    );
    fs.writeFileSync(OUTPUT_TXT_RUN, lines.join("\n"), "utf8");
    fs.writeFileSync(OUTPUT_TXT,     lines.join("\n"), "utf8");

    // ── Lưu JSON ──
    const result = { crawledAt: new Date().toISOString(), profile: cfg.profile, total, totalCommentsCrawled, videos: unique };
    fs.writeFileSync(OUTPUT_JSON_RUN, JSON.stringify(result, null, 2), "utf8");
    fs.writeFileSync(OUTPUT_JSON,     JSON.stringify(result, null, 2), "utf8");

    // ── Xuất videos.csv ──
    const BOM       = "\uFEFF";
    const csvHeader = "videoId,desc,views,likes,comments,shares,collects,commentCount,nội dung cmt,createTime,videoUrl";
    const csvRows   = unique.map((v) => {
      const cmtContent = (v.commentList ?? [])
        .map((c) => `${c.nickname}: ${c.text}`)
        .join(" | ")
        .replace(/"/g, '""');
      return [
        v.videoId,
        `"${(v.desc ?? "").replace(/"/g, '""')}"`,
        v.views, v.likes, v.comments, v.shares, v.collects,
        v.commentList?.length ?? 0,
        `"${cmtContent}"`,
        v.createTime ? new Date(v.createTime * 1000).toISOString().slice(0, 10) : "",
        `https://www.tiktok.com/${extractUsername(cfg.profile)}/video/${v.videoId}`,
      ].join(",");
    });
    const csvContent = BOM + [csvHeader, ...csvRows].join("\n");
    fs.writeFileSync(OUTPUT_CSV_RUN,              csvContent, "utf8");
    fs.writeFileSync(path.join(ROOT, "videos.csv"), csvContent, "utf8");

    // ── Xuất comments.csv ──
    const cmtHeader = "videoId,desc,cid,nickname,text,likes,time";
    const cmtRows   = [];
    unique.forEach((v) => {
      (v.commentList ?? []).forEach((c) => {
        cmtRows.push([
          v.videoId,
          `"${(v.desc ?? "").slice(0, 60).replace(/"/g, '""')}"`,
          c.cid,
          `"${(c.nickname ?? "").replace(/"/g, '""')}"`,
          `"${(c.text ?? "").replace(/"/g, '""')}"`,
          c.likes,
          c.time ? new Date(c.time * 1000).toISOString().slice(0, 10) : "",
        ].join(","));
      });
    });
    const cmtContent = BOM + [cmtHeader, ...cmtRows].join("\n");
    fs.writeFileSync(OUTPUT_CMT_RUN,                cmtContent, "utf8");
    fs.writeFileSync(path.join(ROOT, "comments.csv"), cmtContent, "utf8");

    broadcast(`📊 Đã xuất videos.csv (${unique.length} dòng) và comments.csv (${cmtRows.length} dòng) → runs/${ts}`, "success");
    broadcast(`💾 Đã lưu ${unique.length} video.`, "success");
    broadcast("DONE", "done");

    crawlState.running = false;
    return result;
  } finally {
    try { await browser.close(); } catch { /**/ }
  }
}

module.exports = { runCrawler };
