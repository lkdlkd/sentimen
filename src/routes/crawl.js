/**
 * src/routes/crawl.js
 * Routes điều khiển crawler: start, stop, stream (SSE), status.
 */

const express = require("express");
const { crawlState, broadcast } = require("../state");
const { runCrawler }            = require("../crawler/index");

const router = express.Router();

// GET /crawl/stream – SSE realtime log
router.get("/stream", (req, res) => {
  res.setHeader("Content-Type",  "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection",    "keep-alive");
  res.flushHeaders();

  // Gửi lại log cũ ngay khi client kết nối
  crawlState.lastLog.forEach((entry) => {
    res.write(`data: ${JSON.stringify(entry)}\n\n`);
  });

  crawlState.clients.push(res);
  req.on("close", () => {
    crawlState.clients = crawlState.clients.filter((c) => c !== res);
  });
});

// POST /crawl/start – bắt đầu crawl
router.post("/start", async (req, res) => {
  if (crawlState.running) {
    return res.status(409).json({ error: "Crawler đang chạy rồi." });
  }

  const cfg = {
    profile:             req.body.profile             || "https://www.tiktok.com/@travinhuniversity",
    maxPages:            Number(req.body.maxPages            ?? 20),
    scrollDelay:         Number(req.body.scrollDelay          ?? 2000),
    headless:            req.body.headless === true || req.body.headless === "true",
    fetchComments:       req.body.fetchComments !== false && req.body.fetchComments !== "false",
    commentCount:        Number(req.body.commentCount        ?? 0),
    maxCommentPages:     Number(req.body.maxCommentPages      ?? 0),
    commentConcurrency:  Number(req.body.commentConcurrency  ?? 3),
  };

  res.json({ status: "started", cfg });

  runCrawler(cfg).catch((err) => {
    broadcast(`❌ Lỗi nghiêm trọng: ${err.message}`, "error");
    crawlState.running = false;
  });
});

// POST /crawl/stop – dừng crawler
router.post("/stop", (req, res) => {
  if (!crawlState.running) {
    return res.status(409).json({ error: "Crawler không đang chạy." });
  }
  crawlState.stopRequested = true;
  broadcast("🛑 Yêu cầu dừng đã được gửi...", "warn");
  res.json({ status: "stopping" });
});

// GET /crawl/status – trạng thái hiện tại
router.get("/status", (req, res) => {
  res.json({ running: crawlState.running });
});

module.exports = router;
