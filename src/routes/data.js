/**
 * src/routes/data.js
 * Routes: lấy dữ liệu JSON và download CSV.
 */

const express = require("express");
const fs      = require("fs");
const path    = require("path");

const router      = express.Router();
const ROOT        = path.join(__dirname, "..", "..");
const OUTPUT_JSON = path.join(ROOT, "videos_api.json");

// GET /data – trả về toàn bộ JSON đã crawl
router.get("/data", (req, res) => {
  if (!fs.existsSync(OUTPUT_JSON)) return res.json({ videos: [], total: {} });
  res.json(JSON.parse(fs.readFileSync(OUTPUT_JSON, "utf8")));
});

module.exports = router;
