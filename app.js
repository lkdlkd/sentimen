/**
 * dashboard.js – Entry point
 *
 * Chạy: node dashboard.js
 * Mở:  http://localhost:3000
 */

require("dotenv").config();

const express = require("express");
const path = require("path");

const app = express();
const PORT = 5009;

app.use(express.json());

// Phục vụ React build từ client/dist/ (ưu tiên trước)
app.use(express.static(path.join(__dirname, "client", "dist")));

// Phục vụ file tĩnh legacy (analyze.html) cho backward compat
app.use(express.static(path.join(__dirname, "src", "public")));

// Các module route theo chức năng
app.use("/crawl", require("./src/routes/crawl"));
app.use("/analysis", require("./src/routes/analysis"));
app.use(require("./src/routes/data"));

// SPA fallback: mọi route khác trả về React index.html

app.listen(PORT, () => {
  console.log(`\nTikTok Crawler Dashboard (React)`);
  console.log(`Mở trình duyệt: http://localhost:${PORT}\n`);
});
