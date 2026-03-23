/**
 * src/routes/analysis.js
 * Routes phân tích dữ liệu: /analysis/*
 */

const express = require("express");
const fs = require("fs");
const path = require("path");

const router = express.Router();
const OUTPUT_JSON = path.join(__dirname, "..", "..", "videos_api.json");

// ── Helpers ──────────────────────────────────────────────────

function loadVideos() {
  if (!fs.existsSync(OUTPUT_JSON)) return [];
  const raw = JSON.parse(fs.readFileSync(OUTPUT_JSON, "utf8"));
  return (raw.videos ?? []).map((v) => {
    const views = v.views || 0;
    const engagement_rate = views > 0
      ? +((v.likes + v.comments + v.shares) / views * 100).toFixed(2)
      : 0;
    const createTime = v.createTime
      ? new Date(v.createTime < 1e12 ? v.createTime * 1000 : v.createTime)
      : null;
    return { ...v, views, engagement_rate, createTime };
  });
}

function pearson(xs, ys) {
  const n = xs.length;
  if (n === 0) return 0;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0, sx = 0, sy = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    sx += dx * dx;
    sy += dy * dy;
  }
  return sx && sy ? +(num / Math.sqrt(sx * sy)).toFixed(4) : 0;
}

// ── Routes ───────────────────────────────────────────────────

// GET /analysis/top-videos?metric=views&limit=10
router.get("/top-videos", (req, res) => {
  const videos = loadVideos();
  if (!videos.length) return res.json({ error: "Chưa có dữ liệu" });
  const metric = ["views", "likes", "shares", "comments", "collects", "engagement_rate"]
    .includes(req.query.metric) ? req.query.metric : "views";
  const limit = Math.min(Number(req.query.limit || 10), 50);
  const top = [...videos]
    .sort((a, b) => b[metric] - a[metric])
    .slice(0, limit)
    .map((v) => ({
      videoId: v.videoId,
      desc: v.desc?.slice(0, 100),
      videoUrl: v.videoUrl,
      views: v.views,
      likes: v.likes,
      comments: v.comments,
      shares: v.shares,
      collects: v.collects,
      engagement_rate: v.engagement_rate,
      createTime: v.createTime,
    }));
  res.json({ metric, limit, data: top });
});

// GET /analysis/comments/keywords?limit=30
router.get("/comments/keywords", (req, res) => {
  const videos = loadVideos();
  if (!videos.length) return res.json({ error: "Chưa có dữ liệu" });
  const limit = Math.min(Number(req.query.limit || 30), 100);

  const VI_STOPWORDS = new Set([
    "là", "và", "của", "có", "cho", "đến", "với", "các", "được", "trong", "không", "này",
    "một", "đã", "đây", "để", "những", "như", "hay", "khi", "hơn", "nếu", "mà", "thì",
    "rất", "quá", "vậy", "lại", "bạn", "mình", "ạ", "nha", "nè", "ơi", "ôi", "á", "ề",
    "hả", "anh", "chị", "em", "con", "thôi", "hí", "huhu", "hihi", "hehe", "kkk",
    "lên", "về", "ra", "vào", "đi", "lấy", "theo", "từ", "tôi", "tui", "hh", "nào",
    "cũng", "còn", "vì", "hết", "người", "năm", "trường", "đại", "học", "trà", "vinh",
    "tvu", "ừ", "oke", "ok", "uh", "à", "thế", "ê", "nha", "nhé", "ha", "vv", "ư",
    // Mở rộng: từ trung tính thường bị nhầm là keyword cảm xúc
    "mấy", "ai", "bên", "phòng", "ngày", "tiên", "luôn", "shop", "đóng", "phí", "tiền",
    "nx", "hong", "hok", "kh", "ko", "dc", "đc", "cx", "cg", "bt", "mn", "ng",
    "làm", "đến", "mua", "bán", "gửi", "nhận", "xem", "nghe", "nói", "hỏi", "biết",
    "thấy", "nghĩ", "muốn", "cần", "dùng", "chơi", "mở", "đăng", "sinh", "viên",
    "lớp", "môn", "thầy", "cô", "giờ", "hôm", "tuần", "tháng", "bọn", "đứa",
  ]);

  const freq = {};
  for (const v of videos) {
    const allText = (v.commentList || []).map((c) => c.text || "").join(" ");
    const words = allText.toLowerCase().match(/[a-zàáâãèéêìíòóôõùúýăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]{2,}/gu) || [];
    for (const w of words) {
      if (!VI_STOPWORDS.has(w)) freq[w] = (freq[w] || 0) + 1;
    }
  }

  const POS_KW = ["tự hào", "hay", "đẹp", "tuyệt", "giỏi", "chúc mừng", "iu", "yêu", "thương", "ngưỡng mộ", "xuất sắc", "vui", "thích"];
  const NEG_KW = ["buồn", "chán", "dở", "tệ", "thất vọng", "xấu", "không hay", "phí"];
  const allCmt = videos.flatMap((v) => (v.commentList || []).map((c) => c.text || "")).join(" ").toLowerCase();
  const posCount = POS_KW.reduce((a, kw) => a + (allCmt.split(kw).length - 1), 0);
  const negCount = NEG_KW.reduce((a, kw) => a + (allCmt.split(kw).length - 1), 0);

  const topWords = Object.entries(freq)
    .sort(([, a], [, b]) => b - a)
    .slice(0, limit)
    .map(([word, count]) => ({ word, count }));

  res.json({
    topWords,
    sentiment: { positive: posCount, negative: negCount, positiveKeywords: POS_KW, negativeKeywords: NEG_KW },
  });
});

// GET /analysis/top-commenters?limit=20 – top người comment nhiều nhất
router.get("/top-commenters", (req, res) => {
  const videos = loadVideos();
  if (!videos.length) return res.json({ error: "Chưa có dữ liệu" });
  const limit = Math.min(Number(req.query.limit || 20), 100);

  const freq = {}, likes = {};
  for (const v of videos) {
    for (const c of (v.commentList || [])) {
      const nick = c.nickname || "Ẩn danh";
      freq[nick] = (freq[nick] || 0) + 1;
      likes[nick] = (likes[nick] || 0) + (c.likes || 0);
    }
  }

  const data = Object.entries(freq)
    .map(([nickname, count]) => ({ nickname, count, totalLikes: likes[nickname] || 0 }))
    .sort((a, b) => b.count - a.count)
    .slice(0, limit);
  res.json({ data });
});

// GET /analysis/comments/top-liked?limit=15 – top comment được like nhiều nhất
router.get("/comments/top-liked", (req, res) => {
  const videos = loadVideos();
  if (!videos.length) return res.json({ error: "Chưa có dữ liệu" });
  const limit = Math.min(Number(req.query.limit || 15), 50);

  const all = [];
  for (const v of videos) {
    for (const c of (v.commentList || [])) {
      if ((c.likes || 0) > 0) all.push({ ...c, videoId: v.videoId, videoDesc: (v.desc || "").slice(0, 60) });
    }
  }
  all.sort((a, b) => b.likes - a.likes);
  res.json({ data: all.slice(0, limit) });
});

// ── Sentiment Analysis ───────────────────────────────────────

const POSITIVE_WORDS = new Set([
  // Khen ngợi / tích cực chung
  "hay", "đẹp", "tuyệt", "xuất sắc", "tốt", "giỏi", "pro", "đỉnh", "siêu", "xịn",
  "ngầu", "chất", "thần thánh", "tuyệt vời", "hoàn hảo", "hết ý", "oke", "ok",
  "chuẩn", "đẳng cấp", "thần thái", "đáng giá", "đáng tiền", "đáng xem",
  // Khen ngoại hình / tính cách (từ data thực tế)
  "đẹp trai", "dep trai", "xinh đẹp", "đẹp quá", "đẹp vậy", "đẹp xỉu",
  "hiền", "phúc hậu", "dịu dàng", "đáng iu", "khí chất",
  // Gen Z – ấn tượng mạnh (data: "trời trời t xỉu bây ơi", "đẹp trai quá z😭")
  "xỉu", "xỉu luôn", "xỉu bây", "sốc", "choáng váng",
  // Từ địa phương miền Tây / tiếng lóng sinh viên
  "đã", "quá đã", "đã lắm", "đã hen", "ngon lành", "ngon luông", "ngon",
  "xịn xò", "xịn xò nhoa", "wuýp", "vuýp", "woa", "woah",
  "vvip", "vip luôn", "cháy", "cháy lắm",
  "sĩ liền", "nhoa", "giỏi quá", "đỉnh quá", "tươi", "tươi rói",
  "thơm phức", "bắt", "bắt lắm", "bắt trend",
  // Cảm xúc yêu thích
  "yêu", "iu", "thích", "thương", "mê", "mê mẩn", "mê tít", "cuồng", "ghiền",
  "ngưỡng mộ", "hâm mộ", "fan", "stan",
  // Hài hước / vui
  "haha", "hihi", "hehe", "lol", "vui", "cười", "buồn cười", "hài", "hài ghê",
  "funny", "cute", "dễ thương", "đáng yêu", "xinh", "xinh xắn",
  // Tự hào / cổ vũ
  "tự hào", "chúc mừng", "tuyệt quá", "cố lên", "ủng hộ", "xứng đáng",
  "xứng", "deserve", "amazing", "wow", "woww", "quá đỉnh", "quá tốt",
  "quá tự hào", "ko chọn sai", "không chọn sai", "vớt được",
  "đáng tự hào", "tốt lắm", "quá tốt luôn",
  // Chất lượng nội dung
  "chất lượng", "bổ ích", "hay quá", "thú vị", "hấp dẫn", "cuốn", "hay lắm",
  "giá trị", "ý nghĩa", "cảm ơn", "thanks", "thank you", "thx",
  "học giỏi", "giỏi giang", "xuất sắc",
  // Ấn tượng
  "ấn tượng", "choáng", "choáng ngợp", "không thể tin", "real", "thật vậy",
  "đúng rồi", "sự thật", "quá thật", "truyền cảm hứng", "inspire",
  "vẻ đẹp", "vẻ đẹp tri thức", "đầu tư",
  // Thành công / học tập
  "thành công", "đạt", "đỗ", "chiến thắng", "win", "winner", "champion",
  "vớt", "đậu", "giải nhất", "giải nhì", "trúng tuyển", "trúng thi",
  // Háo hức / mong đợi
  "háo hức", "nôn nóng", "nôn quá", "hồi hộp",
  // Hỗ trợ / tương tác
  "share", "chia sẻ", "sub", "follow", "ủng hộ", "đăng ký",
]);

const NEGATIVE_WORDS = new Set([
  // Phê bình / chỉ trích nội dung rõ ràng
  // LƯU Ý: "dở", "tệ", "kém" đã được xử lý riêng trong CONTEXT_NEG_WORDS (có ngưỡng tự chê bản thân)
  "chán", "nhạt", "thất vọng", "thất bại", "fail",
  // BỎ "không hay" vì quá mơ hồ
  "không tốt", "không đỉnh", "lỗi", "sai", "nhảm", "vớ vẩn",
  // Giận dữ / chỉ trích rõ ràng
  "tức", "bực", "chán ghét", "ghét", "ghê tởm",
  "bực bội", "khó chịu", "bực mình", "phiền",
  // Phản đối / chỉ trích
  "sai rồi", "không đúng", "dối", "giả", "fake",
  "phản đối", "không chấp nhận", "dislike", "report",
  // Tiêu cực về chủ thể
  "xấu hổ", "nhục", "đáng xấu hổ", "đáng chê", "chê bai",
  "khinh", "coi thường", "thực ra dở",
  // Thô tục / vô dụng
  "không ra gì", "vô dụng", "vứt", "bỏ đi",
]);

// Từ tiêu cực có context (xử lý riêng, không dùng flat weight)
// "xấu" cần biết đi sau ai (tự chê vs chê người/vật khác)
const CONTEXT_NEG_WORDS = new Set(["xấu", "dở", "tệ", "kém"]);

// Emoji → điểm số cảm xúc
const EMOJI_SCORES = {
  "❤️": 1.0, "😍": 1.0, "🥰": 1.0, "😘": 0.9, "💕": 0.9, "💖": 0.9,
  "💗": 0.9, "💓": 0.8, "💞": 0.8, "🔥": 0.7, "👏": 0.8, "😊": 0.7,
  "😄": 0.7, "😁": 0.7, "😂": 0.6, "🤣": 0.6, "😆": 0.6, "🥳": 0.8,
  "🎉": 0.8, "✨": 0.6, "💪": 0.7, "👍": 0.8, "🤩": 0.9, "😎": 0.7,
  "🥵": 0.5, "😋": 0.6, "🙌": 0.8, "💯": 0.9, "⭐": 0.6, "🌟": 0.7,
  "😭": -0.8, "😢": -0.7, "😡": -1.0, "😤": -0.8, "🤬": -1.0,
  "💔": -0.9, "😞": -0.7, "😔": -0.6, "😩": -0.7, "😫": -0.6,
  "🤦": -0.5, "😒": -0.6, "🙄": -0.5, "😑": -0.4, "😐": -0.1, "🙃": -0.2,
  "👎": -0.9, "🤮": -1.0, "🤢": -0.8,
};

function scoreSentiment(text) {
  if (!text) return { score: 0, confidence: 0 };
  const t = text.trim();

  // Bỏ qua: sticker
  if (t === "[nhãn dán]" || t.startsWith("[") && t.endsWith("]")) return { score: 0, confidence: 0 };

  // Bỏ qua: chỉ là @mention (tag người khác, không có nội dung)
  if (/^@\S+(\s+@\S+)*\s*$/.test(t)) return { score: 0, confidence: 0 };
  // @mention + tên ngắn ≤4 từ và không có từ cảm xúc → neutral
  if (t.startsWith("@") && t.split(/\s+/).length <= 4 && !/[!?❤️😍😭😡👍👎đỉnh hay tốt xịn]/.test(t)) return { score: 0, confidence: 0 };
  // @mention + nickname ngắn (≤3 từ) + emojis: "@Thanh Hợi Khó Chiều 😤 😞" → neutral
  // Phần sau @mention chủ yếu là nickname hiển thị, không phải bình luận thật
  if (t.startsWith("@")) {
    const _afterMention = t.replace(/^@\S+\s*/, "").trim();
    const _noEmojiWords = _afterMention
      .replace(/[\u{1F000}-\u{1FFFF}\u{2600}-\u{27BF}\uFE00-\uFEFF\u200D\uFE0F]/gu, "")
      .trim().split(/\s+/).filter(w => w.length > 0);
    if (_noEmojiWords.length <= 3) return { score: 0, confidence: 0 };
  }

  // Bỏ qua: mã lớp sinh viên (vd: DA21QDL, K2024...) đứng đầu câu
  if (/^[A-Z]{2}\d{2}[A-Z]+/.test(t)) return { score: 0, confidence: 0 };

  // Strip @mention prefix: "@ai đó nội dung thực" → chỉ phân tích phần nội dung
  // VD: "@TRÂN châu🙃 bỏ lỡ rồi 😭😭😭" → bỏ "@TRÂN" nhưng giữ "châu🙃 bỏ lỡ..."
  // Chỉ strip mention thực sự liền mạch (không có khoảng trắng trong mention)
  const strippedText = t.replace(/^@\S+\s+/, "").trim();
  const analyzeText = strippedText || t;

  const lower = analyzeText.toLowerCase()
    // chuẩn hoá typo thường gặp
    .replace(/\bquas dinh\b/g, "quá đỉnh")
    .replace(/\bngoann?\b/g, "ngoan")
    .replace(/\bwuýp|vuýp\b/g, "wuýp")
    // chuẩn hoá teen code văn nói thực tế (từ data)
    .replace(/\bxiu\b/g, "xỉu")               // "t xiu" → ấn tượng
    .replace(/\bdtrai\b|\bđtrai\b/g, "đẹp trai")  // rút gọn
    .replace(/\bdep trai\b/g, "đẹp trai")
    .replace(/\bw\b/g, "hay")
    .replace(/(?<![a-z\u00c0-\u024f\u1e00-\u1eff])l(?![a-z\u00c0-\u024f\u1e00-\u1eff])/g, "tệ")
    .replace(/\bmid\b/g, "bình thường")
    .replace(/\bfire\b/g, "đỉnh")
    .replace(/\bno cap\b/g, "")
    .replace(/\bfr\b/g, "")
    .replace(/vl|vcl|vãi/g, "")
    // chuẩn hoá slang dễ bị hiểu sai cảm xúc
    .replace(/\bnôn\s+(quá|nóng|lắm)\b/g, "háo hức")  // nôn quá = can't wait
    .replace(/\btha\s+thiết\b/g, "mong muốn")          // earnestly → neutral
    .replace(/\btrúng\s+tuyển\b|\btrúng\s+thi\b/g, "đỗ") // got accepted = positive
    .replace(/\bđã\s+quá\b|\bđã\s+lắm\b/g, "tuyệt vời"); // "đã quá" = so amazing
  // Re-assign analyzeText with emojis intact for emoji scanning
  const emojiText = analyzeText;

  // Phát hiện câu hỏi thông tin: theo rule AI → neutral dù có emoji cảm xúc
  // VD: "Có nên ở ktx ko ạ😭😭", "bao lâu ạ", "ủa sao...zậy", "cho hỏi..."
  const isQuestion = /\?/.test(t) ||
    /(có\s+nên|có\s+\S+\s+không|nên\s+\S+\s+không|làm\s+sao|như\s+thế\s+nào|ở\s+đâu|bao\s+nhiêu|bao\s+lâu|bao\s+giờ|khi\s+nào|mấy\s+giờ|tại\s+sao|ủa\s+sao|sao\s+(vậy|zậy|hả|không|ko|hong|ạ|thế|nào)|đúng\s+không|phải\s+không|cho\s+hỏi|cho\s+\S+\s+hỏi|ai\s+biết|hỏi\s+chút|hỏi\s+tí|hỏi\s+xíu|mình\s+hỏi|biết\s+không|ko\s+ạa?$|không\s+ạa?$|hả\s+ạa?$|hả$|vậy\s+ạa?$|zậy\s+ạa?$|z\s+ạa?$|sao\s+ạa?$|thế\s+ạa?$)/i.test(lower);

  // Phát hiện câu ước/mong muốn: "phải chi/giá mà/ước gì" → 😤 là sự háo hức, không phải tức giận
  // VD: "phải chi anh dạy em chơi bida 😤😤" → muốn tham gia, không tiêu cực
  const isWishful = /(phải\s+chi|giá\s+mà|giá\s+như|ước\s+gì|ước\s+chi)/i.test(lower);

  // Comment chỉ có emoji (không có chữ) → xử lý riêng
  // Dùng regex Unicode để strip emoji rồi kiểm tra còn text không
  const textWithoutEmoji = analyzeText.replace(/[\u{1F000}-\u{1FFFF}\u{2600}-\u{27BF}\u{FE00}-\u{FEFF}\u200D\uFE0F]/gu, "").replace(/\s+/g, "").trim();
  const isEmojiOnly = textWithoutEmoji.length === 0;
  if (isEmojiOnly) {
    // Emoji rõ ràng tiêu cực: 😡🤬👎💔🤮
    const hasClearNeg = ["😡", "🤬", "👎", "💔", "🤮", "🤢"].some(e => emojiText.includes(e));
    // Emoji rõ ràng tích cực: ❤️ 😍 🥰 👏 👍 🔥 💯
    const hasClearPos = ["❤️", "😍", "🥰", "👏", "💪", "👍", "🔥", "💯", "🤩", "🎉"].some(e => emojiText.includes(e));
    if (!hasClearNeg && !hasClearPos) return { score: 0, confidence: 0.2 };  // 😭😭😭 alone → neutral
    if (!hasClearNeg) return { score: 0.5, confidence: 0.4 };  // tích cực rõ, không tiêu cực
    // 😡😡😡 alone (không có 🤬👎🤮): TikTok = mock-angry/jealous → mild negative, không cực đoan
    const hasHardNeg = ["🤬", "👎", "🤮", "🤢"].some(e => emojiText.includes(e));
    if (hasClearNeg && !hasHardNeg && !hasClearPos) return { score: -0.4, confidence: 0.3 };
    // Có cả hai → tính bình thường (rơi xuống logic chính bên dưới)
  }

  // Emoji context-dependent: 😭😢🥺😩😫😤 trong Gen Z thường dùng để biểu đạt
  // lo lắng / xúc động / cảm thán / háo hức, KHÔNG nhất thiết là tiêu cực
  // → trong câu hỏi hoặc khi có từ tích cực đi kèm, giảm trọng số mạnh
  // 😤 = thường là sự quyết tâm/háo hức trong câu ước mong ("phải chi... 😤")
  const AMBIGUOUS_EMOJIS = new Set(["😭", "😢", "🥺", "😩", "😫", "😤"]);

  // Kiểm tra có từ tích cực kèm emoji cảm xúc không
  // "đẹp trai quá z😭😭😭", "ảnh đẹp v😭", "xỉu bây ơi😭"
  const hasPosContext = [...POSITIVE_WORDS].some(w => lower.includes(w)) ||
    /(xúc động|cảm động|nhớ|thương|tự hào|ấm lòng|hạnh phúc|xỉu|sốc luôn)/i.test(lower) ||
    // Love emoji cùng tồn tại với 😭 → cảm xúc tích cực ("😭❤️ trường tôi")
    ["❤️", "🥰", "😍", "💕", "💖", "💗", "💓"].some(e => emojiText.includes(e));

  // Intensifier: "rất/quá/siêu/cực kỳ" đứng trước từ cảm xúc → nhân hệ số 1.5
  const INTENSIFIER_RE = /(rất|quá|cực kỳ|siêu|cực|hết sức|thật sự|thực sự|lắm)\s*$/;
  const amplify = (word) => {
    const idx = lower.indexOf(word);
    if (idx <= 0) return 1;
    return INTENSIFIER_RE.test(lower.slice(Math.max(0, idx - 15), idx)) ? 1.5 : 1;
  };

  // ── Từ giảm cường độ: "hơi tốt", "tạm ổn", "cũng được" → nhân 0.5 ──────────
  const DOWNTONER_RE = /\b(hơi|một\s+chút|chút\s+xíu|tạm|cũng\s+được|ổn\s+thôi|được\s+thôi|tạm\s+ổn|không\s+tệ\s+lắm|bình\s+thường\s+thôi)\s*$/;
  const dampen = (word) => {
    const idx = lower.indexOf(word);
    if (idx <= 0) return 1;
    return DOWNTONER_RE.test(lower.slice(Math.max(0, idx - 30), idx)) ? 0.5 : 1;
  };

  // ── Dấu câu (Punctuation) ────────────────────────────────────────────────────
  // !!!  → nhấn mạnh cảm xúc ·  ...  → bâng khuâng / hụt hẫng ·  ???  → bực bội
  const exclamCount = (t.match(/!/g) || []).length;
  const puncAmp     = exclamCount >= 3 ? 1.4 : exclamCount >= 2 ? 1.2 : 1.0;
  const hasEllipsis = /\.{3,}|…/.test(t);
  const multiQ      = !isQuestion && (t.match(/\?/g) || []).length >= 2;
  // ALL-CAPS (≥3 ký tự hoa liên tiếp) = nhấn mạnh cảm xúc ("ĐỈNH QUÁ", "NGU VL")
  const capsCount   = (analyzeText.match(/[A-ZÀÁÂÃÈÉÊÌÍÒÓÔÕÙÚÝẮẶẦẬĂĐƠƯ]{3,}/gu) || []).length;
  const capsBoost   = capsCount >= 2 ? 1.2 : capsCount === 1 ? 1.1 : 1.0;

  // ── Cấu trúc nhượng bộ: "A nhưng B" → cảm xúc phần B là chủ đạo ─────────────
  const concMatch  = /(nhưng(?:\s+mà)?|tuy\s+nhiên|tuy\s+vậy|thế\s+nhưng|song\s+lại?)\b/i.exec(lower);
  const concIdx    = concMatch ? lower.indexOf(concMatch[0]) : -1;
  const concWeight = (word) => {
    if (concIdx < 0) return 1;
    const wIdx = lower.indexOf(word);
    return wIdx > concIdx ? 1.5 : 0.7;
  };

  let rawScore = 0, hits = 0;

  // Tính điểm từ emoji
  for (const [emoji, val] of Object.entries(EMOJI_SCORES)) {
    const count = (emojiText.split(emoji).length - 1);
    if (count > 0) {
      let emoVal = val;
      if (AMBIGUOUS_EMOJIS.has(emoji)) {
        if (isQuestion) {
          // Câu hỏi + 😭 = lo lắng/hoang mang, không phải tiêu cực → trọng số gần 0
          emoVal = val * 0.1;
        } else if (hasPosContext && val < 0) {
          // 😭 kèm từ tích cực/xúc động → đảo thành positive nhẹ (khóc vì cảm động)
          emoVal = Math.abs(val) * 0.4;
        } else {
          // Mặc định: Gen Z dùng 😭 thoải mái, giảm trọng số xuống 0.25
          // Tránh phóng đại: 😭😭😭 trong câu tiếc nuối chỉ nên là mild negative
          emoVal = val * 0.25;
        }
      }
      rawScore += emoVal * Math.min(count, 3);
      hits += count;
    }
  }

  // Phát hiện phủ định: "không hề/chưa từng/không + từ tiếp theo (≤2 từ scope)"
  const NEGATION = /(không\s+hề|chưa\s+từng|không\s+có|chẳng\s+có|không|chẳng|chưa|đâu\s+có|đâu|k\s+|hổng)\s+([^\s,!?.;:\n]+)/gi;
  const negatedWords = new Set();
  let m;
  while ((m = NEGATION.exec(lower)) !== null) {
    negatedWords.add(m[2].replace(/[,!?.;:]$/, ""));
    // Mở rộng scope: bắt từ thứ 2 sau từ phủ định (VD: "không có gì hay" → "có", "gì")
    const _rest = lower.slice(m.index + m[0].length);
    const _nxt  = _rest.match(/^\s+([^\s,!?.;:\n]+)/);
    if (_nxt) negatedWords.add(_nxt[1].replace(/[,!?.;:]$/, ""));
  }

  // Tính điểm từ khoá tích cực (bỏ qua nếu bị phủ định, đảo sang negative)
  for (const word of POSITIVE_WORDS) {
    const count = (lower.split(word).length - 1);
    if (count > 0) {
      const amp = amplify(word) * dampen(word) * concWeight(word);
      if (negatedWords.has(word.split(" ")[0])) {
        // bị phủ định → ngược dấu, giảm cường độ
        rawScore -= 0.35 * amp * Math.min(count, 2);
      } else {
        rawScore += 0.5 * amp * Math.min(count, 3);
      }
      hits += count;
    }
  }

  // Phát hiện tự chê bản thân (self-deprecation): "chữ/tay/giọng/em/mình + xấu/dở/tệ"
  // → KHÔNG phải chỉ trích nội dung video, giảm trọng số xuống 0.15
  // VD: "chữ e xấu lắm", "mình dở quá", "tui tệ thật"
  const SELF_DEP_RE = /(chữ|tay|giọng|mặt|chân|tóc|người|tui|tao|mình|em\b|e\b|t\b)\s*(\S+\s+)?(xấu|dở|tệ|kém)/g;
  const selfDepWords = new Set();
  let sd;
  while ((sd = SELF_DEP_RE.exec(lower)) !== null) {
    selfDepWords.add(sd[3]);
  }

  // Tính điểm CONTEXT_NEG_WORDS ("xấu" – cần biết ngữ cảnh)
  for (const word of CONTEXT_NEG_WORDS) {
    const count = (lower.split(word).length - 1);
    if (count > 0) {
      const amp = amplify(word) * dampen(word) * concWeight(word);
      if (negatedWords.has(word.split(" ")[0])) {
        rawScore += 0.2 * amp * Math.min(count, 2);
      } else if (selfDepWords.has(word)) {
        rawScore -= 0.15 * amp * Math.min(count, 2); // tự chê bản thân
      } else {
        rawScore -= 0.45 * amp * Math.min(count, 3); // chê nội dung/người khác
      }
      hits += count;
    }
  }

  // Tính điểm từ khoá tiêu cực
  for (const word of NEGATIVE_WORDS) {
    const count = (lower.split(word).length - 1);
    if (count > 0) {
      const amp = amplify(word) * dampen(word) * concWeight(word);
      if (negatedWords.has(word.split(" ")[0])) {
        rawScore += 0.2 * amp * Math.min(count, 2);
      } else {
        rawScore -= 0.5 * amp * Math.min(count, 3);
      }
      hits += count;
    }
  }

  if (hits === 0) return { score: 0, confidence: 0 };

  // Câu hỏi thông tin thuần tuý → neutral
  // Ngưỡng 0.5: đủ rộng để bắt câu hỏi có tự chê nhẹ ("bao lâu...chữ xấu 😭😭")
  if (isQuestion && Math.abs(rawScore) < 0.5) return { score: 0, confidence: 0.1 };
  // Câu ước mong → neutral nếu tín hiệu tổng không rõ ràng
  // "phải chi anh dạy em chơi bida 😤😤" → muốn tham gia, không phải tiêu cực
  if (isWishful && Math.abs(rawScore) < 0.5) return { score: 0, confidence: 0.1 };

  // Áp dụng tín hiệu dấu câu + chữ hoa trước khi normalize
  let finalRaw = rawScore * puncAmp * capsBoost;
  // "..." = hụt hẫng/bâng khuâng → kéo nhẹ về tiêu cực khi chưa đủ rõ tích cực
  if (hasEllipsis && finalRaw < 0.4) finalRaw -= 0.15;
  // ??? (không phải câu hỏi thông tin) = bực bội / hoài nghi → thêm tiêu cực nhẹ
  if (multiQ) finalRaw -= 0.2;

  // tanh normalize: mượt mà, không bão hòa cứng như hard-clip ±1
  const score = +Math.tanh(finalRaw).toFixed(3);
  // Confidence: càng nhiều tín hiệu → càng tin cậy, tối đa 1.0
  const confidence = +Math.min(1, hits / 3).toFixed(2);

  return { score, confidence };
}

// GET /analysis/sentiment – phân tích sắc thái bình luận
router.get("/sentiment", (req, res) => {
  const videos = loadVideos();
  if (!videos.length) return res.json({ error: "Chưa có dữ liệu" });

  const allComments = [];
  const byVideoMap = {};
  const posWordFreq = {}, negWordFreq = {};

  for (const v of videos) {
    const cmts = v.commentList || [];
    if (!cmts.length) continue;

    if (!byVideoMap[v.videoId]) {
      byVideoMap[v.videoId] = { videoId: v.videoId, desc: (v.desc || "").slice(0, 70), scores: [], count: 0 };
    }

    for (const c of cmts) {
      const text = c.text || "";
      const { score, confidence } = scoreSentiment(text);
      const lower = text.toLowerCase();
      allComments.push({ nickname: c.nickname || "Ẩn danh", text, score, confidence, likes: c.likes || 0, videoId: v.videoId });
      byVideoMap[v.videoId].scores.push(score);
      byVideoMap[v.videoId].count++;

      // Đếm từ khoá thực tế
      for (const w of POSITIVE_WORDS) {
        if (lower.includes(w)) posWordFreq[w] = (posWordFreq[w] || 0) + 1;
      }
      for (const w of NEGATIVE_WORDS) {
        if (lower.includes(w)) negWordFreq[w] = (negWordFreq[w] || 0) + 1;
      }
    }
  }

  if (!allComments.length) return res.json({ error: "Chưa có bình luận" });

  const THRESHOLD = 0.15;
  const total = allComments.length;

  // Tổng quan
  const positive = allComments.filter(c => c.score > THRESHOLD).length;
  const negative = allComments.filter(c => c.score < -THRESHOLD).length;
  const neutral = total - positive - negative;
  const avgScore = +(allComments.reduce((a, c) => a + c.score, 0) / total).toFixed(3);
  const avgConfidence = +(allComments.reduce((a, c) => a + c.confidence, 0) / total).toFixed(2);

  // Tỉ lệ tích cực trong số có cảm xúc rõ ràng (loại bỏ neutral)
  const polarized = positive + negative;
  const sentimentRatio = polarized > 0 ? +(positive / polarized * 100).toFixed(1) : null;

  // Điểm trung bình có trọng số theo số like (comment được like nhiều → ảnh hưởng lớn hơn)
  const weightedAvgScore = +(allComments.reduce((a, c) => a + c.score * (c.likes + 1), 0) /
    allComments.reduce((a, c) => a + (c.likes + 1), 0)).toFixed(3);

  // Phân phối điểm sentiment (histogram 5 mức)
  const distribution = [
    { range: "Rất tiêu cực (≤ −0.6)",    min: -Infinity, max: -0.6,      count: 0 },
    { range: "Tiêu cực (−0.6 ~ −0.15)",  min: -0.6,      max: -THRESHOLD, count: 0 },
    { range: "Trung lập (−0.15 ~ 0.15)", min: -THRESHOLD, max: THRESHOLD, count: 0 },
    { range: "Tích cực (0.15 ~ 0.6)",    min: THRESHOLD, max: 0.6,        count: 0 },
    { range: "Rất tích cực (≥ 0.6)",     min: 0.6,       max: Infinity,   count: 0 },
  ];
  for (const c of allComments) {
    const b = distribution.find(b => c.score >= b.min && c.score < b.max);
    if (b) b.count++;
  }

  // Comment mẫu
  const sorted = [...allComments].sort((a, b) => b.score - a.score);
  const topPositive = sorted.slice(0, 8).filter(c => c.score > THRESHOLD).slice(0, 5);
  const topNegative = sorted.slice(-8).reverse().filter(c => c.score < -THRESHOLD).slice(0, 5);

  // Theo video
  const byVideo = Object.values(byVideoMap)
    .map(v => ({
      videoId: v.videoId,
      desc: v.desc,
      count: v.count,
      avgScore: +(v.scores.reduce((a, b) => a + b, 0) / v.scores.length).toFixed(3),
      positive: v.scores.filter(s => s > THRESHOLD).length,
      negative: v.scores.filter(s => s < -THRESHOLD).length,
    }))
    .sort((a, b) => b.count - a.count); // sắp theo số bình luận

  // Top từ khoá thực tế
  const topPosWords = Object.entries(posWordFreq).sort((a, b) => b[1] - a[1]).slice(0, 15).map(([w, c]) => ({ word: w, count: c }));
  const topNegWords = Object.entries(negWordFreq).sort((a, b) => b[1] - a[1]).slice(0, 15).map(([w, c]) => ({ word: w, count: c }));

  res.json({
    overview: { positive, negative, neutral, total, avgScore, avgConfidence, sentimentRatio, weightedAvgScore },
    distribution,
    topPositive,
    topNegative,
    byVideo,
    topPosWords,
    topNegWords,
  });
});



// ── Gemini AI Sentiment ───────────────────────────────────────

const axios = require("axios");
const SENTIMENT_CACHE = path.join(__dirname, "..", "..", "sentiment_ai.json");
const MAX_CMT_PER_CALL = 60;

/** Đọc GEMINI_API_KEY từ process.env (nạp bởi dotenv ở entry point) */
function getGeminiKey() {
  const val = process.env.GEMINI_API_KEY;
  return val && val !== "your_api_key_here" ? val : null;
}

// GET /analysis/sentiment-ai/videos – danh sách video để chọn phân tích
router.get("/sentiment-ai/videos", (req, res) => {
  const videos = loadVideos();
  const list = videos
    .map(v => ({
      videoId: v.videoId,
      desc: (v.desc || "").slice(0, 100),
      views: v.views || 0,
      likes: v.likes || 0,
      commentCount: (v.commentList || []).filter(c => c.text?.trim()).length,
    }))
    .filter(v => v.commentCount > 0)
    .sort((a, b) => b.commentCount - a.commentCount);
  const hasKey = !!getGeminiKey();
  res.json({ hasKey, videos: list, total: list.length });
});


/** Đọc tên model từ process.env, mặc định gemini-2.5-flash */
function getGeminiModel() {
  return process.env.GEMINI_MODEL || "gemini-2.5-flash";
}

/**
 * Gọi Gemini phân tích cảm xúc comment trong ngữ cảnh tiêu đề video.
 * Tự retry tối đa 3 lần khi gặp lỗi 429 (rate limit), nghỉ tăng dần.
 */
async function analyzeVideoComments(videoTitle, comments, apiKey, retries = 3) {
  const prompt = `Bạn là chuyên gia phân tích cảm xúc bình luận TikTok tiếng Việt, đặc biệt thành thạo ngôn ngữ Gen Z, teen code, tiếng lóng và phương ngữ miền Tây Nam Bộ.

=== NGỮ CẢNH ===
Đây là TikTok của Đại học Trà Vinh (TVU) – trường công lập ở miền Tây Nam Bộ.
Khán giả: sinh viên, cựu sinh viên, phụ huynh, người địa phương.
Tiêu đề video: "${videoTitle}"
Hãy dùng ngữ cảnh này để hiểu đúng ý nghĩa, đặc biệt với các bình luận ngắn/mơ hồ.

=== THANG ĐIỂM CẢM XÚC ===
+1.0  Cực kỳ tích cực  (xúc động, khen ngợi nồng nhiệt, yêu thích mạnh)
+0.7  Rất tích cực      (vui vẻ, ủng hộ, tự hào, ngưỡng mộ)
+0.4  Tích cực vừa      (thích, đồng ý nhẹ, biểu cảm tích cực)
 0.0  Trung lập         (câu hỏi, thông tin, nhận xét không cảm xúc)
-0.4  Tiêu cực vừa      (không thích nhẹ, tiếc nuối, hoài nghi)
-0.7  Rất tiêu cực      (thất vọng, chê bai, bực bội)
-1.0  Cực kỳ tiêu cực   (giận dữ, phẫn nộ, công kích)

=== QUY TẮC XỬ LÝ (ưu tiên theo thứ tự) ===

[1] PHỦ ĐỊNH – quan trọng nhất, đọc kỹ toàn câu:
  - "không hay", "không đẹp", "không tốt" → negative dù chứa từ tích cực
  - "không chán", "không tệ" → neutral/positive
  - "có hay không?" → neutral (câu hỏi)

[2] EMOJI – đọc theo ngữ cảnh, KHÔNG máy móc:
  - 🔥❤️😍🥰👏💪✨🎉👍💯 → positive
  - 😭😢🥺 + nội dung xúc động/khen → POSITIVE (khóc vì cảm động)
  - 😭😢🥺 + nội dung tiếc nuối/phàn nàn → negative
  - 😡🤬💔👎🤮 → negative
  - 😐😑🙄😒 → neutral/nhẹ negative

[3] TEEN CODE & SLANG GEN Z + PHƯƠNG NGỮ MIỀN TÂY:
  Tích cực: "đã" / "quá đã" (miền Tây = thích thú, thỏa mãn), "ngon lành", "ngon luông",
             "wuýp" / "vuýp" / "woa" / "woah" (hứng khởi), "xịn xò", "cháy",
             "sĩ liền" (cổ vũ làm ngay), "tươi rói" (tươi tắn/đẹp), "thơm phức",
             "đỉnh kout", "chill", "ổn áp", "thần thái", "flex", "vibe",
             "siuuu", "gét gô", "fire", "no cap", "bussin", "W", "đỉnh của chóp",
             "đỉnh vl", "xuất sắc vl" (vl = rất/quá)
  Tiêu cực: "L", "mid", "cringe", "toxic", "oof", "rip", "dở vl", "chán vl"
  Lưu ý: "vl/vcl/vãi" = intensifier, tùy từ đi kèm mà positive hay negative

[4] TIẾC NUỐI / HOÀI NIỆM:
  - Tiếc vì không được trải nghiệm → negative nhẹ (-0.3 đến -0.5)
  - Hoài niệm kèm cảm xúc ấm áp → positive nhẹ (+0.2 đến +0.4)
[4b] CHIA SẾ CẢM XÚC CÁ NHÂN (nhớ nhà, xa gia đình, nhập học một mình):
  - Nội dung: "buồn", "nhớ cha mẹ", "xa nhà", "một mình nhập học",
    "thiếu thốn", "cha đưa đi", "tự lập", "buồn lắm"
  - Đây là cảm xúc CHIA SẾ bình thường khi xem nội dung về nhập học
  - Xử lý: neutral (0.0) hoặc negative NHẸ (-0.2 đến -0.3), KHÔNG để -0.7 trở lên
  - "Thương" (cảm thông/yêu thương) trong câu chia sẻ → positive nhẹ (+0.2 đến +0.3)
[5] CẢM XÚC HỖN HỢP:
  - Tính trung bình có trọng số, ưu tiên cảm xúc nổi bật/cuối câu hơn

[6] KHI THẬT SỰ MƠ HỒ → gán neutral (0.0), không đoán mò

[7] NHẤT QUÁN: cùng loại bình luận → cùng label/score tương đương

=== VÍ DỤ MẪU ===
"Quá đỉnh luôn 🔥🔥" → positive | 0.85
"🥰🥰🥰" → positive | 0.80
"hay quá" → positive | 0.60
"quá đã rồi" → positive | 0.75   (đã = miền Tây: thích/thỏa mãn)
"ngon lành 🥰🥰" → positive | 0.80 (ngon lành = tốt lắm)
"wuýp thế" → positive | 0.65      (hứng khởi, phấn khích)
"tươi rói ha" → positive | 0.65   (khen ngoại hình/tinh thần)
"Đã hen đã hen" → positive | 0.70 (lặp = nhấn mạnh)
"đỉnh vl 😍" → positive | 0.90
"W video" → positive | 0.70
"DA21QDL chào nhen 🥰" → positive | 0.40  (tag lớp + chào = thân thiện)
"mid thật sự" → negative | -0.50
"không hay lắm" → negative | -0.40
"cho mình hỏi địa chỉ ở đâu?" → neutral | 0.00
"bình thường thôi" → neutral | -0.10
"@someone" → neutral | 0.00       (chỉ tag, không có nội dung)
"[nhãn dán]" → neutral | 0.00     (sticker)
"😭😭 xúc động quá" → positive | 0.70
"xa nhà buồn lắm nhưng phải tự lập" → neutral | -0.15  (chia sẾ cảm xúc, không chỉ trích)
"càng thương con mình nhiều, đi nhập học một thân một mình tội cho con" → neutral | -0.10
"nhìn cái nhớ lúc cha đưa đi nhập học ghê 🥺" → neutral | -0.20  (ghê = cường điệu miền Nam + nhớ gia đình)
"Thương" (dòng cuối, độc lập) → positive | 0.30  (cảm thông → dương nhẹ)
"con cô vào đà nẵng học, mình tự nhập học tự đi thuê phòng hazzz. Thương" → neutral | 0.10
"sao hồi tôi tốt nghiệp không có cái này 🥺" → negative | -0.45
"chán thật, học bao năm mà ra trường thế này" → negative | -0.70
"không chán chút nào" → positive | 0.30
"Ủa 2 cái khác nhau chỗ nào" → neutral | 0.00 (câu hỏi thông tin)
"ca sĩ đâu ra, chỉ là hát vở vẫn đó thôi" → negative | -0.45 (phê bình nhẹ)

=== XỬ LÝ ĐẶC BIỆT ===
- Bình luận chỉ có @mention ("@username") → neutral | 0.00
- Bình luận chỉ có sticker [nhãn dán] → neutral | 0.00
- Mã lớp đứng đầu ("DA21QDL", "K2024...") → xét phần còn lại của câu
- Bình luận quá ngắn/mơ hồ (< 3 từ, không emoji) → neutral | 0.00
- Bình luận hỏi thông tin → neutral dù có từ cảm xúc nhẹ

=== YÊU CẦU ĐẦU RA ===
Trả về JSON array THUẦN TÚY (KHÔNG markdown, KHÔNG giải thích, KHÔNG text thừa).
Đúng ${comments.length} phần tử, theo đúng thứ tự bình luận.
Định dạng: [{"label":"positive","score":0.8},{"label":"neutral","score":0.0}, ...]
label chỉ nhận 3 giá trị: "positive", "neutral", "negative"

=== DANH SÁCH BÌNH LUẬN CẦN PHÂN TÍCH ===
Mỗi dòng: STT. [👍SỐ_LIKE] nội dung bình luận
Số like cao = nhiều người đồng tình, ưu tiên phân tích chính xác hơn.
${comments.map((c, i) => `${i + 1}. [👍${c.likes}] ${c.text}`).join("\n")}`;


  const model = getGeminiModel();
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${apiKey}`;
  const body = {
    contents: [{ parts: [{ text: prompt }] }],
    generationConfig: { temperature: 0.1, maxOutputTokens: 4096 },
  };

  let lastErr;
  for (let attempt = 0; attempt <= retries; attempt++) {
    try {
      const res = await axios.post(url, body, { timeout: 90000 });
      const raw = res.data?.candidates?.[0]?.content?.parts?.[0]?.text || "[]";
      const cleaned = raw.replace(/^```json\s*/i, "").replace(/^```\s*/i, "").replace(/```\s*$/i, "").trim();
      return JSON.parse(cleaned);
    } catch (err) {
      lastErr = err;
      const status = err.response?.status;
      const apiMsg = err.response?.data?.error?.message || err.message || "";

      // Quota hết hẳn (không phải rate-limit) → không retry
      if (status === 429 && apiMsg.toLowerCase().includes("quota")) {
        const isRPM = apiMsg.toLowerCase().includes("rate") || apiMsg.toLowerCase().includes("per minute");
        if (!isRPM) throw new Error("QUOTA_EXHAUSTED: " + apiMsg.slice(0, 150));
      }

      // 429 rate-limit hoặc 503 service busy → retry với delay tăng dần
      if ((status === 429 || status === 503) && attempt < retries) {
        const delay = [5000, 15000, 30000][attempt] ?? 30000;
        await new Promise(r => setTimeout(r, delay));
        continue;
      }

      throw err;
    }
  }
  throw lastErr;
}



// POST /analysis/sentiment-ai/run – phân tích theo từng video được chọn (SSE)
router.post("/sentiment-ai/run", async (req, res) => {
  // Đọc API key từ .env
  const apiKey = getGeminiKey();
  if (!apiKey) return res.status(401).json({ error: "Chưa có GEMINI_API_KEY trong file .env" });

  const { videoIds } = req.body; // undefined = chọn tất cả
  const selectedIds = Array.isArray(videoIds) && videoIds.length ? new Set(videoIds) : null;

  const videos = loadVideos();
  if (!videos.length) return res.status(400).json({ error: "Chưa có dữ liệu video" });

  // Lọc video có comment, áp dụng selection nếu có
  const videosWithCmts = videos
    .filter(v => !selectedIds || selectedIds.has(v.videoId))
    .map(v => ({
      videoId: v.videoId,
      videoDesc: (v.desc || "").slice(0, 150),
      views: v.views || 0,
      comments: (v.commentList || [])
        .filter(c => c.text?.trim())
        .map(c => ({
          text: c.text.trim().slice(0, 300),
          nickname: c.nickname || "Ẩn danh",
          likes: c.likes || 0,
        })),
    }))
    .filter(v => v.comments.length > 0);

  if (!videosWithCmts.length) return res.status(400).json({ error: "Chưa có bình luận nào" });

  const totalComments = videosWithCmts.reduce((a, v) => a + v.comments.length, 0);
  // Mỗi video lớn có thể cần nhiều sub-call
  const totalCalls = videosWithCmts.reduce((a, v) => a + Math.ceil(v.comments.length / MAX_CMT_PER_CALL), 0);

  // SSE headers
  res.setHeader("Content-Type", "text/event-stream");
  res.setHeader("Cache-Control", "no-cache");
  res.setHeader("Connection", "keep-alive");
  res.flushHeaders?.();

  const send = (data) => res.write(`data: ${JSON.stringify(data)}\n\n`);
  const results = [];
  let callsDone = 0, errors = 0;

  send({ type: "start", totalVideos: videosWithCmts.length, totalComments, totalCalls });

  for (let vi = 0; vi < videosWithCmts.length; vi++) {
    const v = videosWithCmts[vi];

    send({
      type: "progress",
      video: vi + 1,
      total: videosWithCmts.length,
      videoId: v.videoId,
      desc: v.videoDesc.slice(0, 50),
      pct: Math.round(vi / videosWithCmts.length * 100),
    });

    // Sub-batch nếu video có quá nhiều comment
    for (let ci = 0; ci < v.comments.length; ci += MAX_CMT_PER_CALL) {
      const subCmts = v.comments.slice(ci, ci + MAX_CMT_PER_CALL);

      try {
        const parsed = await analyzeVideoComments(v.videoDesc, subCmts, apiKey);
        for (let j = 0; j < subCmts.length; j++) {
          results.push({
            ...subCmts[j],
            videoId: v.videoId,
            videoDesc: v.videoDesc,
            views: v.views,
            label: parsed[j]?.label || "neutral",
            score: typeof parsed[j]?.score === "number" ? +parsed[j].score.toFixed(3) : 0,
          });
        }
      } catch (err) {
        errors++;
        const errMsg = err.message || "";

        // Quota hết hẳn → dừng luôn, không xử lý tiếp
        if (errMsg.startsWith("QUOTA_EXHAUSTED")) {
          send({
            type: "quota",
            msg: "⛔ Đã hết quota Gemini API cho hôm nay. Vui lòng thử lại vào ngày mai hoặc nâng cấp gói. Kết quả đã phân tích được sẽ được lưu.",
          });
          for (const c of subCmts) results.push({ ...c, videoId: v.videoId, videoDesc: v.videoDesc, views: v.views, label: "neutral", score: 0 });
          vi = videosWithCmts.length; // thoát vòng lặp video
          break;
        }

        const dispMsg = err.response?.data?.error?.message || errMsg;
        send({ type: "warn", msg: `Video ${v.videoId.slice(-6)}: ${dispMsg.slice(0, 120)}` });
        for (const c of subCmts) results.push({ ...c, videoId: v.videoId, videoDesc: v.videoDesc, views: v.views, label: "neutral", score: 0 });
      }

      callsDone++;
      // Throttle 4s/lần giữa các video để tránh rate limit (~15 RPM = 4s/req)
      if (callsDone < totalCalls) await new Promise(r => setTimeout(r, 4000));
    }
  }




  // Tổng hợp kết quả
  const positive = results.filter(c => c.label === "positive");
  const negative = results.filter(c => c.label === "negative");
  const neutral = results.filter(c => c.label === "neutral");
  const avgScore = +(results.reduce((a, c) => a + c.score, 0) / results.length).toFixed(3);

  // Theo video
  const byVideoMap = {};
  for (const c of results) {
    if (!byVideoMap[c.videoId]) byVideoMap[c.videoId] = { videoId: c.videoId, desc: c.videoDesc, scores: [], labels: [], views: c.views };
    byVideoMap[c.videoId].scores.push(c.score);
    byVideoMap[c.videoId].labels.push(c.label);
  }
  const byVideo = Object.values(byVideoMap).map(v => ({
    videoId: v.videoId,
    desc: v.desc,
    views: v.views,
    count: v.scores.length,
    avgScore: +(v.scores.reduce((a, b) => a + b, 0) / v.scores.length).toFixed(3),
    positive: v.labels.filter(l => l === "positive").length,
    neutral: v.labels.filter(l => l === "neutral").length,
    negative: v.labels.filter(l => l === "negative").length,
  })).sort((a, b) => b.count - a.count).slice(0, 15);

  // Top comment mẫu
  const topPositive = [...positive].sort((a, b) => b.score - a.score).slice(0, 6);
  const topNegative = [...negative].sort((a, b) => a.score - b.score).slice(0, 6);

  const cacheData = {
    cached: true,
    analyzedAt: new Date().toISOString(),
    total: results.length,
    errors,
    overview: { positive: positive.length, negative: negative.length, neutral: neutral.length, total: results.length, avgScore },
    byVideo,
    topPositive,
    topNegative,
  };

  fs.writeFileSync(SENTIMENT_CACHE, JSON.stringify(cacheData, null, 2), "utf8");
  send({ type: "done", ...cacheData });
  res.end();
});

// GET /analysis/sentiment-ai – đọc kết quả cache
router.get("/sentiment-ai", (req, res) => {
  if (!fs.existsSync(SENTIMENT_CACHE)) return res.json({ cached: false });
  res.json(JSON.parse(fs.readFileSync(SENTIMENT_CACHE, "utf8")));
});

// DELETE /analysis/sentiment-ai/cache – xoá cache
router.delete("/sentiment-ai/cache", (req, res) => {
  if (fs.existsSync(SENTIMENT_CACHE)) fs.unlinkSync(SENTIMENT_CACHE);
  res.json({ ok: true });
});

// ── Python Sentiment (underthesea + từ điển) ─────────────────────

const { spawn } = require("child_process");
const PYTHON_SCRIPT = path.join(__dirname, "..", "sentiment_py.py");

// Python executable trong môi trường conda "sentiment"
// Fallback sang system python nếu không tìm thấy
function getPythonExe() {
  const candidates = [
    "C:\\Users\\KHANH DANG\\.conda\\envs\\sentiment\\python.exe",
    process.env.SENTIMENT_PYTHON || "",
  ].filter(Boolean);
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return "python"; // system python fallback
}

/**
 * Gọi Python script, truyền comments qua stdin, nhận JSON qua stdout.
 */
function runPythonSentiment(comments, engine = "phobert") {
  return new Promise((resolve, reject) => {
    const pyExe = getPythonExe();
    
    // Choose script based on engine
    const scriptPath = (engine === "knn" || engine === "svm")
      ? path.join(__dirname, "..", "sentiment_svm.py")
      : PYTHON_SCRIPT;
    
    const child = spawn(pyExe, [scriptPath], {
      stdio: ["pipe", "pipe", "pipe"],
    });

    let stdout = Buffer.alloc(0);
    let stderr = "";
    child.stdout.on("data", (d) => { stdout = Buffer.concat([stdout, d]); });
    child.stderr.on("data", (d) => { stderr += d.toString(); });

    // 5 min timeout – PhoBERT first-load downloads ~400 MB model
    const timer = setTimeout(() => {
      child.kill();
      reject(new Error("Python timeout (>300s). Lần đầu chạy cần tải model ~400 MB."));
    }, 300_000);

    child.on("close", (code) => {
      clearTimeout(timer);
      if (code !== 0) {
        return reject(new Error(`Python exited ${code}: ${stderr.slice(0, 500)}`));
      }
      try {
        resolve(JSON.parse(stdout.toString("utf8")));
      } catch (e) {
        reject(new Error(`JSON parse error: ${e.message} — stdout: ${stdout.slice(0, 200)}`));
      }
    });

    child.on("error", (err) => { clearTimeout(timer); reject(err); });

    // Gửi dữ liệu vào stdin
    child.stdin.write(JSON.stringify(comments), "utf8");
    child.stdin.end();
  });
}

// GET /analysis/sentiment-python – phân tích toàn bộ comments bằng Python (SVM only)
router.get("/sentiment-python", async (req, res) => {
  const engine = "svm";
  const videos = loadVideos();
  if (!videos.length) return res.json({ error: "Chưa có dữ liệu" });

  // Thu thập tất cả comments
  const allComments = [];
  for (const v of videos) {
    for (const c of (v.commentList || [])) {
      if (c.text?.trim()) {
        allComments.push({
          text: c.text.trim(),
          likes: c.likes || 0,
          nickname: c.nickname || "Ẩn danh",
          videoId: v.videoId,
        });
      }
    }
  }

  if (!allComments.length) return res.json({ error: "Chưa có bình luận" });

  try {
    const result = await runPythonSentiment(allComments, engine);

    // Bổ sung thông tin videoDesc vào topPositive/topNegative
    const videoDescMap = {};
    for (const v of videos) videoDescMap[v.videoId] = (v.desc || "").slice(0, 70);

    const enrich = (list) => (list || []).map((c) => ({
      ...c,
      videoDesc: videoDescMap[c.videoId] || "",
    }));

    // Tổng hợp byVideo từ comments nếu Python không trả về
    const byVideoMap = {};
    const THRESHOLD = 0.15;
    for (const c of (result.comments || [])) {
      if (!byVideoMap[c.videoId]) {
        byVideoMap[c.videoId] = {
          videoId: c.videoId,
          desc: videoDescMap[c.videoId] || "",
          scores: [], positive: 0, negative: 0, neutral: 0,
        };
      }
      byVideoMap[c.videoId].scores.push(c.score);
      if (c.label === "positive") byVideoMap[c.videoId].positive++;
      else if (c.label === "negative") byVideoMap[c.videoId].negative++;
      else byVideoMap[c.videoId].neutral++;
    }
    const byVideo = Object.values(byVideoMap).map((v) => ({
      videoId: v.videoId,
      desc: v.desc,
      count: v.scores.length,
      avgScore: +(v.scores.reduce((a, b) => a + b, 0) / v.scores.length).toFixed(3),
      positive: v.positive,
      negative: v.negative,
      neutral: v.neutral,
    })).sort((a, b) => b.count - a.count);

    res.json({
      ...result,
      topPositive: enrich(result.topPositive),
      topNegative: enrich(result.topNegative),
      byVideo,
    });
  } catch (err) {
    res.status(500).json({ error: `Lỗi Python: ${err.message}` });
  }
});

// GET /analysis/sentiment-python/video/:videoId – chi tiết 1 video bằng Python (SVM only)
router.get("/sentiment-python/video/:videoId", async (req, res) => {
  const engine = "svm";
  const { videoId } = req.params;
  const videos = loadVideos();
  const video = videos.find((v) => String(v.videoId) === String(videoId));
  if (!video) return res.status(404).json({ error: "Không tìm thấy video" });

  const comments = (video.commentList || [])
    .filter((c) => c.text?.trim())
    .map((c) => ({
      text: c.text.trim(),
      likes: c.likes || 0,
      nickname: c.nickname || "Ẩn danh",
      videoId: video.videoId,
    }));

  if (!comments.length) return res.json({ videoId, desc: video.desc, total: 0, comments: [] });

  try {
    const result = await runPythonSentiment(comments, engine);
    res.json({
      videoId: video.videoId,
      desc: video.desc || "",
      author: video.author || "",
      views: video.views || 0,
      likes: video.likes || 0,
      shares: video.shares || 0,
      createTime: video.createTime,
      ...result,
    });
  } catch (err) {
    res.status(500).json({ error: `Lỗi Python: ${err.message}` });
  }
});

// ────────────────────────────────────────────────────────────────
// POST /analysis/pipeline
// Chạy full NLP pipeline (Tokenizer → Embedding → Transformer →
// Classifier → Output) trên labeled_dataset_final_tvu_v3.csv
// Body (optional): { mode: "demo" | "train" | "infer", text: "..." }
// ────────────────────────────────────────────────────────────────
router.post("/pipeline", async (req, res) => {
  const { spawn } = require("child_process");

  const PYTHON_CANDIDATES = [
    "C:\\Users\\KHANH DANG\\.conda\\envs\\sentiment\\python.exe",
    process.env.PYTHON_PATH,
    "python",
  ].filter(Boolean);

  async function findPython() {
    const { execFile } = require("child_process");
    const { promisify } = require("util");
    const execAsync = promisify(execFile);
    for (const p of PYTHON_CANDIDATES) {
      try { await execAsync(p, ["--version"]); return p; } catch {}
    }
    return "python";
  }

  const { mode = "demo", text = "" } = req.body || {};
  const scriptPath = path.join(__dirname, "..", "pipeline_tvu.py");

  if (!require("fs").existsSync(scriptPath)) {
    return res.status(500).json({ error: "pipeline_tvu.py không tồn tại" });
  }

  const pythonExe = await findPython();
  const args = [scriptPath];
  if (mode === "demo")  args.push("--demo");
  if (mode === "infer" && text) args.push("--infer", text);
  // mode === "train" → không thêm flag gì, chạy full pipeline

  let stdout = "", stderr = "";
  const proc = spawn(pythonExe, args, {
    cwd: path.join(__dirname, "..", ".."),
    env: { ...process.env, PYTHONIOENCODING: "utf-8" },
  });

  proc.stdout.on("data", (d) => { stdout += d.toString("utf8"); });
  proc.stderr.on("data", (d) => { stderr += d.toString("utf8"); });

  proc.on("close", (code) => {
    // Cố gắng trả về JSON report nếu có
    const reportPath = path.join(
      __dirname, "..", "..", "model", "pipeline-output", "pipeline_report.json"
    );
    let reportJson = null;
    try {
      if (require("fs").existsSync(reportPath)) {
        reportJson = JSON.parse(require("fs").readFileSync(reportPath, "utf8"));
      }
    } catch {}

    res.json({
      mode,
      exitCode: code,
      stdout: stdout.slice(-8000),   // cuối 8 KB (tránh payload to)
      stderr: stderr.slice(-2000),
      report: reportJson,
    });
  });

  proc.on("error", (err) => {
    res.status(500).json({ error: err.message });
  });
});

module.exports = router;

