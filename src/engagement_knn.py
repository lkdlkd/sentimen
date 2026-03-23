"""
engagement_knn.py – KNN Engagement-based Video Sentiment & Trend Classification
Báo cáo Section 6-8: Pure KNN Engagement (MVP Phase 1)

Input  (stdin) : JSON array of video objects (từ videos_api.json)
Output (stdout): JSON object with per-video sentiment + trend classification

Features (6):
  like_ratio, share_ratio, saved_ratio, comment_density,
  engagement_rate, save_like_ratio

Trend patterns (Section 8):
  evergreen  – saved cao + positive  → Đầu tư mạnh
  viral      – share cao + mixed     → Theo dõi sát
  risk       – comment cao + negative → Pivot ngay
  niche      – low eng + positive    → Test scale
  normal     – không rõ pattern
"""

import sys
import json
import warnings
from collections import Counter

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

try:
    import numpy as np
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False

# ============================================================
# Feature Engineering
# ============================================================

def compute_features(video: dict) -> list:
    """6 engagement features (ratio-based để scale-independent)"""
    views = max(video.get("views", 0) or 0, 1)
    likes   = video.get("likes",    0) or 0
    shares  = video.get("shares",   0) or 0
    collects= video.get("collects", 0) or 0
    comments= video.get("comments", 0) or 0

    like_ratio     = likes    / views
    share_ratio    = shares   / views
    saved_ratio    = collects / views
    comment_density= comments / views
    engagement_rate= (likes + comments + shares) / views
    save_like_ratio= collects / max(likes, 1)

    return [like_ratio, share_ratio, saved_ratio, comment_density,
            engagement_rate, save_like_ratio]


def heuristic_label(video: dict) -> str:
    """Pseudo-label dựa trên engagement thresholds để làm training data"""
    views   = max(video.get("views", 0) or 0, 1)
    likes   = video.get("likes",    0) or 0
    shares  = video.get("shares",   0) or 0
    collects= video.get("collects", 0) or 0
    comments= video.get("comments", 0) or 0

    like_ratio  = likes    / views
    share_ratio = shares   / views
    saved_ratio = collects / views
    eng_rate    = (likes + comments + shares) / views

    # Positive signals: like_ratio cao HOẶC saved_ratio cao
    if like_ratio > 0.07 or saved_ratio > 0.015 or (like_ratio > 0.04 and share_ratio > 0.01):
        return "positive"
    # Negative signals: tất cả thấp = nội dung không được đón nhận
    if like_ratio < 0.015 and share_ratio < 0.002 and eng_rate < 0.02:
        return "negative"
    return "neutral"



# ============================================================
# Extended comment vocabulary (Vietnamese + Gen Z slang)
# ============================================================

_POS_WORDS = {
    # Tích cực chung
    "hay","đẹp","tuyệt","giỏi","yêu","iu","thích","đỉnh","tốt","cảm ơn",
    "xuất sắc","pro","ngầu","xịn","tuyệt vời","ủng hộ","vui","haha",
    "hihi","hehe","cute","dễ thương","đáng yêu","ngưỡng mộ","hâm mộ",
    "tự hào","chúc mừng","cố lên","xứng đáng","amazing","wow",
    "chất lượng","bổ ích","thú vị","hấp dẫn","cuốn","giá trị",
    "ý nghĩa","thanks","cảm ơn","thành công","chiến thắng","win",
    "truyền cảm hứng","đỉnh của chóp","quá đỉnh","hay quá","tốt lắm",
    "đã","quá đã","ngon lành","xịn xò","cháy","wuýp","woa","fire",
    "đẹp trai","xinh đẹp","đẹp quá","xinh","xinh xắn","hiền",
    "siêu","đỉnh kout","ổn áp","thần thái","vibe","siuuu",
    "mê","thương","fan","stan","yêu lắm","iu lắm","hay lắm",
    "tươi","ngon","ok","oke","perfect","love","❤","😍","🥰",
    "👏","💪","👍","💯","🔥","🤩","🎉","✨","xúc động","cảm động",
}

_NEG_WORDS = {
    # Tiêu cực chung
    "chán","tệ","dở","thất vọng","ghét","nhảm","thất bại",
    "vô dụng","fail","chán ghét","buồn","không hay","không tốt",
    "tức","bực","phiền","sai rồi","không đúng","fake","giả",
    "phản đối","dislike","report","xấu hổ","nhục","chê bai",
    "khinh","coi thường","không ra gì","bỏ đi",
    "mid","cringe","toxic","oof","rip","l ","thất vọng",
    "không thích","buồn quá","tệ quá","dở quá","chán quá",
    "😡","🤬","👎","💔","🤮","😞","😔","🤦","😒","🙄",
}

_NEG_PHRASES = [
    "không hay","không đẹp","không tốt","không đỉnh",
    "không chất","chán thật","tệ thật","dở thật",
]

_POS_STRONG = {
    "xuất sắc","tuyệt vời","đỉnh của chóp","quá đỉnh","siêu đỉnh",
    "ngưỡng mộ","truyền cảm hứng","tự hào","❤","😍","🥰","💯",
}

_NEG_STRONG = {
    "ghét","vô dụng","fail","nhảm","thất bại","thất vọng",
    "chán ghét","dislike","😡","🤬","👎","💔","🤮",
}


def _score_comment_text(text: str) -> float:
    """
    Chấm điểm 1 bình luận trong khoảng [-1.0, 1.0].
    Dùng từ điển mở rộng + logic phủ định đơn giản.
    """
    if not text:
        return 0.0
    t = text.lower().strip()

    # Bỏ qua sticker, tag thuần
    if t.startswith("[") and t.endswith("]"):
        return 0.0
    import re as _re
    if _re.fullmatch(r"@\S+(\s+@\S+)*\s*", t):
        return 0.0

    # Phát hiện phủ định đơn giản
    has_neg_phrase = any(p in t for p in _NEG_PHRASES)

    raw = 0.0

    # Cụm phủ định → đảo dương thành âm
    if has_neg_phrase:
        raw -= 0.6
    else:
        # Từ tích cực
        for w in _POS_WORDS:
            if w in t:
                raw += 0.7 if w in _POS_STRONG else 0.4
        # Từ tiêu cực
        for w in _NEG_WORDS:
            if w in t:
                raw -= 0.8 if w in _NEG_STRONG else 0.45

    # Clamp vào [-1, 1]
    return max(-1.0, min(1.0, raw))


def classify_comment(comment: dict) -> dict:
    """Phân loại 1 bình luận thành positive / neutral / negative."""
    text = (comment.get("text", "") or "").strip()
    score = round(_score_comment_text(text), 3)
    THRESHOLD = 0.15
    if score > THRESHOLD:
        label = "positive"
    elif score < -THRESHOLD:
        label = "negative"
    else:
        label = "neutral"
    return {
        "nickname" : comment.get("nickname", "Ẩn danh") or "Ẩn danh",
        "text"     : text,
        "score"    : score,
        "label"    : label,
        "likes"    : comment.get("likes", 0) or 0,
    }


def analyze_comments(video: dict) -> dict:
    """
    Phân tích toàn bộ bình luận của 1 video.
    Trả về: tổng quan, top bình luận, danh sách chi tiết.
    """
    raw_cmts = video.get("commentList", []) or []
    valid = [c for c in raw_cmts if (c.get("text", "") or "").strip()]

    if not valid:
        return {
            "total": 0, "positive": 0, "negative": 0, "neutral": 0,
            "avgScore": 0.0, "topPositive": [], "topNegative": [],
            "comments": [],
        }

    classified = [classify_comment(c) for c in valid]
    classified.sort(key=lambda x: x["likes"], reverse=True)

    pos = [c for c in classified if c["label"] == "positive"]
    neg = [c for c in classified if c["label"] == "negative"]
    neu = [c for c in classified if c["label"] == "neutral"]
    avg = round(sum(c["score"] for c in classified) / len(classified), 3)

    # Top bình luận (sort theo score rồi lấy top)
    top_pos = sorted(pos, key=lambda x: x["score"], reverse=True)[:5]
    top_neg = sorted(neg, key=lambda x: x["score"])[:5]

    return {
        "total"      : len(classified),
        "positive"   : len(pos),
        "negative"   : len(neg),
        "neutral"    : len(neu),
        "avgScore"   : avg,
        "topPositive": top_pos,
        "topNegative": top_neg,
        "comments"   : classified,           # all comments with labels
    }


def comment_sentiment_score(video: dict) -> float:
    """Điểm sentiment trung bình từ bình luận (scalar, dùng cho KNN feature)."""
    result = analyze_comments(video)
    return result["avgScore"]


# ============================================================
# Trend Classification (Section 8 của báo cáo)
# ============================================================

_TREND_DEFS = {
    "evergreen": {"label": "Evergreen Content", "action": "Đầu tư mạnh",  "color": "#4CAF50", "icon": "📚"},
    "viral":     {"label": "Viral Controversy", "action": "Theo dõi sát", "color": "#FF9800", "icon": "🔥"},
    "risk":      {"label": "Brand Risk",        "action": "Pivot ngay",   "color": "#F44336", "icon": "⚠️"},
    "niche":     {"label": "Niche Opportunity", "action": "Test scale",   "color": "#2196F3", "icon": "🔬"},
    "normal":    {"label": "Bình thường",       "action": "Theo dõi",     "color": "#9E9E9E", "icon": "📊"},
}


def classify_trend(video: dict, sentiment: str, cmt_score: float = 0.0) -> dict:
    views    = max(video.get("views", 0) or 0, 1)
    likes    = video.get("likes",    0) or 0
    shares   = video.get("shares",   0) or 0
    collects = video.get("collects", 0) or 0
    comments = video.get("comments", 0) or 0

    like_ratio      = likes    / views
    share_ratio     = shares   / views
    saved_ratio     = collects / views
    comment_density = comments / views

    # Evergreen: saved cao + positive sentiment
    if saved_ratio > 0.012 and sentiment == "positive":
        pattern = "evergreen"
    # Viral: share cao + không phải negative
    elif share_ratio > 0.015 and sentiment != "negative":
        pattern = "viral"
    # Risk: comment nhiều + negative
    elif comment_density > 0.025 and (sentiment == "negative" or cmt_score < -0.08):
        pattern = "risk"
    # Niche: low engagement nhưng positive (nội dung chất, audience nhỏ)
    elif like_ratio < 0.035 and sentiment == "positive":
        pattern = "niche"
    else:
        pattern = "normal"

    return {"pattern": pattern, **_TREND_DEFS[pattern]}


# ============================================================
# Confidence Calibration (Section 9 của báo cáo)
# ============================================================

def confidence_tier(confidence: float) -> str:
    if confidence >= 0.80:
        return "direct"    # Direct prediction (70%)
    elif confidence >= 0.55:
        return "ensemble"  # Ensemble voting (25%)
    else:
        return "review"    # Manual review (5%)


# ============================================================
# Main KNN Runner
# ============================================================

def run_knn(videos: list) -> dict:
    if not videos:
        return {"error": "Không có dữ liệu video"}

    # Pre-compute per-video comment analysis (reuse across sklearn + fallback)
    cmt_analyses = {}
    cmt_scores   = {}
    for v in videos:
        vid = str(v.get("videoId", ""))
        ca  = analyze_comments(v)
        cmt_analyses[vid] = ca
        cmt_scores[vid]   = ca["avgScore"]

    if _HAS_SKLEARN and len(videos) >= 4:
        # Build feature matrix + pseudo-labels
        X_raw, y_raw = [], []
        for v in videos:
            X_raw.append(compute_features(v))
            y_raw.append(heuristic_label(v))

        X = np.array(X_raw, dtype=float)
        y = y_raw

        scaler = StandardScaler()
        X_sc = scaler.fit_transform(X)

        k = min(5, max(1, len(videos) // 3))
        knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="euclidean")
        knn.fit(X_sc, y)

        preds   = knn.predict(X_sc)
        probs   = knn.predict_proba(X_sc)
        classes = list(knn.classes_)

        results = []
        for i, v in enumerate(videos):
            vid       = str(v.get("videoId", ""))
            pred      = preds[i]
            prob_dict = {cls: round(float(probs[i][j]), 3) for j, cls in enumerate(classes)}
            confidence= prob_dict.get(pred, 0.5)
            feats     = compute_features(v)
            views     = max(v.get("views", 0) or 0, 1)

            results.append({
                "videoId"  : vid,
                "desc"     : (v.get("desc", "") or "")[:80],
                "views"    : v.get("views",    0) or 0,
                "likes"    : v.get("likes",    0) or 0,
                "shares"   : v.get("shares",   0) or 0,
                "collects" : v.get("collects", 0) or 0,
                "comments" : v.get("comments", 0) or 0,
                "sentiment": pred,
                "confidence": round(confidence, 3),
                "tier"     : confidence_tier(confidence),
                "probabilities": prob_dict,
                "features" : {
                    "like_ratio"     : round(feats[0] * 100, 3),
                    "share_ratio"    : round(feats[1] * 100, 3),
                    "saved_ratio"    : round(feats[2] * 100, 3),
                    "comment_density": round(feats[3] * 100, 3),
                    "engagement_rate": round(feats[4] * 100, 3),
                },
                "commentSentimentScore": round(cmt_scores.get(vid, 0.0), 3),
                "commentAnalysis"      : cmt_analyses.get(vid, {}),
                "trend": classify_trend(v, pred, cmt_scores.get(vid, 0.0)),
            })
    else:
        # Fallback khi không có sklearn
        results = []
        for v in videos:
            vid  = str(v.get("videoId", ""))
            pred = heuristic_label(v)
            feats= compute_features(v)
            cmt  = cmt_scores.get(vid, 0.0)
            results.append({
                "videoId"  : vid,
                "desc"     : (v.get("desc", "") or "")[:80],
                "views"    : v.get("views",    0) or 0,
                "likes"    : v.get("likes",    0) or 0,
                "shares"   : v.get("shares",   0) or 0,
                "collects" : v.get("collects", 0) or 0,
                "comments" : v.get("comments", 0) or 0,
                "sentiment": pred,
                "confidence": 0.65,
                "tier"     : "ensemble",
                "probabilities": {},
                "features" : {
                    "like_ratio"     : round(feats[0] * 100, 3),
                    "share_ratio"    : round(feats[1] * 100, 3),
                    "saved_ratio"    : round(feats[2] * 100, 3),
                    "comment_density": round(feats[3] * 100, 3),
                    "engagement_rate": round(feats[4] * 100, 3),
                },
                "commentSentimentScore": round(cmt, 3),
                "commentAnalysis"      : cmt_analyses.get(vid, {}),
                "trend": classify_trend(v, pred, cmt),
            })

    # Summary
    sent_counts  = Counter(r["sentiment"] for r in results)
    trend_counts = Counter(r["trend"]["pattern"] for r in results)
    avg_conf = (sum(r["confidence"] for r in results) / len(results)) if results else 0

    return {
        "engine"      : "KNN-Engagement",
        "engineLabel" : f"KNN Engagement ({'scikit-learn' if _HAS_SKLEARN else 'Heuristic'})",
        "hasSklearn"  : _HAS_SKLEARN,
        "total"       : len(results),
        "overview"    : {
            "positive"     : sent_counts.get("positive", 0),
            "negative"     : sent_counts.get("negative", 0),
            "neutral"      : sent_counts.get("neutral",  0),
            "avgConfidence": round(avg_conf, 3),
        },
        "trends": dict(trend_counts),
        "videos": sorted(results, key=lambda x: x["views"], reverse=True),
    }


# ============================================================
# Entry point
# ============================================================

def main():
    try:
        raw = sys.stdin.read().strip()
        if not raw:
            print(json.dumps({"error": "No input data"}), flush=True)
            return
        data = json.loads(raw)

        if isinstance(data, dict) and "videos" in data:
            videos = data["videos"]
        elif isinstance(data, list):
            videos = data
        else:
            print(json.dumps({"error": "Cần danh sách video hoặc {videos:[...]}"}), flush=True)
            return

        result = run_knn(videos)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
