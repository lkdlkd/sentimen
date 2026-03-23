"""
sentiment_py.py – Phân tích sắc thái bình luận TikTok bằng PhoBERT
Input  (stdin) : JSON array of { text, likes, nickname?, videoId? }
Output (stdout): JSON object  { engine, overview, distribution, details }

Usage:
    echo '[{"text":"Tuyệt vời"},{"text":"Tệ quá"}]' | python sentiment_py.py
"""

import sys
import re
import json
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")

# Force UTF-8 I/O on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

# ══════════════════════════════════════════════════════════════════
# TIỀN XỬ LÝ DỮ LIỆU
# ══════════════════════════════════════════════════════════════════

# Regex patterns
_RE_MENTION = re.compile(r"@\S+")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_EMOJI = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF"
    "]+", flags=re.UNICODE
)
_RE_REPEAT = re.compile(r'(.)\1{2,}')
_RE_SPECIAL_CHARS = re.compile(r"[^\w\s\u00C0-\u024F\u1E00-\u1EFF]", re.UNICODE)

# Vietnamese stopwords
_VN_STOP = {
    "là", "và", "của", "có", "trong", "được", "cho", "với", "này", "các",
    "cũng", "đã", "sẽ", "thì", "khi", "như", "hay", "mà", "vì", "để", "nên",
    "đến", "về", "ra", "vào", "lên", "xuống", "đi", "theo", "từ", "qua",
    "tôi", "mình", "em", "anh", "chị", "ơi", "ạ", "nhé", "nha", "thôi", "vậy",
    "đó", "rồi", "lắm", "quá", "rất", "lại", "còn", "thật", "nhiều", "ít",
    "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười",
    "trường", "học", "sinh", "viên", "lớp", "môn", "thầy", "cô", "giờ",
}


def preprocess_text(text: str) -> str:
    """Tiền xử lý text: loại bỏ noise, giữ lại text tiếng Việt sạch"""
    if not text or not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = _RE_URL.sub("", text)
    text = _RE_MENTION.sub("", text)
    # KHÔNG xóa emoji - emoji là signal quan trọng cho sentiment
    # text = _RE_EMOJI.sub("", text)
    text = _RE_REPEAT.sub(r'\1\1', text)
    text = _RE_SPECIAL_CHARS.sub(" ", text)
    text = " ".join(text.split())
    
    return text.strip()


def is_valid_comment(text: str) -> bool:
    """Check xem comment có nội dung thực chất không"""
    if not text or not isinstance(text, str):
        return False
    
    original = text.strip()
    if len(original) == 0:
        return False
    
    # Remove @mentions
    no_mentions = _RE_MENTION.sub("", original).strip()
    
    # Remove emojis
    no_emoji = _RE_EMOJI.sub("", no_mentions).strip()
    
    # Remove URLs
    no_urls = _RE_URL.sub("", no_emoji).strip()
    
    # Remove special chars and whitespace
    clean = re.sub(r'[^\w\s\u00C0-\u024F\u1E00-\u1EFF]', '', no_urls, flags=re.UNICODE).strip()
    
    # Check if has at least 2 meaningful characters after cleaning
    if len(clean) >= 2:
        return True
    
    # Special case: Allow emoji with some text context (at least 1 char)
    # But reject: chỉ toàn emoji hoặc chỉ emoji + special chars
    has_emoji = bool(_RE_EMOJI.search(original))
    has_text_after_cleanup = len(no_emoji) >= 1 and len(clean) >= 1
    
    return has_emoji and has_text_after_cleanup


# ══════════════════════════════════════════════════════════════════
# LOAD MODEL PHOBERT
# ══════════════════════════════════════════════════════════════════

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False
    print("ERROR: transformers or torch not installed", file=sys.stderr)
    sys.exit(1)

# Model paths
_LOCAL_MODEL = Path(__file__).parent.parent / "model" / "phobert-finetuned"
_HUB_MODEL = "vinai/phobert-base"

_tokenizer = None
_model = None
_device = None


def load_model():
    """Load PhoBERT model (trained hoặc base)"""
    global _tokenizer, _model, _device
    
    if _model is not None:
        return
    
    print("🔧 Loading PhoBERT model...", file=sys.stderr)
    
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"   Device: {_device}", file=sys.stderr)
    
    # Try loading trained model first
    if _LOCAL_MODEL.exists():
        model_path = str(_LOCAL_MODEL)
        print(f"   ✅ Using trained model: {model_path}", file=sys.stderr)
    else:
        model_path = _HUB_MODEL
        print(f"   ⚠️  Trained model not found, using base: {model_path}", file=sys.stderr)
    
    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_path)
        _model = AutoModelForSequenceClassification.from_pretrained(model_path)
        _model.to(_device)
        _model.eval()
        print("   ✅ Model loaded successfully!\n", file=sys.stderr)
    except Exception as e:
        print(f"   ❌ ERROR loading model: {e}", file=sys.stderr)
        sys.exit(1)


# ══════════════════════════════════════════════════════════════════
# PHÂN TÍCH SẮC THÁI
# ══════════════════════════════════════════════════════════════════

def predict_sentiment(text: str) -> dict:
    """Predict sentiment cho một text"""
    if not text or len(text.strip()) < 2:
        return {
            "label": "neutral",
            "score": 0.5,
            "scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        }
    
    # Preprocess
    clean_text = preprocess_text(text)
    
    if not clean_text or len(clean_text) < 2:
        return {
            "label": "neutral",
            "score": 0.5,
            "scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        }
    
    try:
        # Tokenize
        inputs = _tokenizer(
            clean_text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        )
        inputs = {k: v.to(_device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = _model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0].cpu()
        
        # Get predictions
        predicted_class = torch.argmax(probs).item()
        
        # Map labels
        if hasattr(_model.config, 'id2label'):
            label_map = _model.config.id2label
        else:
            label_map = {0: "negative", 1: "neutral", 2: "positive"}
        
        predicted_label = label_map.get(predicted_class, "neutral")
        confidence = float(probs[predicted_class].item())
        
        # All scores
        scores_dict = {}
        for idx, label_name in label_map.items():
            scores_dict[label_name] = float(probs[idx].item())
        
        return {
            "label": predicted_label,
            "score": confidence,
            "scores": scores_dict
        }
    
    except Exception as e:
        print(f"ERROR in prediction: {e}", file=sys.stderr)
        return {
            "label": "neutral",
            "score": 0.5,
            "scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}
        }


def analyze_batch(comments: list) -> dict:
    """Phân tích batch comments, trả về kết quả tổng hợp"""
    results = []
    label_counts = {"positive": 0, "negative": 0, "neutral": 0}
    score_sum = 0.0
    filtered_count = 0
    
    for comment in comments:
        text = comment.get("text", "")
        
        # Skip invalid comments (chỉ @tag, chỉ emoji, etc.)
        if not is_valid_comment(text):
            filtered_count += 1
            continue
        
        # Predict
        prediction = predict_sentiment(text)
        label = prediction["label"]
        label_counts[label] += 1
        
        # Calculate score (-1 to +1 range)
        scores = prediction["scores"]
        score = scores.get("positive", 0) - scores.get("negative", 0)
        score_sum += score
        
        # Store result
        results.append({
            "text": text[:100],
            "original": text,
            "label": label,
            "score": round(score, 3),
            "confidence": round(prediction["score"], 4),
            "scores": {k: round(v, 4) for k, v in prediction["scores"].items()},
            "likes": comment.get("likes", 0),
            "nickname": comment.get("nickname", ""),
            "videoId": comment.get("videoId", "")
        })
    
    # Statistics
    total = len(results)  # Count only analyzed comments
    total_input = len(comments)
    
    if total == 0:
        return {
            "engine": "PhoBERT",
            "engineLabel": "PhoBERT Sentiment Analysis",
            "overview": {
                "total": 0,
                "positive": 0,
                "negative": 0,
                "neutral": 0,
                "avgScore": 0.0,
                "avgConfidence": 0.0,
                "filtered": filtered_count,
                "totalInput": total_input
            },
            "distribution": [],
            "keywords": [],
            "comments": [],
            "topPositive": [],
            "topNegative": [],
            "topPosWords": [],
            "topNegWords": []
        }
    
    # Distribution (as array for .map() in Node.js)
    distribution = [
        {"label": "positive", "percentage": round(label_counts["positive"] / total * 100, 1)},
        {"label": "negative", "percentage": round(label_counts["negative"] / total * 100, 1)},
        {"label": "neutral", "percentage": round(label_counts["neutral"] / total * 100, 1)}
    ]
    
    # Top positive/negative comments
    sorted_by_score = sorted(results, key=lambda x: x["score"], reverse=True)
    top_positive = [c for c in sorted_by_score[:15] if c["score"] > 0]
    top_negative = [c for c in sorted_by_score[-15:] if c["score"] < 0]
    top_negative.reverse()
    
    # Extract keywords (all)
    keywords = extract_keywords([r["original"] for r in results])
    
    # Split keywords by sentiment
    pos_texts = [r["original"] for r in results if r["label"] == "positive"]
    neg_texts = [r["original"] for r in results if r["label"] == "negative"]
    top_pos_words = extract_keywords(pos_texts, top_n=10) if pos_texts else []
    top_neg_words = extract_keywords(neg_texts, top_n=10) if neg_texts else []
    
    # Model info
    model_type = "Trained (Fine-tuned)" if _LOCAL_MODEL.exists() else "Base"
    
    return {
        "engine": "PhoBERT",
        "engineLabel": f"PhoBERT ({model_type})",
        "overview": {
            "total": total,
            "positive": label_counts["positive"],
            "negative": label_counts["negative"],
            "neutral": label_counts["neutral"],
            "avgScore": round(score_sum / total, 3),
            "avgConfidence": round(sum(r["confidence"] for r in results) / total, 3),
            "filtered": filtered_count,
            "totalInput": total_input
        },
        "distribution": distribution,
        "keywords": keywords[:15],
        "comments": results,
        "topPositive": top_positive,
        "topNegative": top_negative,
        "topPosWords": top_pos_words,
        "topNegWords": top_neg_words
    }


# ══════════════════════════════════════════════════════════════════
# KEYWORD EXTRACTION
# ══════════════════════════════════════════════════════════════════

def extract_keywords(texts: list, top_n: int = 15) -> list:
    """Extract top keywords"""
    words = []
    
    for text in texts:
        clean = preprocess_text(text)
        tokens = clean.split()
        words.extend([w for w in tokens if len(w) > 2 and w not in _VN_STOP])
    
    freq = Counter(words)
    top_words = freq.most_common(top_n)
    
    return [{"word": word, "count": count} for word, count in top_words]


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    """Main function"""
    try:
        # Load model
        load_model()
        
        # Read input from stdin
        input_data = sys.stdin.read().strip()
        
        if not input_data:
            print(json.dumps({"error": "No input data"}), flush=True)
            return
        
        # Parse JSON
        try:
            comments = json.loads(input_data)
        except json.JSONDecodeError as e:
            print(json.dumps({"error": f"Invalid JSON: {e}"}), flush=True)
            return
        
        if not isinstance(comments, list):
            comments = [comments]
        
        # Analyze
        result = analyze_batch(comments)
        
        # Output JSON
        print(json.dumps(result, ensure_ascii=False), flush=True)
    
    except KeyboardInterrupt:
        print(json.dumps({"error": "Interrupted"}), flush=True)
        sys.exit(1)
    except Exception as e:
        print(json.dumps({"error": str(e)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

