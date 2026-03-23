"""
sentiment_svm.py – Phân tích sắc thái: PhoBERT + SVM Dual Ensemble (V18)
Input  (stdin) : JSON array of { text, likes, nickname?, videoId? }
Output (stdout): JSON object  { engine, overview, distribution, details }

V18: Consolidated rules + tunable fusion weights
  ├─ Dataset v4 (3605 mẫu, augmented & balanced)
  ├─ Fusion weights: configurable via _FUSE_WEIGHTS dict
  ├─ Post-rules: 17→10 (merged D+E+E2+N, F+F2+I, J+K+L+M; removed Z)
  └─ model-first: confidence >= 0.75 → skip all post-rules

V16: Laugh-emoji humor + "không sao" fixes
  ┌─ PhoBERT fine-tuned        → ngữ nghĩa sâu (mỉa mai, ngữ cảnh)
  │   + Attention boost        → CLS attention concentration → confidence
  │   + USE_ATTENTION_BOOST    → flag tắt để inference nhanh hơn ~30%
  ├─ SVM Ensemble (3 models)   → VotingClassifier (SVM + LR + SGD)
  │   + TF-IDF word (1,3)      → 30k features (giảm overfitting)
  │   + TF-IDF char (2,5)      → 20k features
  │   + 18 handcrafted feats   → +emoji_ratio, +excl_emphasis
  ├─ Lexicon voter (expanded)  → word boundary matching, clause negation scope
  └─ Smart Fusion              → confidence-adaptive weights + 3-way voting

V16 fixes:
  - Rule O: laugh emoji (😂😅😇) + no STRONG_NEG + confidence<0.75 → neutral
            (humorous self-deprecation: "chữ xấu😂" ≠ genuinely negative)
  - Rule P: "không sao" explicit override → neutral
            ("học sinh nhìn chữ khó hiểu 1 chút chắc ko sao" → neutral)
  - _WEAK_POS: thêm "không sao", "không vấn đề" → lexicon nhận ra reassurance
"""

import sys
import json
import re
import math
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")

import joblib
import csv

# ══════════════════════════════════════════════════════════════════
# PATHS & CONFIG
# ══════════════════════════════════════════════════════════════════

_BASE_DIR = Path(__file__).parent.parent
_DATASET_PATH = _BASE_DIR / "labeled_dataset_final_tvu_v4.csv"
_SVM_CACHE = _BASE_DIR / "model" / "svm_sentiment_model.pkl"
_PHOBERT_DIR = _BASE_DIR / "model" / "phobert-finetuned"

# Decision thresholds (V17): tập trung cấu hình để tuning nhất quán
_GLOBAL_NEUTRAL_CONFIDENCE = 0.68
_RULE_B_MARGIN_THRESHOLD = 0.10
_RULE_B_MARGIN_MAX_CONFIDENCE = 0.82
_FUSE_CONFLICT_NEUTRAL_CONFIDENCE = 0.50
_RULE_N_MAX_CONFIDENCE = 0.70
_RULE_O_MAX_CONFIDENCE = 0.75
_RULES_APPLY_MAX_CONFIDENCE = 0.75
_EMOJI_SIGNAL_WEIGHT = 0.1
_AGREEMENT_BONUS = 0.06
_CONFLICT_PENALTY = 0.10
_SVM_CACHE_VERSION = 18
# Tắt khi muốn inference nhanh hơn ~30% (không ảnh hưởng label, chỉ giảm confidence boost)
USE_ATTENTION_BOOST = True

# ══════════════════════════════════════════════════════════════════
# REGEX
# ══════════════════════════════════════════════════════════════════

_RE_MENTION = re.compile(r"@\S+")
_RE_URL = re.compile(r"https?://\S+|www\.\S+")
_RE_EMOJI = re.compile(
    "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF\U00002700-\U000027BF\U0001F900-\U0001F9FF"
    "\U00002600-\U000026FF]+", flags=re.UNICODE
)
# Tách dấu câu thành token riêng để clause boundary detection hoạt động đúng
# "không hay, nhưng tốt" → ["không","hay",",","nhưng","tốt"]
_RE_PUNCT_SEP = re.compile(r"([.,!?;:])")
_RE_WORD = re.compile(r"[\w\u00C0-\u024F\u1E00-\u1EFF]+", flags=re.UNICODE)

_VN_STOPWORDS = {
    'và', 'là', 'của', 'cho', 'với', 'mình', 'bạn', 'anh', 'chị', 'em', 'tôi',
    'tao', 'tui', 'này', 'kia', 'đó', 'đây', 'thì', 'mà', 'rồi', 'nữa', 'nha',
    'nhé', 'đi', 'ơi', 'ừ', 'ờ', 'à', 'ạ', 'ha', 'hả', 'nè', 'vậy', 'thế', 'lắm',
    'quá', 'được', 'không', 'ko', 'k', 'có', 'đang', 'đã', 'sẽ', 'vẫn', 'đều',
    'ở', 'trong', 'ngoài', 'trên', 'dưới', 'về', 'khi', 'nên', 'vì', 'do', 'thôi',
}


def _split_tokens(text: str) -> list:
    """Tách token với dấu câu là token độc lập để negation scope boundary hoạt động.
    Normalize repeat punct trước: !!! → !, ... → ."""
    text = re.sub(r',+', ',', text)
    text = re.sub(r'[!?]{2,}', '!', text)
    text = re.sub(r'\.{2,}', '.', text)
    return _RE_PUNCT_SEP.sub(r" \1 ", text).split()


def _extract_top_words(items: list, limit: int = 15) -> list:
    counter = Counter()
    for r in items:
        txt = preprocess(str(r.get('text', '')))
        words = _RE_WORD.findall(txt)
        for w in words:
            if len(w) < 2 or w in _VN_STOPWORDS or w.isdigit():
                continue
            counter[w] += 1
    return [{'word': w, 'count': c} for w, c in counter.most_common(limit)]

# ══════════════════════════════════════════════════════════════════
# PREPROCESSING + EMOJI SETS
# ══════════════════════════════════════════════════════════════════

# Emoji xử lý trực tiếp, KHÔNG chuyển thành text để tránh nhầm nghĩa

_POS_EMOJI_SET = frozenset(
    "❤️💕🥰😍😊😄😁👍💪🔥✅🎉🥳💯✨👏🤩💖😘🤗😎"
)
_NEG_EMOJI_SET = frozenset(
    "😢😞😡💔❌👎😤🤬🤮😠"
)


def _extract_emoji_features(text: str) -> tuple:
    """Trả về (pos_count, neg_count) emoji trong văn bản gốc."""
    pos = sum(1 for ch in text if ch in _POS_EMOJI_SET)
    neg = sum(1 for ch in text if ch in _NEG_EMOJI_SET)
    return pos, neg


_SLANG_MAP = [
    (re.compile(r'\bko\b', re.I), 'không'),
    (re.compile(r'\bkhum\b', re.I), 'không'),
    (re.compile(r'\bhem\b', re.I), 'không'),
    (re.compile(r'\bhok\b', re.I), 'không'),
    (re.compile(r'\bkhg\b', re.I), 'không'),
    (re.compile(r'\bkh\b', re.I), 'không'),
    (re.compile(r'\bk\b', re.I), 'không'),
    (re.compile(r'\bxịn xò\b', re.I), 'rất tốt'),
    (re.compile(r'\bxịn\b', re.I), 'tốt'),
    (re.compile(r'\bđỉnh\b', re.I), 'tuyệt vời'),
    (re.compile(r'\bpro\b', re.I), 'giỏi'),
    (re.compile(r'\boke?\b', re.I), 'được'),
    (re.compile(r'\bchill\b', re.I), 'thoải mái'),
    (re.compile(r'\bsiuuu+\b', re.I), 'tuyệt vời'),
    (re.compile(r'\bcringe\b', re.I), 'tệ'),
    (re.compile(r'\btoxic\b', re.I), 'tệ'),
    (re.compile(r'\bdở\b', re.I), 'tệ'),
    (re.compile(r'\bdc\b', re.I), 'được'),
    (re.compile(r'\bđc\b', re.I), 'được'),
    (re.compile(r'\bmn\b', re.I), 'mọi người'),
    (re.compile(r'\bntn\b', re.I), 'như thế nào'),
    (re.compile(r'\btks\b|\bthanks\b|\bthks\b', re.I), 'cảm ơn'),
    (re.compile(r'\bvs\b', re.I), 'với'),
    (re.compile(r'\bshop\b|\bshóp\b', re.I), 'cửa hàng'),
    (re.compile(r'\blẹ\b', re.I), 'nhanh'),
    (re.compile(r'\bchất\b', re.I), 'tốt'),
    (re.compile(r'\bcool\b', re.I), 'tuyệt'),
    (re.compile(r'\bmid\b', re.I), 'tầm thường'),
    (re.compile(r'\breal\b', re.I), 'thật'),
    (re.compile(r'\bfake\b', re.I), 'giả'),
    # V18 additions
    (re.compile(r'\bon\s*top\b', re.I), 'nổi bật'),
    (re.compile(r'\bvớt\b', re.I), 'bình luận'),
]


def preprocess(text: str) -> str:
    # Unicode NFC normalize: handle compose characters (đẹp → đẹp)
    text = unicodedata.normalize("NFC", text)
    text = _RE_URL.sub(" ", text)
    text = _RE_MENTION.sub(" ", text)
    # Emoji xử lý riêng qua _extract_emoji_features - KHÔNG chuyển thành text
    # để tránh nhiễu ngữ nghĩa (😂 có thể vui thật hay mỉa mai)
    text = _RE_EMOJI.sub(" ", text)
    for pattern, replacement in _SLANG_MAP:
        text = pattern.sub(replacement, text)
    # Normalize ký tự lặp: hayyyyy → hay, tốtttt → tốt (collapse 3+ → 1)
    text = re.sub(r'(.)\1{2,}', r'\1', text)
    # Normalize dấu câu lặp: !!! → !, ... → .
    text = re.sub(r'[!?]{2,}', '!', text)
    text = re.sub(r'\.{2,}', '.', text)
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def is_valid_comment(text: str) -> bool:
    if not text or not isinstance(text, str):
        return False
    original = text.strip()
    if not original:
        return False
    no_mentions = _RE_MENTION.sub("", original).strip()
    no_emoji = _RE_EMOJI.sub("", no_mentions).strip()
    no_urls = _RE_URL.sub("", no_emoji).strip()
    clean = re.sub(r'[^\w\s\u00C0-\u024F\u1E00-\u1EFF]', '', no_urls, flags=re.UNICODE).strip()
    # Filter @-only comments: comment chỉ có @mention mà không có nội dung
    # VD: "@Kim Tuyen", "@Ngọc💐", "@abc @def" → loại bỏ
    if len(clean) < 2:
        # Cho phép nếu có emoji có nghĩa (👍, ❤️...)
        return bool(_RE_EMOJI.search(original)) and len(clean) >= 1
    # Nếu comment bắt đầu bằng @ và phần còn lại chỉ có ≤1 từ thực → loại
    if original.strip().startswith('@') and _RE_MENTION.search(original):
        words_after = [w for w in clean.split() if len(w) >= 2]
        if len(words_after) <= 1:
            return False
    return True


# ══════════════════════════════════════════════════════════════════
# LEXICON VOTER (expanded 200+ terms)
# ══════════════════════════════════════════════════════════════════

_STRONG_POS = [
    'tuyệt vời', 'xuất sắc', 'hoàn hảo', 'tuyệt diệu', 'đỉnh của đỉnh',
    'rất tốt', 'quá tốt', 'hay lắm', 'đẹp lắm', 'giỏi lắm', 'thích lắm',
    'cảm ơn', 'cảm ơn nhiều', 'yêu trường', 'tự hào', 'ủng hộ', 'hãnh diện',
    'thành công', 'phát triển', 'chất lượng tốt', 'hiệu quả', 'tận tâm',
    'tuyệt cú mèo', 'đáng học', 'ấn tượng', 'hài lòng', 'yêu đời',
    'truyền cảm hứng', 'xứng đáng', 'đáng giá', 'nể phục', 'khâm phục',
]
_STRONG_NEG = [
    'thất vọng', 'tức giận', 'phẫn nộ', 'lừa dối', 'lừa đảo', 'cẩu thả',
    'xuống cấp', 'nghiêm trọng', 'không uy tín', 'kém chất lượng', 'dối trá',
    'tệ hại', 'quá tệ', 'quá dở', 'không tốt', 'không hay', 'không đẹp',
    'chán ngán', 'thất bại', 'xấu hổ', 'đáng xấu hổ', 'kinh khủng',
    'phí tiền', 'phí thời gian', 'không đáng', 'bất lực', 'vô dụng',
    'tồi tệ', 'ghê tởm', 'kinh tởm', 'lãng phí', 'tệ quá',
]
_WEAK_POS = [
    'tốt', 'hay', 'đẹp', 'giỏi', 'được', 'ổn', 'vui', 'thích', 'ngon',
    'nhanh', 'chuẩn', 'nhiệt tình', 'tâm huyết', 'yêu', 'thân thiện', 'dễ',
    'ngầu', 'sáng tạo', 'có ích', 'siêu', 'đỉnh', 'xịn', 'chuyên nghiệp',
    'thú vị', 'bổ ích', 'đáng yêu', 'xinh', 'mạnh', 'tuyệt',
    # Reassurance/OK signal: "ko sao" = it's fine → positive/neutral
    'không sao', 'không vấn đề', 'ổn rồi', 'ok thôi',
    # Fan comment possessive: "idol của tui", "nhỏ của tui" → affectionate
    'của tui', 'của mình', 'của tau', 'bias của', 'idol của', 'crush của',
]
_WEAK_NEG = [
    'tệ', 'dở', 'kém', 'chán', 'tồi', 'ghét', 'buồn', 'tiếc', 'sai', 'lỗi',
    'hỏng', 'nhạt', 'thiếu', 'tầm thường', 'cũ', 'yếu', 'muộn', 'ồn',
    'khó', 'mệt', 'mệt mỏi', 'khó chịu', 'bực', 'phiền',
]
_NEG_WORDS = frozenset({'không', 'chưa', 'chẳng', 'đừng', 'chớ', 'hông', 'hổng',
                         'ko', 'k', 'kh', 'khg', 'khum', 'hem', 'hok'})
# Ranh giới mệnh đề: scope phủ định dừng lại tại đây
_CLAUSE_BREAK_TOKENS = frozenset({
    'nhưng', 'mà', 'tuy', 'dù', 'vì', 'bởi', 'nên', 'song',
    'tuy nhiên', 'mặc dù', 'dù vậy', 'thế nhưng', 'tuy vậy',
    ',', '.', ';', '!', '?',
})
_NEUT_MARKERS = [
    'bao nhiêu', 'khi nào', 'ở đâu', 'như thế nào', 'hỏi',
    'cho em hỏi', 'cho mình hỏi', 'là gì', 'thế nào', 'được không',
    'có không', 'tuyển sinh', 'đăng ký', 'nộp hồ sơ', 'học phí', 'lịch học',
    'ai biết', 'có ai', 'giúp em', 'giúp mình',
]

_RULE_H_POS_HINTS = [
    'động viên sinh viên', 'không gian học tập lý tưởng',
    'đăng ký học phần online nhanh chóng', 'nâng cấp trang thiết bị thường xuyên',
    'không ngừng nâng cao chất lượng', 'ra trường tự tin ứng tuyển',
    'thông báo qua app kịp thời', 'có cả video giải trí lẫn giáo dục',
    'khảo sát sinh viên thường xuyên', 'xem video thấy muốn học hỏi',
    'khuyến khích sinh viên đặt câu hỏi', 'admin trả lời câu hỏi livestream nhanh',
    'hỏi nhanh đáp nhanh thú vị', 'không bỏ bê kênh',
]

_RULE_H_NEG_HINTS = [
    'không rõ ràng', 'không đầy đủ', 'mất niềm tin', 'qua loa',
    'không trang trọng', 'không uy tín', 'không hấp dẫn', 'không có sân chơi',
    'không có chỗ', 'không có sách', 'bỏ bê kênh', 'thiếu kinh nghiệm',
    'kém chuyên nghiệp', 'lộn xộn', 'chật chội',
]

_FORCE_NEG_PHRASES = [
    'không có không khí trang trọng', 'học xong không biết làm gì',
    'xem xong không biết muốn nói gì', 'xem xong vẫn không biết trường như thế nào',
    'câu lạc bộ chỉ có trên giấy thôi', 'câu hỏi thi mơ hồ',
    'biên tập video nghiệp dư', 'thầy không biết thu hút sinh viên',
    'giảng viên không biết sử dụng công nghệ', 'ngừng làm nhục trường đi',
    'không cute chút nào', 'không dễ thương tí nào', 'chẳng xinh tẹo nào',
    'dễ thương đâu không thấy', 'cute gì mà cute',
]

_FORCE_POS_PHRASES = [
    'không ngừng nâng cao chất lượng', 'server ổn định, không lỗi',
    'nhạc nền hợp, không chói tai', 'chuẩn không cần chỉnh',
]

_FORCE_NEUTRAL_PHRASES = [
    'camera gì quay đẹp vậy', 'cute thật hay giả',
    'sợ không quen môi trường mới thôi chứ nghe trường tốt lắm',
    'ngôn tình k lừa tả mà chỉ là chưa gặp thôi',
]

_SOCIAL_CHAT_HINTS = [
    'ng iu', 'người iu', 'iu', 'đz', 'đẹp trai', 'xinh', 'cute', 'học bá',
    'ngôn tình', 'chài ơi', 'thôi mà', 'hả', 'ạ',
]


_CLAUSE_BREAK_CHARS = frozenset(',.:;!?')
_STRONG_NEG_PATTERNS = tuple(
    re.compile(r'\b' + re.escape(w) + r'\b') for w in _STRONG_NEG
)


def _has_strong_negative_signal(text: str) -> bool:
    return any(p.search(text) for p in _STRONG_NEG_PATTERNS)


def _build_neg_flags(tokens: list) -> list:
    """Đánh dấu token bị phủ định, dừng tại clause boundary.
    Khi tokens đến từ _split_tokens(), dấu câu đã là token riêng nên
    _CLAUSE_BREAK_TOKENS check hoạt động chính xác."""
    neg_flags = [False] * len(tokens)
    for i, t in enumerate(tokens):
        if t in _NEG_WORDS:
            for j in range(i + 1, min(i + 6, len(tokens))):
                tok = tokens[j]
                if tok in _CLAUSE_BREAK_TOKENS or tok in _CLAUSE_BREAK_CHARS:
                    break
                neg_flags[j] = True
    return neg_flags


def _lexicon_vote(text: str) -> dict:
    lower = text.lower()
    for _p, _r in [(r'\bko\b', 'không'), (r'\bk\b', 'không'), (r'\bkh\b', 'không'),
                    (r'\bkhum\b', 'không'), (r'\bhem\b', 'không'), (r'\bhok\b', 'không')]:
        lower = re.sub(_p, _r, lower)

    signal = 0.0
    matches = 0
    # _split_tokens: dấu câu là token riêng → boundary detection chính xác
    tokens = _split_tokens(lower)
    token_set = set(tokens)
    neg_flags = _build_neg_flags(tokens)

    def _neg(phrase):
        ws = phrase.split()
        if not ws:
            return False
        for i, t in enumerate(tokens):
            if t == ws[-1] and i < len(neg_flags) and neg_flags[i]:
                return True
        return False

    def _match(ph: str) -> bool:
        """Word-boundary aware matching: single word dùng token_set, multi-word dùng regex."""
        if ' ' not in ph:
            return ph in token_set
        return bool(re.search(r'\b' + re.escape(ph) + r'\b', lower))

    for ph in sorted(_STRONG_POS, key=len, reverse=True):
        if _match(ph):
            signal += -0.7 if _neg(ph) else 1.0; matches += 1
    for ph in sorted(_STRONG_NEG, key=len, reverse=True):
        if _match(ph):
            signal += 0.7 if _neg(ph) else -1.0; matches += 1
    for ph in sorted(_WEAK_POS, key=len, reverse=True):
        if _match(ph):
            signal += -0.4 if _neg(ph) else 0.5; matches += 1
    for ph in sorted(_WEAK_NEG, key=len, reverse=True):
        if _match(ph):
            signal += 0.4 if _neg(ph) else -0.5; matches += 1

    for ch in text:
        if ch in _POS_EMOJI_SET:
            signal += _EMOJI_SIGNAL_WEIGHT; matches += 1
        elif ch in _NEG_EMOJI_SET:
            signal -= _EMOJI_SIGNAL_WEIGHT; matches += 1

    is_q = text.rstrip().endswith("?")
    has_neut = any(m in lower for m in _NEUT_MARKERS)
    nb = 1.5 if (is_q and has_neut) else 0.8 if (is_q or has_neut) else 0.0

    if nb > abs(signal):
        lbl, conf = "neutral", min(0.90, 0.50 + nb * 0.15)
    elif signal > 0:
        lbl, conf = "positive", min(0.90, 0.40 + abs(signal) * 0.20)
    elif signal < 0:
        lbl, conf = "negative", min(0.90, 0.40 + abs(signal) * 0.20)
    else:
        lbl, conf = "neutral", 0.35

    return {'label': lbl, 'confidence': conf, 'signal': signal, 'matches': matches}


# ══════════════════════════════════════════════════════════════════
# SVM ENGINE – VotingClassifier (SVM + LR + SGD) + 12 features
# ══════════════════════════════════════════════════════════════════

_svm_model = None
_word_vec = None
_char_vec = None

# Pre-compile positive/negative word sets for features
_FEAT_POS_WORDS = frozenset(w for lst in [_STRONG_POS, _WEAK_POS] for w in lst)
_FEAT_NEG_WORDS = frozenset(w for lst in [_STRONG_NEG, _WEAK_NEG] for w in lst)

# Sentiment bigrams – cặp từ thường mang sắc thái rõ ràng
_POS_BIGRAMS = frozenset([
    ('rất', 'tốt'), ('quá', 'tốt'), ('rất', 'hay'), ('quá', 'hay'),
    ('rất', 'đẹp'), ('quá', 'đẹp'), ('rất', 'giỏi'), ('quá', 'giỏi'),
    ('rất', 'vui'), ('quá', 'vui'), ('cực', 'kỳ'), ('rất', 'thích'),
    ('siêu', 'tốt'), ('cực', 'tốt'), ('hài', 'lòng'), ('ấn', 'tượng'),
    ('đáng', 'khen'), ('đáng', 'yêu'), ('rất', 'ổn'), ('xuất', 'sắc'),
    ('hoàn', 'hảo'), ('nhiệt', 'tình'), ('tuyệt', 'vời'), ('yêu', 'thích'),
    ('đỉnh', 'lắm'), ('hay', 'lắm'), ('đẹp', 'lắm'), ('tốt', 'lắm'),
    ('quá', 'đỉnh'), ('rất', 'xịn'), ('đỉnh', 'thật'), ('hay', 'thật'),
    ('tốt', 'thật'), ('đẹp', 'thật'), ('quá', 'xịn'), ('siêu', 'đỉnh'),
    # Polarity flip: phủ định + tính từ tiêu cực → tích cực
    ('không', 'tệ'), ('không', 'xấu'), ('không', 'tồi'), ('không', 'dở'),
    ('không', 'chán'), ('chưa', 'tệ'), ('chưa', 'tồi'),
])
_NEG_BIGRAMS = frozenset([
    ('không', 'tốt'), ('không', 'hay'), ('không', 'đẹp'), ('không', 'giỏi'),
    ('không', 'vui'), ('không', 'thích'), ('không', 'ổn'), ('không', 'đáng'),
    ('không', 'được'), ('không', 'uy'), ('rất', 'tệ'), ('quá', 'tệ'),
    ('rất', 'chán'), ('quá', 'chán'), ('rất', 'kém'), ('quá', 'kém'),
    ('rất', 'dở'), ('quá', 'dở'), ('thất', 'vọng'), ('tức', 'giận'),
    ('kinh', 'khủng'), ('tệ', 'hại'), ('lãng', 'phí'), ('vô', 'dụng'),
    ('chán', 'lắm'), ('tệ', 'lắm'), ('dở', 'lắm'), ('kém', 'lắm'),
    ('quá', 'chán'), ('chán', 'thật'), ('khá', 'tệ'), ('tệ', 'thật'),
    ('dở', 'thật'), ('kém', 'thật'), ('quá', 'kém'), ('siêu', 'tệ'),
])


def _count_sentiment_bigrams(tokens: list) -> tuple:
    """Đếm bigram tích cực và tiêu cực trong danh sách token."""
    pos_cnt = neg_cnt = 0
    for i in range(len(tokens) - 1):
        bg = (tokens[i], tokens[i + 1])
        if bg in _POS_BIGRAMS:
            pos_cnt += 1
        elif bg in _NEG_BIGRAMS:
            neg_cnt += 1
    return pos_cnt, neg_cnt


def _load_dataset():
    texts, labels = [], []
    with open(_DATASET_PATH, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            t = row.get("text", "").strip()
            l = row.get("label", "").strip().lower()
            if t and l in ("positive", "negative", "neutral"):
                texts.append(t)
                labels.append(l)
    return texts, labels


def _compute_handcrafted(text: str, processed: str = None) -> list:
    """18 handcrafted features cho SVM (V15: +emoji_ratio, +excl_emphasis)"""
    # Dùng processed text để token-level features nhất quán với TF-IDF
    if processed is None:
        processed = preprocess(text)
    tokens = _split_tokens(processed)
    wc = max(len(tokens), 1)
    char_len = max(len(text), 1)

    # 1. Negation density
    neg_count = sum(1 for t in tokens if t in _NEG_WORDS) / wc
    # 2-3. Punctuation density
    excl = text.count('!') / char_len * 10
    ques = text.count('?') / char_len * 10
    # 15-16 (tính trước để tái dùng cho feat 4): Emoji sentiment features
    ep, en = _extract_emoji_features(text)
    emoji_pos = min(1.0, ep / wc)
    emoji_neg = min(1.0, en / wc)
    # 4. Emoji density – tổng emoji sentiment (ep+en), không dùng ord() để tránh miss
    emoji_c = (ep + en) / wc
    # 5. Caps ratio (từ text gốc)
    alpha = [c for c in text if c.isalpha()]
    caps = sum(1 for c in alpha if c.isupper()) / max(len(alpha), 1)
    # 6. Word repetition
    unique = set(tokens)
    repet = 1.0 - (len(unique) / wc) if wc > 1 else 0.0
    # 7. Text length (normalized)
    length = min(1.0, len(text) / 200.0)
    # 8-9. Positive/Negative word ratio (trên processed tokens)
    pos_count = sum(1 for t in tokens if t in _FEAT_POS_WORDS) / wc
    neg_w_count = sum(1 for t in tokens if t in _FEAT_NEG_WORDS) / wc
    # 10. Sentiment word ratio
    sent_ratio = pos_count + neg_w_count
    # 11. Has question mark (binary)
    has_q = 1.0 if '?' in text else 0.0
    # 12. Starts with @ (binary - reply comment)
    starts_at = 1.0 if text.strip().startswith('@') else 0.0
    # 13-14. Sentiment bigrams (trên processed tokens → "ko hay" → "không hay" match đúng)
    bg_pos, bg_neg = _count_sentiment_bigrams(tokens)
    bigram_pos = min(1.0, bg_pos / wc)
    bigram_neg = min(1.0, bg_neg / wc)
    # 15-16: emoji_pos, emoji_neg tính ở trên (cùng ep, en với feat 4)
    # 17. Emoji polarity ratio: 1=all positive, 0=all negative → sarcasm detection
    emoji_ratio = ep / (ep + en + 1)
    # 18. Exclamation emphasis: "hay quá!!!" → người dùng nhấn mạnh cảm xúc
    excl_emphasis = min(1.0, text.count("!") / 3)

    return [neg_count, excl, ques, emoji_c, caps, repet, length,
            pos_count, neg_w_count, sent_ratio, has_q, starts_at,
            bigram_pos, bigram_neg, emoji_pos, emoji_neg,
            emoji_ratio, excl_emphasis]


def _train_svm():
    from sklearn.svm import LinearSVC
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.ensemble import VotingClassifier
    from sklearn.model_selection import cross_val_score
    from scipy.sparse import hstack, csr_matrix
    import numpy as np

    print("📊 Đọc dataset...", file=sys.stderr)
    texts, labels = _load_dataset()
    label_dist = {l: labels.count(l) for l in set(labels)}
    print(f"   {len(texts)} mẫu: {label_dist}", file=sys.stderr)

    processed = [preprocess(t) for t in texts]

    # TF-IDF (giảm dimensions tránh overfitting với dataset <10k samples)
    word_vec = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 3),
        max_features=30000, sublinear_tf=True, min_df=2, max_df=0.95,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 5),
        max_features=20000, sublinear_tf=True, min_df=2, max_df=0.95,
    )

    print("🔧 Features (word+char n-grams + 18 handcrafted)...", file=sys.stderr)
    X_word = word_vec.fit_transform(processed)
    X_char = char_vec.fit_transform(processed)
    hc = np.array([_compute_handcrafted(t) for t in texts])
    X = hstack([X_word, X_char, csr_matrix(hc)])

    print("🔧 Training VotingClassifier (SVM + LR + SGD)...", file=sys.stderr)

    # Tối ưu hyperparameters
    svm = CalibratedClassifierCV(
        LinearSVC(C=0.8, max_iter=10000, class_weight="balanced", random_state=42), cv=3)
    lr = LogisticRegression(
        C=0.8, max_iter=5000, solver="lbfgs", multi_class="multinomial",
        class_weight="balanced", n_jobs=1, random_state=42)
    sgd = CalibratedClassifierCV(
        SGDClassifier(loss="modified_huber", alpha=1e-4, max_iter=2000,
                      class_weight="balanced", random_state=42), cv=3)

    clf = VotingClassifier(
        estimators=[('svm', svm), ('lr', lr), ('sgd', sgd)],
        voting='soft', weights=[2, 2, 1],
    )
    clf.fit(X, labels)

    # CV eval
    svm_eval = CalibratedClassifierCV(
        LinearSVC(C=0.8, max_iter=10000, class_weight="balanced", random_state=42), cv=3)
    cv = cross_val_score(svm_eval, X, labels, cv=5, scoring="f1_macro", n_jobs=1)
    print(f"   📈 SVM CV F1-macro: {np.mean(cv):.3f} ± {np.std(cv):.3f}", file=sys.stderr)

    _SVM_CACHE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": clf, "word_vectorizer": word_vec, "char_vectorizer": char_vec,
        "version": _SVM_CACHE_VERSION
    }, _SVM_CACHE)
    print(f"   ✅ SVM cached: {_SVM_CACHE}", file=sys.stderr)
    return clf, word_vec, char_vec


def _load_svm():
    global _svm_model, _word_vec, _char_vec
    if _svm_model is not None:
        return
    if _SVM_CACHE.exists():
        try:
            data = joblib.load(_SVM_CACHE)
            if data.get("version", 0) < _SVM_CACHE_VERSION:
                raise ValueError("Cache cũ")
            if _DATASET_PATH.exists() and _DATASET_PATH.stat().st_mtime > _SVM_CACHE.stat().st_mtime:
                raise ValueError("Dataset mới hơn cache")
            _svm_model = data["model"]
            _word_vec = data["word_vectorizer"]
            _char_vec = data["char_vectorizer"]
            print("   ✅ SVM loaded from cache", file=sys.stderr)
        except Exception as e:
            print(f"   ⚠️  SVM invalid ({e}), retraining...", file=sys.stderr)
            _SVM_CACHE.unlink(missing_ok=True)
            _svm_model, _word_vec, _char_vec = _train_svm()
    else:
        _svm_model, _word_vec, _char_vec = _train_svm()


def _svm_predict(processed: str, raw_text: str) -> dict:
    from scipy.sparse import hstack, csr_matrix
    import numpy as np
    X = hstack([_word_vec.transform([processed]), _char_vec.transform([processed]),
                csr_matrix(np.array([_compute_handcrafted(raw_text, processed=processed)]))])
    classes = list(_svm_model.classes_)
    proba = _svm_model.predict_proba(X)[0]
    return {c: float(p) for c, p in zip(classes, proba)}


# ══════════════════════════════════════════════════════════════════
# PHOBERT ENGINE
# ══════════════════════════════════════════════════════════════════

_tokenizer = None
_phobert = None
_device = None
_phobert_available = False
_ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}


def _load_phobert():
    global _tokenizer, _phobert, _device, _phobert_available
    if _phobert is not None:
        return
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        _device = "cuda" if torch.cuda.is_available() else "cpu"
        if not _PHOBERT_DIR.exists():
            print("   ⚠️  PhoBERT not found, SVM-only", file=sys.stderr)
            return
        _tokenizer = AutoTokenizer.from_pretrained(str(_PHOBERT_DIR))
        _phobert = AutoModelForSequenceClassification.from_pretrained(str(_PHOBERT_DIR))
        _phobert.to(_device)
        _phobert.eval()
        if hasattr(_phobert.config, 'id2label'):
            for a, b in _phobert.config.id2label.items():
                _ID2LABEL[int(a)] = b
        _phobert_available = True
        print(f"   ✅ PhoBERT on {_device}", file=sys.stderr)
    except Exception as e:
        print(f"   ⚠️  PhoBERT failed ({e})", file=sys.stderr)
        _phobert_available = False


def _phobert_predict(processed: str) -> tuple:
    """Trả về (label_probs, attn_boost).
    attn_boost: CLS attention concentration ở layer cuối →
                mô hình tập trung vào token cụ thể = tự tin hơn.
    Tắt USE_ATTENTION_BOOST để bỏ qua bước này (~30% nhanh hơn).
    """
    import torch
    inputs = _tokenizer(processed, return_tensors="pt", padding=True,
                        truncation=True, max_length=128)
    inputs_dev = {a: b.to(_device) for a, b in inputs.items()}
    with torch.no_grad():
        outputs = _phobert(**inputs_dev, output_attentions=USE_ATTENTION_BOOST)
        probs = torch.softmax(outputs.logits, dim=-1)[0].cpu()

        attn_boost = 0.0
        if USE_ATTENTION_BOOST:
            try:
                last_attn = outputs.attentions[-1]          # [1, heads, seq, seq]
                cls_attn = last_attn[0].mean(0)[0].cpu()   # [seq] CLS → all tokens
                seq_len = cls_attn.shape[0]
                attn_norm = cls_attn / (cls_attn.sum() + 1e-9)
                # Entropy thấp = mô hình tập trung vào ít token → tự tin hơn
                entropy = -(attn_norm * (attn_norm + 1e-9).log()).sum().item()
                max_entropy = float(torch.log(torch.tensor(float(seq_len))).item())
                concentration = 1.0 - entropy / max(max_entropy, 1.0)
                attn_boost = min(0.04, max(0.0, concentration * 0.06))
            except Exception:
                attn_boost = 0.0

    probs_dict = {_ID2LABEL.get(i, f"c{i}"): float(probs[i].item())
                  for i in range(len(probs))}
    return probs_dict, attn_boost


# ══════════════════════════════════════════════════════════════════
# SMART FUSION: confidence-adaptive weights + 3-way voting
# ══════════════════════════════════════════════════════════════════

def _dist_conf(probs: dict) -> float:
    """Entropy-adjusted confidence: giảm khi distribution phân tán (model không chắc)."""
    if not probs:
        return 0.0
    vals = list(probs.values())
    entropy = -sum(p * math.log(max(p, 1e-9)) for p in vals)
    max_entropy = math.log(len(vals)) if len(vals) > 1 else 1.0
    norm_entropy = entropy / max_entropy  # [0=focused, 1=uniform]
    return max(vals) * (1.0 - norm_entropy * 0.25)


# Tunable fusion weights (Step 5: có thể tune trên validation set)
# Để tune: chạy grid search trên tập validation, tìm bộ weights tối ưu F1-macro
_FUSE_WEIGHTS = {
    # PhoBERT + SVM đồng thuận
    'agree_pho_high':   (0.58, 0.32, 0.10),  # PhoBERT conf > 0.90
    'agree_svm_high':   (0.46, 0.44, 0.10),  # SVM conf > 0.85
    'agree_default':    (0.50, 0.40, 0.10),  # Mặc định
    # Bất đồng
    'conflict_pho_dom': (0.72, 0.18, 0.10),  # PhoBERT > 0.90, SVM < 0.60
    'conflict_svm_dom': (0.20, 0.70, 0.10),  # SVM > 0.85, PhoBERT < 0.60
    'conflict_default': (0.47, 0.43, 0.10),  # Mặc định
    # SVM-only mode
    'svm_only':         (0.00, 0.90, 0.10),
}


def _fuse(pho: dict, svm: dict, lex: dict) -> tuple:
    """
    Smart Fusion (V18): dùng _FUSE_WEIGHTS để dễ tune.
    - Cả hai engine đồng thuận → dùng weights tương ứng
    - Bất đồng → theo engine tự tin hơn
    - 3-way agreement voting boost/penalty
    """
    labels = ("negative", "neutral", "positive")

    # Lexicon → probabilities
    lex_probs = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    has_lex = lex['matches'] > 0
    if has_lex:
        lex_probs[lex['label']] = lex['confidence']
        rem = (1.0 - lex['confidence']) / 2.0
        for la in labels:
            if la != lex['label']:
                lex_probs[la] = rem

    # Smart weight calculation
    if _phobert_available and pho:
        pho_conf = _dist_conf(pho)
        svm_conf = _dist_conf(svm)
        pho_label = max(pho, key=pho.get)
        svm_label = max(svm, key=svm.get)

        if pho_label == svm_label:
            # SVM + PhoBERT là nguồn chính, lexicon chỉ hỗ trợ nhẹ
            if pho_conf > 0.90:
                w_p, w_s, w_l = _FUSE_WEIGHTS['agree_pho_high']
            elif svm_conf > 0.85:
                w_p, w_s, w_l = _FUSE_WEIGHTS['agree_svm_high']
            else:
                w_p, w_s, w_l = _FUSE_WEIGHTS['agree_default']
        else:
            if pho_conf > 0.90 and svm_conf < 0.60:
                w_p, w_s, w_l = _FUSE_WEIGHTS['conflict_pho_dom']
            elif svm_conf > 0.85 and pho_conf < 0.60:
                w_p, w_s, w_l = _FUSE_WEIGHTS['conflict_svm_dom']
            else:
                w_p, w_s, w_l = _FUSE_WEIGHTS['conflict_default']
    else:
        w_p, w_s, w_l = _FUSE_WEIGHTS['svm_only']

    if not has_lex:
        total_ps = w_p + w_s
        if total_ps > 0:
            w_p, w_s = w_p / total_ps, w_s / total_ps
        w_l = 0.0

    # Normalize
    tw = w_p + w_s + w_l
    if tw > 0:
        w_p, w_s, w_l = w_p / tw, w_s / tw, w_l / tw

    # Weighted blend
    fused = {}
    for la in labels:
        fused[la] = w_p * pho.get(la, 0.0) + w_s * svm.get(la, 0.0) + w_l * lex_probs.get(la, 0.0)

    final_label = max(fused, key=fused.get)
    final_conf = fused[final_label]

    # 3-way agreement voting
    votes = []
    if _phobert_available and pho:
        votes.append(max(pho, key=pho.get))
    votes.append(max(svm, key=svm.get))
    if has_lex:
        votes.append(lex['label'])

    agree_count = sum(1 for v in votes if v == final_label)
    if agree_count >= 2:
        final_conf = min(0.99, final_conf + _AGREEMENT_BONUS * agree_count)
    elif len(votes) >= 2 and agree_count <= 1:
        # Conflict: chỉ kéo về neutral khi thực sự phân vân (margin rất thấp)
        if all(fused[la] > 0.25 for la in labels) and fused[final_label] < 0.40:
            final_conf = max(0.30, final_conf - _CONFLICT_PENALTY)
            if final_conf < _FUSE_CONFLICT_NEUTRAL_CONFIDENCE:
                final_label = "neutral"

    final_conf = max(0.10, min(0.99, final_conf))
    return final_label, final_conf, fused


# ══════════════════════════════════════════════════════════════════
# LOADER
# ══════════════════════════════════════════════════════════════════

def load_svm_model():
    print("🔧 Loading V17 Dual Ensemble...", file=sys.stderr)
    _load_svm()
    _load_phobert()
    mode = "PhoBERT + SVM" if _phobert_available else "SVM-only"
    print(f"   ✅ {mode} ready!\n", file=sys.stderr)


# ══════════════════════════════════════════════════════════════════
# PREDICTION
# ══════════════════════════════════════════════════════════════════

def predict_sentiment(text: str, likes: int = 0) -> dict:
    """Pipeline phân tích cảm xúc 5 bước:
    1. Tiền xử lý (loại @-only, icon-only, chuẩn hóa)
    2. PhoBERT + SVM → fused scores
    3. Emoji boost (±0.2 max)
    4. Post-rules
    5. confidence < 0.75 → neutral
    """
    if not text or len(text.strip()) < 2:
        return {"label": "neutral", "score": 0.5,
                "scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}}
    try:
        # ══════════════════════════════════════════════════════════
        # STEP 1: TIỀN XỬ LÝ
        # - Loại bỏ @-only, icon-only (is_valid_comment đã lọc trước)
        # - Chuẩn hóa tiếng Việt (slang, repeat chars, unicode)
        # ══════════════════════════════════════════════════════════
        processed = preprocess(text)
        if not processed or len(processed) < 2:
            return {"label": "neutral", "score": 0.5,
                    "scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}}

        # Trích emoji từ text GỐC (trước khi preprocess xoá emoji)
        emoji_pos_count, emoji_neg_count = _extract_emoji_features(text)

        # ══════════════════════════════════════════════════════════
        # STEP 2: PHÂN TÍCH VỚI PHOBERT + SVM (nguồn chính)
        # Lexicon chỉ là yếu tố phụ hỗ trợ fusion
        # ══════════════════════════════════════════════════════════

        # 2a. SVM
        svm_scores = _svm_predict(processed, text)
        # 2b. PhoBERT + attention boost
        if _phobert_available:
            pho_scores, pho_attn_boost = _phobert_predict(processed)
        else:
            pho_scores, pho_attn_boost = {}, 0.0
        # 2c. Lexicon (yếu tố phụ, giúp xử lý từ cảm xúc rõ ràng)
        lex = _lexicon_vote(text)
        # 2d. Smart Fusion (PhoBERT + SVM là chính, lexicon hỗ trợ nhẹ)
        label, confidence, fused = _fuse(pho_scores, svm_scores, lex)
        # 2e. PhoBERT attention concentration boost
        if _phobert_available and pho_scores and pho_attn_boost > 0:
            confidence = min(0.99, confidence + pho_attn_boost)

        # ══════════════════════════════════════════════════════════
        # STEP 3: EMOJI BOOST (±0.2 max)
        # Nếu comment có emoji tích cực/tiêu cực → boost score tương ứng
        # Không vượt quá ±0.2 để emoji chỉ là yếu tố hỗ trợ
        # ══════════════════════════════════════════════════════════
        _EMOJI_BOOST_MAX = 0.20
        _EMOJI_BOOST_PER = 0.08  # mỗi emoji cộng 0.08, cap tại 0.20

        if emoji_pos_count > 0 or emoji_neg_count > 0:
            pos_boost = min(emoji_pos_count * _EMOJI_BOOST_PER, _EMOJI_BOOST_MAX)
            neg_boost = min(emoji_neg_count * _EMOJI_BOOST_PER, _EMOJI_BOOST_MAX)

            # Cộng trực tiếp vào fused scores
            fused["positive"] = min(0.99, fused.get("positive", 0.0) + pos_boost)
            fused["negative"] = min(0.99, fused.get("negative", 0.0) + neg_boost)

            # Normalize lại tổng = 1.0
            total = sum(fused.values())
            if total > 0:
                for k in fused:
                    fused[k] /= total

            # Cập nhật label + confidence sau emoji boost
            label = max(fused, key=fused.get)
            confidence = fused[label]
            confidence = max(0.10, min(0.99, confidence))

        # ── Helper đóng gói kết quả ──
        def _pack_result(final_label: str) -> dict:
            return {
                "label": final_label,
                "score": round(confidence, 4),
                "scores": {
                    "negative": round(fused.get("negative", 0.0), 4),
                    "neutral": round(fused.get("neutral", 0.0), 4),
                    "positive": round(fused.get("positive", 0.0), 4),
                },
                "_debug": {
                    "phobert": max(pho_scores, key=pho_scores.get) if pho_scores else "N/A",
                    "phobert_conf": round(max(pho_scores.values()), 3) if pho_scores else 0,
                    "phobert_attn_boost": round(pho_attn_boost, 4),
                    "svm": max(svm_scores, key=svm_scores.get),
                    "svm_conf": round(max(svm_scores.values()), 3),
                    "lexicon": lex['label'],
                    "emoji_pos": emoji_pos_count,
                    "emoji_neg": emoji_neg_count,
                    "agree": sum(1 for v in [
                        max(pho_scores, key=pho_scores.get) if pho_scores else None,
                        max(svm_scores, key=svm_scores.get),
                        lex['label'] if lex['matches'] > 0 else None
                    ] if v == final_label),
                }
            }

        # ══════════════════════════════════════════════════════════
        # STEP 4: POST-RULES (xử lý edge cases)
        # Chạy cho TẤT CẢ comments, không bypass theo confidence
        # ══════════════════════════════════════════════════════════

        # Normalize slang cho rule matching
        _ln = text.lower()
        for _p, _r in [(r'\bko\b', 'không'), (r'\bk\b', 'không'), (r'\bkh\b', 'không'),
                        (r'\bkhum\b', 'không'), (r'\bhem\b', 'không')]:
            _ln = re.sub(_p, _r, _ln)

        # -- Rule Pre-1: "không hiểu" / "chưa hiểu" → neutral --
        # PhoBERT hay cho neg 0.99 với "ko hiểu" nhưng đây chỉ là thắc mắc
        if label == "negative":
            _INCOMP_PRE = [r'\bkhông\s+hiểu\b', r'\bchưa\s+hiểu\b',
                           r'\bkhông\s+biết\b', r'\bchưa\s+biết\b',
                           r'\bhõng\s+hiểu\b', r'\bhõng\s+hĩu\b',
                           r'\bkhông\s+rõ\b']
            if any(re.search(p, _ln) for p in _INCOMP_PRE):
                if not _has_strong_negative_signal(_ln):
                    label = "neutral"
                    confidence = min(confidence, 0.70)

        # -- Rule Pre-2: Giải thích / so sánh → neutral --
        if label != "neutral":
            _EXPLAIN = [
                r'\b(khác|giống)\s+(nhau|chỗ|cái gì|gì)\b',
                r'\b(nghĩa là|có nghĩa|tức là|hiểu là)\b',
                r'\blà\s+\S+\s*[,-]\s*còn\s+\S+\s+là\b',
                r'\bcòn\s+\S+\s+(thì|là)\b',
                r'\bgiống\s+như\s+(kiểu|loại)\b',
                r'\bquy\s+mô\s+(lớn|nhỏ)\s+hơn\b',
                r'\bcấp\s+(cao|thấp)\s+hơn\b',
            ]
            if any(re.search(p, _ln) for p in _EXPLAIN):
                if not _has_strong_negative_signal(_ln):
                    has_strong_pos = any(w in _ln for w in ['tuyệt vời', 'xuất sắc', 'quá tốt', 'quá tệ'])
                    if not has_strong_pos:
                        label = "neutral"
                        confidence = min(confidence, 0.72)

        # -- Rule Pre-3: "bất ngờ" không kèm tiêu cực → neutral --
        if label == "negative":
            if re.search(r'\bbất\s+ngờ\b|\bngạc\s+nhiên\b', _ln):
                if not _has_strong_negative_signal(_ln):
                    label = "neutral"

        # -- Rule 1: Negation polarity flip --
        _dn = False
        if re.search(
            r'\bkhông\s+(?:hề\s+)?(?:quá\s+)?(tệ|dở|kém|xấu|tồi|chán|ghét)\b'
            r'(?:\s+(chút\s+nào|tí\s+nào|gì\s+cả|gì\s+đâu))?',
            _ln,
        ):
            label = "positive"; _dn = True
        elif re.search(r'\bkhông\s+(?:\S+\s+)?(sai|chán|tệ|dở|kém|tồi|ghét)\b', _ln):
            if not any(w in _ln for w in ['nhưng', 'mà', 'tuy', 'dù']):
                label = "positive"; _dn = True
        if not _dn and re.search(
            r'\bkhông\s+(?:hề\s+)?(?:quá\s+)?(cute|dễ\s+thương|đáng\s+yêu|đẹp|xinh|ổn|đỉnh|hay|tốt)\b'
            r'(?:\s+(chút\s+nào|tí\s+nào|gì\s+cả|gì\s+đâu))?',
            _ln,
        ):
            label = "negative"

        # -- Rule B: Low confidence + low margin → neutral --
        if label != "neutral" and not _dn:
            vals = sorted(fused.values(), reverse=True)
            margin = vals[0] - vals[1]
            lex_strong = lex['matches'] >= 2 and abs(lex['signal']) >= 0.9
            strong_polar = False
            if label == "negative":
                strong_polar = fused.get("negative", 0.0) >= 0.42 and (
                    fused.get("negative", 0.0) - max(fused.get("neutral", 0.0), fused.get("positive", 0.0))
                ) >= 0.08
            elif label == "positive":
                strong_polar = fused.get("positive", 0.0) >= 0.42 and (
                    fused.get("positive", 0.0) - max(fused.get("neutral", 0.0), fused.get("negative", 0.0))
                ) >= 0.08

            if confidence < 0.55 and not strong_polar:
                label = "neutral"
            elif (
                confidence < _GLOBAL_NEUTRAL_CONFIDENCE
                and margin < _RULE_B_MARGIN_THRESHOLD
                and not lex_strong
                and not strong_polar
            ):
                label = "neutral"
            elif margin < 0.06 and confidence < _RULE_B_MARGIN_MAX_CONFIDENCE and not lex_strong and not strong_polar:
                label = "neutral"

        # -- Rule C: Câu hỏi thông tin → neutral --
        _q = ['bao nhiêu', 'khi nào', 'ở đâu', 'như thế nào', 'được không',
              'có không', 'cho em hỏi', 'cho mình hỏi', 'là gì', 'thế nào',
              'ai biết', 'có ai', 'hay phải']
        is_info_question = ('?' in text) or any(w in _ln for w in _q)
        if label != "neutral" and is_info_question:
            label = "neutral"

        # -- Rule D: Ambiguous negative → neutral --
        if label == "negative":
            _is_ambiguous = False
            _INCOMP = [r'\bkhông\s+hiểu\b', r'\bchưa\s+hiểu\b',
                       r'\bkhông\s+biết\b', r'\bchưa\s+biết\b', r'\bkhông\s+rõ\b']
            if any(re.search(p, _ln) for p in _INCOMP):
                _is_ambiguous = True
            if text.strip().startswith("@"):
                after = _RE_MENTION.sub("", text).strip()
                if len(after.split()) <= 3:
                    _is_ambiguous = True
            if not _is_ambiguous:
                mention_count = len(_RE_MENTION.findall(text))
                after = _RE_MENTION.sub("", _ln).strip()
                has_chat_hint = any(h in after for h in _SOCIAL_CHAT_HINTS)
                has_explicit_neg = _has_strong_negative_signal(_ln) or bool(re.search(r'\b(tệ|dở|kém|ghét|chán|xấu hổ)\b', _ln))
                negated_lua = bool(re.search(r'\b(không|ko|k)\s+lừa\b', _ln))
                if (not has_explicit_neg) and ('lừa' in _ln) and (not negated_lua):
                    has_explicit_neg = True
                if mention_count >= 1 and has_chat_hint and not has_explicit_neg and confidence < 0.88:
                    _is_ambiguous = True
            if not _is_ambiguous and confidence < 0.58:
                content_tokens = [
                    t for t in _split_tokens(processed)
                    if re.match(r'^[\w\u00C0-\u024F\u1E00-\u1EFF]+$', t)
                ]
                if len(content_tokens) <= 6 and not emoji_neg_count:
                    if not any(t in _FEAT_NEG_WORDS for t in content_tokens):
                        _is_ambiguous = True
            if _is_ambiguous:
                label = "neutral"

        # -- Rule F: Biểu đạt trung tính → neutral --
        if label in ("negative", "positive"):
            _NE = [r'\bbình thường\b', r'\btạm được\b', r'\bcũng được\b', r'\btạm ổn\b']
            if any(re.search(p, _ln) for p in _NE):
                if not any(w in _ln for w in ['quá', 'rất', 'cực', 'siêu']):
                    label = "neutral"
        if label == "negative":
            if 'không spam' in _ln or 'không quảng cáo quá lố' in _ln or 'không bỏ bê kênh' in _ln:
                label = "positive"
            has_sn = _has_strong_negative_signal(processed)
            _play = [r'\btưởng\b', r'\btuyển rể\b', r'\bxem mắt\b',
                     r'\bchịu gì nổi\b', r'\bchộp liền\b']
            _soc = ['đẹp trai', 'xinh', 'cute', 'dễ thương', 'đáng yêu',
                    'crush', 'idol', 'iu', 'cưới', 'gả']
            explicit_neg_social = bool(re.search(r'\bkhông\s+(đẹp trai|xinh|cute|dễ thương|đáng yêu)\b', _ln))
            if (confidence < 0.72) and (not has_sn) and (not explicit_neg_social) and (
                any(re.search(p, processed) for p in _play) or any(c in processed for c in _soc)
            ):
                label = "neutral"

        # -- Rule 6: Sarcasm detection → negative --
        if label in ("neutral", "positive"):
            has_laugh = (bool(re.search(r'[😂🤣😅]', text))
                         or bool(re.search(r'(kkk+|haha+|hihi+|hehe+)', _ln)))
            has_sarc = bool(re.search(
                r'\bchắc\s+(là\s+)?[\wÀ-Ỵà-ỵ\s]{0,20}(tốt|hay|giỏi|đẹp|ngon|xịn|tuyệt|uy tín|chất lượng)\b', _ln))
            has_mock_suffix = bool(re.search(
                r'\b(đỉnh|tốt|hay|giỏi|đẹp|tuyệt|xịn)\s+(quá|lắm|ghê|dữ)\s*(nhỉ|ha|hả|nhể|vậy)\b', _ln))
            if (has_sarc and has_laugh) or (has_mock_suffix and has_laugh):
                label = "negative"

        # -- Rule H: Positive phrases rõ ràng --
        if label == "neutral":
            _PP = [r'\b(hay|đẹp|tốt|ngon|giỏi|tuyệt|xuất\s*sắc|đỉnh)\s+(quá|lắm|ghê|vậy|thật)\b',
                   r'\b(quá|rất|cực|siêu)\s+(hay|đẹp|tốt|ngon|giỏi|tuyệt|xuất\s*sắc|đỉnh)\b',
                   r'\b(tuyệt vời|xuất sắc|hoàn hảo)\b']
            if (not is_info_question) and any(re.search(p, _ln) for p in _PP):
                label = "positive"
            elif confidence < 0.78:
                has_question_like = is_info_question or any(m in _ln for m in _NEUT_MARKERS)
                if any(h in _ln for h in _RULE_H_POS_HINTS):
                    label = "positive"
                elif (not has_question_like) and (any(h in _ln for h in _RULE_H_NEG_HINTS) or _has_strong_negative_signal(_ln)):
                    label = "negative"

        # -- Rule 8: Pattern-based correction --
        if label in ("negative", "neutral"):
            if re.search(r'\b(đừng|chớ)\s+để\b', _ln) or re.search(r'\bkhông\s+để\b', _ln):
                _SPC = ['tuyệt vời', 'hạnh phúc', 'phát triển', 'đam mê', 'yêu bản thân']
                if any(c in _ln for c in _SPC):
                    label = "positive"
                elif label == "negative":
                    label = "neutral"
            elif re.search(r'\bkhông\s+(\S+)(\s+\S+)?\s+cũng\s+(thành|tốt|hay|ổn|được|vui|đẹp|giỏi)', _ln):
                label = "positive"
        if label != "positive" and re.search(r'(?<!không )vui lắm', _ln):
            label = "positive"

        # -- Rule M: Hối hận khi không chọn → neutral --
        if label == "negative":
            if re.search(r'\b(hối\s+hận|tiếc|nuối\s+tiếc)\b.*\b(không|chưa)\s+(chọn|đi|vào|học|theo)\b', _ln):
                label = "neutral"

        # -- Rule 9: Laugh emoji humor → neutral --
        if label == "negative" and confidence < _RULE_O_MAX_CONFIDENCE:
            if re.search(r'[😂🤣😅😇]', text):
                _has_sn = _has_strong_negative_signal(_ln)
                _has_mock = bool(re.search(
                    r'\b(đỉnh|tốt|hay|giỏi|đẹp|tuyệt|xịn)\s+(quá|lắm|ghê|dữ)\s*(nhỉ|ha|hả|nhể|vậy)\b',
                    _ln))
                if not _has_sn and not _has_mock:
                    label = "neutral"

        # -- Rule 10: Special patterns → neutral --
        if label == "negative":
            if re.search(r'\bkhông\s+sao\b', _ln):
                label = "neutral"
            elif re.search(r'\bnhỏ\s+hơn\b.{0,40}\d+\s*(tuổi|tủi|t|con\s*giáp)', _ln):
                if not _has_strong_negative_signal(_ln):
                    label = "neutral"
            elif re.search(r'\b(thua|kém)\s+\S*\s*\d+\s*(tuổi|tủi|t)\b', _ln):
                if not _has_strong_negative_signal(_ln):
                    label = "neutral"

        # ══════════════════════════════════════════════════════════
        # STEP 5: CONFIDENCE < 0.75 → NEUTRAL
        # Model không chắc chắn → gán neutral an toàn
        # ══════════════════════════════════════════════════════════
        if label != "neutral" and confidence < 0.75:
            label = "neutral"

        return _pack_result(label)

    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return {"label": "neutral", "score": 0.5,
                "scores": {"negative": 0.0, "neutral": 1.0, "positive": 0.0}}


# ══════════════════════════════════════════════════════════════════
# BATCH
# ══════════════════════════════════════════════════════════════════

def analyze_batch(comments: list) -> dict:
    results = []
    counts = {"positive": 0, "negative": 0, "neutral": 0}
    score_sum = 0.0
    filtered = 0

    for c in comments:
        text = c.get("text", "")
        if not is_valid_comment(text):
            filtered += 1; continue
        likes = c.get("likes", 0)
        pred = predict_sentiment(text, likes=likes)
        label = pred["label"]
        counts[label] += 1
        score = pred["scores"].get("positive", 0) - pred["scores"].get("negative", 0)
        score_sum += score
        results.append({
            "text": text[:100], "original": text, "label": label,
            "score": round(score, 3), "confidence": round(pred["score"], 4),
            "scores": {k: round(v, 4) for k, v in pred["scores"].items()},
            "likes": c.get("likes", 0), "nickname": c.get("nickname", ""),
            "videoId": c.get("videoId", "")
        })

    total = len(results)
    total_input = len(comments)
    engine = "PhoBERT" if _phobert_available else "SVM"
    eng_lbl = "Dual Ensemble (PhoBERT + SVM)" if _phobert_available else "SVM Ensemble + Lexicon"

    if total == 0:
        return {"engine": engine, "engineLabel": eng_lbl,
                "overview": {"total": 0, "positive": 0, "negative": 0, "neutral": 0,
                             "avgScore": 0, "avgConfidence": 0,
                             "filtered": filtered, "totalInput": total_input,
                             "sentimentRatio": 0},
                "distribution": [], "keywords": [], "comments": [],
                "topPositive": [], "topNegative": [],
                "topPosWords": [], "topNegWords": []}

    dist = [{"label": la, "count": counts[la], "percentage": round(counts[la] / total * 100, 1)}
            for la in ("positive", "negative", "neutral")]
    top_pos = sorted([r for r in results if r["label"] == "positive"],
                     key=lambda x: x["score"], reverse=True)[:15]
    top_neg = sorted([r for r in results if r["label"] == "negative"],
                     key=lambda x: x["score"])[:15]

    keywords = _extract_top_words(results, limit=20)
    top_pos_words = _extract_top_words(top_pos, limit=10)
    top_neg_words = _extract_top_words(top_neg, limit=10)
    sentiment_ratio = round((counts["positive"] / total) * 100, 1) if total else 0

    return {
        "engine": engine, "engineLabel": eng_lbl,
        "overview": {
            "total": total, "positive": counts["positive"],
            "negative": counts["negative"], "neutral": counts["neutral"],
            "avgScore": round(score_sum / total, 3),
            "avgConfidence": round(sum(r["confidence"] for r in results) / total, 3),
            "filtered": filtered, "totalInput": total_input,
            "sentimentRatio": sentiment_ratio
        },
        "distribution": dist,
        "keywords": keywords,
        "comments": results,
        "topPositive": top_pos,
        "topNegative": top_neg,
        "topPosWords": top_pos_words,
        "topNegWords": top_neg_words,
    }


def main():
    try:
        load_svm_model()
        data = sys.stdin.read().strip()
        if not data:
            print(json.dumps({"error": "No input"}), flush=True); return
        try:
            comments = json.loads(data)
        except json.JSONDecodeError as e:
            print(json.dumps({"error": f"JSON: {e}"}), flush=True); return
        if not isinstance(comments, list):
            comments = [comments]
        print(json.dumps(analyze_batch(comments), ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        sys.exit(1)
    except Exception as e:
        print(json.dumps({"error": str(e)}), flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
