"""
augment_dataset.py – Tăng cường dataset cho sentiment analysis
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Input:  labeled_dataset_final_tvu_v3.csv (2622 mẫu)
Output: labeled_dataset_final_tvu_v4.csv (~3500+ mẫu, cân bằng hơn)

Kỹ thuật:
  1. Synonym Replacement – Thay từ đồng nghĩa tiếng Việt
  2. Random Deletion   – Xóa ngẫu nhiên 1-2 từ
  3. Template Gen       – Tạo mẫu negative/positive từ template
  4. Deduplication      – Loại mẫu trùng lặp

Mục tiêu:
  - Negative: 604 → ~1000
  - Positive: 968 → ~1000
  - Neutral:  1050 → giữ nguyên
"""

import csv
import sys
import random
import re
import unicodedata
from pathlib import Path
from collections import Counter

random.seed(42)

INPUT_FILE = Path(__file__).parent / "labeled_dataset_final_tvu_v3.csv"
OUTPUT_FILE = Path(__file__).parent / "labeled_dataset_final_tvu_v4.csv"

# ══════════════════════════════════════════════════════════════════
# SYNONYM MAP – Từ đồng nghĩa tiếng Việt cho replacement
# ══════════════════════════════════════════════════════════════════

_POS_SYNONYMS = {
    'tốt': ['hay', 'ổn', 'chất', 'ngon'],
    'hay': ['tốt', 'hấp dẫn', 'thú vị'],
    'đẹp': ['xinh', 'lung linh', 'đẹp mắt'],
    'giỏi': ['xuất sắc', 'tài năng', 'siêu'],
    'tuyệt vời': ['xuất sắc', 'hoàn hảo', 'tuyệt diệu'],
    'thích': ['yêu', 'mê', 'ưng'],
    'nhiệt tình': ['tận tâm', 'tận tình', 'chu đáo'],
    'chuyên nghiệp': ['bài bản', 'chỉn chu', 'nghiêm túc'],
    'hiện đại': ['tiên tiến', 'mới mẻ', 'tối tân'],
    'sáng tạo': ['độc đáo', 'mới lạ', 'khác biệt'],
    'tự hào': ['hãnh diện', 'hào hứng', 'vinh dự'],
    'cảm ơn': ['thanks', 'tks', 'cám ơn'],
    'lắm': ['quá', 'ghê', 'vậy'],
    'quá': ['lắm', 'cực', 'siêu'],
    'rất': ['cực kỳ', 'vô cùng', 'hết sức'],
    'nhanh': ['lẹ', 'mau', 'tốc độ'],
    'vui': ['hạnh phúc', 'phấn khích', 'thích thú'],
}

_NEG_SYNONYMS = {
    'tệ': ['dở', 'kém', 'tồi'],
    'dở': ['tệ', 'kém', 'nhạt'],
    'kém': ['tệ', 'yếu', 'tồi'],
    'chán': ['nhạt', 'buồn', 'nhàm'],
    'xấu': ['tệ', 'xấu xí', 'ghê'],
    'lỗi': ['hỏng', 'sai', 'bug'],
    'chậm': ['muộn', 'lề mề', 'ì ạch'],
    'khó': ['phức tạp', 'rắc rối', 'nan giải'],
    'thiếu': ['không có', 'không đủ', 'hết'],
    'tức': ['bực', 'giận', 'khó chịu'],
    'thất vọng': ['chán nản', 'hụt hẫng', 'buồn'],
    'phí': ['lãng phí', 'uổng', 'tốn'],
    'ồn': ['ầm ĩ', 'ồn ào', 'náo loạn'],
    'cũ': ['lạc hậu', 'xưa', 'lỗi thời'],
    'lắm': ['quá', 'ghê', 'vậy'],
    'quá': ['lắm', 'cực', 'siêu'],
}

# ══════════════════════════════════════════════════════════════════
# TEMPLATES – Tạo mẫu mới từ pattern phổ biến
# ══════════════════════════════════════════════════════════════════

_NEG_TEMPLATES = [
    # Trường học
    "Cơ sở vật chất {adj} quá",
    "Giảng viên dạy {adj}",
    "Chất lượng đào tạo {adj}",
    "Phòng học {adj}, không ai quan tâm",
    "Thư viện {adj}, thiếu sách",
    "Canteen {adj}, đồ ăn không ngon",
    "Ký túc xá {adj}",
    "Wi-Fi trường {adj}, chập chờn",
    "Dịch vụ sinh viên {adj}",
    "Bãi giữ xe {adj}",
    "Nhà vệ sinh {adj}",
    "Cán bộ hành chính thái độ {adj}",
    # Video/Content
    "Video {adj}, không có nội dung",
    "Âm thanh {adj}, nghe không rõ",
    "Hình ảnh {adj}, không rõ nét",
    "Nội dung {adj}, không hữu ích",
    "Biên tập video {adj}",
    "Thumbnail {adj}, không hấp dẫn",
    # General negative
    "Quá {adj}, không chấp nhận được",
    "Ngày càng {adj}",
    "{adj} lắm, cần cải thiện",
    "Thật sự rất {adj}",
]

_NEG_ADJECTIVES = [
    'tệ', 'dở', 'kém', 'tồi', 'xuống cấp', 'cũ kỹ', 'bẩn',
    'chật', 'ồn', 'nhạt nhẽo', 'lộn xộn', 'thiếu chuyên nghiệp',
    'kém chất lượng', 'nghiệp dư', 'qua loa',
]

_POS_TEMPLATES = [
    # Trường học
    "Cơ sở vật chất {adj}",
    "Giảng viên dạy {adj}",
    "Chất lượng đào tạo {adj}",
    "Phòng học {adj}, hiện đại",
    "Thư viện {adj}",
    "Canteen {adj}, đồ ăn ngon",
    "Ký túc xá {adj}",
    "Dịch vụ sinh viên {adj}",
    # Video/Content
    "Video {adj}, xem hoài không chán",
    "Âm thanh {adj}, nghe rõ ràng",
    "Nội dung {adj}, học được nhiều",
    "Biên tập video {adj}",
    # General positive
    "Quá {adj} luôn",
    "{adj} lắm, ủng hộ",
    "Thật sự rất {adj}",
    "{adj} quá trời",
]

_POS_ADJECTIVES = [
    'tốt', 'hay', 'đẹp', 'tuyệt vời', 'xuất sắc', 'chuyên nghiệp',
    'sạch sẽ', 'rộng rãi', 'thoáng mát', 'hiện đại', 'chu đáo',
    'chất lượng', 'ấn tượng', 'bổ ích', 'hữu ích',
]

# Thêm mẫu negative đặc thù cho bình luận TikTok/YouTube
_EXTRA_NEG_SAMPLES = [
    # Phàn nàn về trường
    "Học phí cao mà chất lượng không xứng đáng",
    "Giáo trình cũ, không cập nhật",
    "Thiếu trang thiết bị thực hành",
    "Không có chỗ để xe, sinh viên khổ",
    "Phòng máy ít, phải chờ đợi lâu",
    "Giảng viên hay đi muộn",
    "Điểm danh khắt khe nhưng dạy không ra gì",
    "Thông báo lịch thi muộn, sinh viên không kịp chuẩn bị",
    "Đăng ký môn học khó khăn, hệ thống hay lỗi",
    "Ký túc xá chật, nóng, không có máy lạnh",
    "Canteen đắt mà không ngon",
    "Bảo vệ thái độ xấu với sinh viên",
    "Trường không quan tâm đời sống sinh viên",
    "Ra trường khó xin việc",
    "Tốt nghiệp rồi mà vẫn thất nghiệp",
    "Bằng cấp không được công nhận ở nhiều nơi",
    "Không có sân chơi cho sinh viên",
    "Phòng học nóng, máy lạnh hỏng",
    "Lớp đông quá, không học được gì",
    "Giảng viên đọc slide, không giải thích",
    # Phàn nàn về video/content
    "Video dài lê thê, không ai muốn xem",
    "Chất lượng video ngày càng giảm",
    "Content nhàm chán, lặp đi lặp lại",
    "Không biết edit video, nghiệp dư",
    "Âm thanh rè, không nghe nổi",
    "Video quảng cáo nhiều quá, khó chịu",
    "Xem xong không biết muốn truyền tải gì",
    "Content không có chiều sâu",
    "Video copy ý tưởng người khác",
    "Chẳng có gì mới mẻ cả",
    # Phàn nàn general
    "Ngày càng đi xuống",
    "Chất lượng không bằng ngày xưa",
    "Không đáng để đầu tư thời gian",
    "Phí thời gian xem cái này",
    "Ai review trường này tốt chắc chưa học ở đây",
    "Quảng cáo sai sự thật",
    "Nói hay hơn hát, thực tế khác xa",
    "Chỉ có vỏ bọc đẹp thôi",
    "Nói nhiều làm ít",
    "Đừng tin mấy video quảng cáo này",
    "Tốn tiền mà không thu được gì",
    "Thất vọng với chất lượng",
    "Kỳ vọng một đằng, thực tế một nẻo",
    "Không như kỳ vọng",
    "Quá thất vọng",
    "Mất thời gian vô ích",
    "Lãng phí tiền bạc",
    "Chẳng khác gì lừa đảo",
    "Phí tiền học phí",
    "Thất bại toàn tập",
    # Sareasm / mỉa mai
    "Chắc là hay lắm nhỉ 😂",
    "Đỉnh quá ha 😂",
    "Tốt lắm luôn á 😅",
    "Chuyên nghiệp ghê 🤣",
    "Hay dữ vậy ta 😂",
    "Xịn quá nhỉ 😅",
    "Đầu tư dữ vậy 🤣",
    # Emoji negative
    "Tệ quá 😢",
    "Chán luôn 😞",
    "Thất vọng 💔",
    "Không chấp nhận được 😡",
    "Quá tệ 😤",
    "Buồn quá 😢😢",
    "Bực mình ghê 😤",
]

_EXTRA_POS_SAMPLES = [
    # Khen trường
    "Cơ sở vật chất ngày càng đẹp",
    "Giảng viên tận tâm, dạy dễ hiểu",
    "Trường có nhiều hoạt động thú vị cho sinh viên",
    "Môi trường học tập thân thiện",
    "Ra trường có việc làm ngay",
    "Bằng cấp được đánh giá cao",
    "Nhiều học bổng cho sinh viên giỏi",
    "Ký túc xá sạch sẽ, thoáng mát",
    "Thầy cô rất nhiệt tình giải đáp",
    "Hệ thống đăng ký môn học dễ dùng",
    # Khen video/content
    "Video chất lượng cao, edit đẹp",
    "Nội dung bổ ích, học được nhiều điều",
    "Âm thanh rõ ràng, dễ nghe",
    "Content sáng tạo, không nhàm chán",
    "Xem xong thấy yêu trường hơn",
    "Edit video chuyên nghiệp quá",
    # Fan comment
    "Dễ thương quá trời 🥰",
    "Cute dữ vậy 💕",
    "Visual đỉnh cao ⭐",
    "Xinh quá đi 😍",
    "Xin vía thi đỗ nha 🥰",
    "Iu dạ ❤️",
    "Idol của tui đó 💖",
]

# ══════════════════════════════════════════════════════════════════
# AUGMENTATION FUNCTIONS
# ══════════════════════════════════════════════════════════════════

def _synonym_replace(text: str, synonym_map: dict, n_replacements: int = 1) -> str:
    """Thay n từ bằng từ đồng nghĩa."""
    words = text.split()
    if len(words) < 3:
        return None

    replaceable = [(i, w.lower()) for i, w in enumerate(words) if w.lower() in synonym_map]
    if not replaceable:
        return None

    random.shuffle(replaceable)
    new_words = words.copy()
    replaced = 0
    for idx, word in replaceable:
        if replaced >= n_replacements:
            break
        synonyms = synonym_map[word]
        new_words[idx] = random.choice(synonyms)
        replaced += 1

    result = ' '.join(new_words)
    return result if result != text else None


def _random_delete(text: str, p: float = 0.15) -> str:
    """Xóa ngẫu nhiên mỗi từ với xác suất p. Giữ tối thiểu 3 từ."""
    words = text.split()
    if len(words) <= 3:
        return None

    new_words = [w for w in words if random.random() > p]
    if len(new_words) < 3:
        new_words = random.sample(words, max(3, len(words) // 2))

    result = ' '.join(new_words)
    return result if result != text and len(result) >= 5 else None


def _generate_from_templates(templates: list, adjectives: list, n: int) -> list:
    """Tạo n mẫu mới từ template + adj."""
    results = []
    seen = set()
    attempts = 0
    while len(results) < n and attempts < n * 5:
        template = random.choice(templates)
        adj = random.choice(adjectives)
        text = template.format(adj=adj)
        if text not in seen:
            seen.add(text)
            results.append(text)
        attempts += 1
    return results


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    # ── Load dataset ──
    print("📁 Đọc dataset gốc...")
    rows = []
    with open(INPUT_FILE, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            text = row.get("text", "").strip()
            label = row.get("label", "").strip().lower()
            if text and label in ("positive", "negative", "neutral"):
                rows.append({"text": text, "label": label})

    counts = Counter(r["label"] for r in rows)
    print(f"   Gốc: {len(rows)} mẫu — {dict(counts)}")

    existing_texts = set(r["text"].lower().strip() for r in rows)

    def _add_unique(text: str, label: str, source: str) -> bool:
        """Thêm mẫu nếu chưa trùng."""
        key = text.lower().strip()
        if key in existing_texts or len(key) < 5:
            return False
        existing_texts.add(key)
        rows.append({"text": text, "label": label})
        return True

    # ── Step 1: Synonym Replacement cho NEGATIVE ──
    print("\n🔄 Synonym Replacement (negative)...")
    neg_rows = [r for r in rows if r["label"] == "negative"]
    added_syn_neg = 0
    for r in neg_rows:
        for _ in range(2):  # Thử 2 lần cho mỗi mẫu
            aug = _synonym_replace(r["text"], _NEG_SYNONYMS)
            if aug and _add_unique(aug, "negative", "syn_neg"):
                added_syn_neg += 1
    print(f"   +{added_syn_neg} mẫu negative (synonym)")

    # ── Step 2: Random Deletion cho NEGATIVE ──
    print("🗑️ Random Deletion (negative)...")
    added_del_neg = 0
    for r in neg_rows:
        aug = _random_delete(r["text"])
        if aug and _add_unique(aug, "negative", "del_neg"):
            added_del_neg += 1
    print(f"   +{added_del_neg} mẫu negative (deletion)")

    # ── Step 3: Template Generation cho NEGATIVE ──
    print("📝 Template Generation (negative)...")
    target_neg = 1050  # Cân bằng với neutral
    current_neg = sum(1 for r in rows if r["label"] == "negative")
    need_neg = max(0, target_neg - current_neg)
    gen_neg = _generate_from_templates(_NEG_TEMPLATES, _NEG_ADJECTIVES, need_neg)
    added_gen_neg = 0
    for text in gen_neg:
        if _add_unique(text, "negative", "template_neg"):
            added_gen_neg += 1
    print(f"   +{added_gen_neg} mẫu negative (template)")

    # ── Step 4: Extra negative samples ──
    print("➕ Extra negative samples...")
    added_extra_neg = 0
    for text in _EXTRA_NEG_SAMPLES:
        if _add_unique(text, "negative", "extra_neg"):
            added_extra_neg += 1
    print(f"   +{added_extra_neg} mẫu negative (extra)")

    # ── Step 5: Synonym Replacement cho POSITIVE (nhẹ, chỉ cần thêm ~50) ──
    print("\n🔄 Synonym Replacement (positive)...")
    pos_rows = [r for r in rows if r["label"] == "positive"][:100]
    added_syn_pos = 0
    for r in pos_rows:
        aug = _synonym_replace(r["text"], _POS_SYNONYMS)
        if aug and _add_unique(aug, "positive", "syn_pos"):
            added_syn_pos += 1
    print(f"   +{added_syn_pos} mẫu positive (synonym)")

    # ── Step 6: Extra positive samples ──
    print("➕ Extra positive samples...")
    added_extra_pos = 0
    for text in _EXTRA_POS_SAMPLES:
        if _add_unique(text, "positive", "extra_pos"):
            added_extra_pos += 1
    print(f"   +{added_extra_pos} mẫu positive (extra)")

    # ── Step 7: Template gen nếu positive vẫn thiếu ──
    current_pos = sum(1 for r in rows if r["label"] == "positive")
    if current_pos < 1050:
        need_pos = 1050 - current_pos
        gen_pos = _generate_from_templates(_POS_TEMPLATES, _POS_ADJECTIVES, need_pos)
        added_gen_pos = 0
        for text in gen_pos:
            if _add_unique(text, "positive", "template_pos"):
                added_gen_pos += 1
        print(f"   +{added_gen_pos} mẫu positive (template)")

    # ── Shuffle and save ──
    random.shuffle(rows)

    final_counts = Counter(r["label"] for r in rows)
    print(f"\n{'='*60}")
    print(f"📊 KẾT QUẢ:")
    print(f"{'='*60}")
    print(f"   Gốc:  {sum(counts.values())} mẫu — {dict(counts)}")
    print(f"   Mới:  {len(rows)} mẫu — {dict(final_counts)}")
    print(f"   Tăng: +{len(rows) - sum(counts.values())} mẫu")
    print()
    for label in ["negative", "neutral", "positive"]:
        old = counts.get(label, 0)
        new = final_counts.get(label, 0)
        pct = new / len(rows) * 100
        bar = '█' * int(pct / 2)
        print(f"   {label:10s}: {old:4d} → {new:4d} ({pct:.1f}%) {bar}")

    # ── Save ──
    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["text", "label"])
        writer.writeheader()
        for r in rows:
            writer.writerow({"text": r["text"], "label": r["label"]})

    print(f"\n✅ Đã lưu: {OUTPUT_FILE}")
    print(f"   Upload file này lên Google Colab thay cho dataset cũ!")


if __name__ == "__main__":
    main()
