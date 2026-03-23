import csv
import sys
import re
from pathlib import Path

DATASET = Path(r"d:\thuctap\buoi1\labeled_dataset_final_tvu_v3.csv")
BACKUP = Path(r"d:\thuctap\buoi1\labeled_dataset_final_tvu_v3.backup_before_clean.csv")

DIACRITIC_RE = re.compile(r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]", re.IGNORECASE)
EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\u2600-\u26FF"
    "]+",
    flags=re.UNICODE,
)
CLASS_CODE_RE = re.compile(r"\b(?:DA\d{2}[A-Z]{2,}|K\d{4,}|[A-Z]{2,}\d{2,}[A-Z]*)\b")
MENTION_ONLY_RE = re.compile(r"^(?:@\S+\s*)+$")

EN_NOISE_WORDS = {
    "oppa", "chill", "slay", "visual", "pretty", "girl", "inbox",
    "meta", "photoshop", "follow", "follower", "hashtag", "trend",
}

TEENCODE_NOISE = {
    "khong", "khongg", "hok", "ko", "k", "dc", "dth", "iu", "ib",
}


def normalize_text(text: str) -> str:
    text = (text or "").strip()
    text = text.replace("\u200b", " ").replace("\ufeff", " ")
    text = EMOJI_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.;:-")
    return text


def is_clean_vietnamese(text: str) -> bool:
    if not text:
        return False
    if len(text) < 8:
        return False
    if MENTION_ONLY_RE.match(text):
        return False
    if CLASS_CODE_RE.search(text):
        return False

    lower = text.lower()
    words = re.findall(r"[a-zA-Zà-ỹÀ-ỸđĐ]+", lower)
    if len(words) < 3:
        return False

    # Only keep lines that clearly contain Vietnamese diacritics.
    if not DIACRITIC_RE.search(text):
        return False

    # Filter common non-standard/foreign noisy words.
    if any(w in EN_NOISE_WORDS for w in words):
        return False
    if any(w in TEENCODE_NOISE for w in words):
        return False

    return True


def main() -> None:
    apply_changes = "--apply" in sys.argv

    if not DATASET.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET}")

    rows = []
    removed = []

    with DATASET.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or ["text", "label"]
        text_key = next((k for k in fieldnames if k and "text" in k.lower()), fieldnames[0])
        label_key = next((k for k in fieldnames if k and "label" in k.lower()), fieldnames[-1])
        for row in reader:
            text = normalize_text(row.get(text_key, ""))
            label = (row.get(label_key, "") or "").strip().lower()
            if label not in {"positive", "negative", "neutral"}:
                removed.append((text, "invalid_label"))
                continue

            if is_clean_vietnamese(text):
                rows.append({"text": text, "label": label})
            else:
                removed.append((text, "noise_or_not_standard_vi"))

    if apply_changes:
        if not BACKUP.exists():
            BACKUP.write_bytes(DATASET.read_bytes())

        with DATASET.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "label"])
            writer.writeheader()
            writer.writerows(rows)

    print(f"Total kept: {len(rows)}")
    print(f"Total removed: {len(removed)}")
    print(f"Mode: {'APPLY' if apply_changes else 'DRY-RUN'}")
    print("Sample removed rows:")
    for text, reason in removed[:20]:
        print(f"- [{reason}] {text}")


if __name__ == "__main__":
    main()
