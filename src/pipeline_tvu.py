"""
pipeline_tvu.py – Full NLP Pipeline cho Phân tích Cảm xúc Tiếng Việt
=======================================================================
Dataset : labeled_dataset_final_tvu_v3.csv
Pipeline:
  Stage 1 │ DATA LOADING   – Đọc CSV, thống kê phân phối
  Stage 2 │ TOKENIZER      – PhoBERT BPE tokenizer → input_ids / attention_mask
  Stage 3 │ EMBEDDING      – Token embeddings (vocab embed + positional)
  Stage 4 │ TRANSFORMER    – RoBERTa encoder layers (PhoBERT)
  Stage 5 │ CLASSIFIER     – Linear head trên [CLS] token  → logits → softmax
  Stage 6 │ OUTPUT         – Predictions, metrics (Accuracy, F1), JSON report

Usage:
    python src/pipeline_tvu.py                     # full train + eval
    python src/pipeline_tvu.py --demo              # demo tokenize/embed (no train)
    python src/pipeline_tvu.py --infer "Hay quá"  # predict 1 câu
"""

import sys
import json
import argparse
import warnings
from pathlib import Path
from collections import Counter

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────────────
# Force UTF-8 trên Windows
# ──────────────────────────────────────────────────────────────────
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ──────────────────────────────────────────────────────────────────
# Paths
# ──────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
DATASET    = ROOT / "labeled_dataset_final_tvu_v3.csv"
MODEL_DIR  = ROOT / "model" / "phobert-finetuned"
OUTPUT_DIR = ROOT / "model" / "pipeline-output"
BASE_MODEL = "vinai/phobert-base"

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL  = {0: "negative", 1: "neutral",  2: "positive"}
LABEL_EMOJI = {"positive": "✅ Tích cực", "neutral": "😐 Trung lập", "negative": "❌ Tiêu cực"}

# ══════════════════════════════════════════════════════════════════
# IMPORTS kiểm tra sau (torch / transformers nặng)
# ══════════════════════════════════════════════════════════════════
def check_imports():
    missing = []
    try:
        import torch                                              # noqa: F401
    except ImportError:
        missing.append("torch")
    try:
        import transformers                                       # noqa: F401
    except ImportError:
        missing.append("transformers")
    try:
        import pandas                                             # noqa: F401
    except ImportError:
        missing.append("pandas")
    try:
        import sklearn                                            # noqa: F401
    except ImportError:
        missing.append("scikit-learn")
    try:
        import datasets                                           # noqa: F401
    except ImportError:
        missing.append("datasets")
    if missing:
        print(f"[ERROR] Thiếu thư viện: {missing}")
        print("       pip install " + " ".join(missing))
        sys.exit(1)

check_imports()

import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.nn.functional import softmax
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    DataCollatorWithPadding,
)
from datasets import Dataset

# ══════════════════════════════════════════════════════════════════
# STAGE 1 │ DATA LOADING
# ══════════════════════════════════════════════════════════════════

def stage1_load(csv_path: Path) -> pd.DataFrame:
    print("\n" + "═"*60)
    print("STAGE 1 │ DATA LOADING")
    print("═"*60)

    df = pd.read_csv(csv_path)
    print(f"  📄 File  : {csv_path.name}")
    print(f"  📦 Rows  : {len(df)}")

    # Làm sạch cơ bản
    df = df.dropna(subset=["text", "label"])
    df["text"]  = df["text"].astype(str).str.strip()
    df["label"] = df["label"].str.strip().str.lower()
    df = df[df["label"].isin(LABEL2ID)]
    df["label_id"] = df["label"].map(LABEL2ID)

    print(f"  ✅ Hợp lệ: {len(df)} mẫu sau khi lọc\n")

    counter = Counter(df["label"])
    total   = len(df)
    for lbl in ["positive", "neutral", "negative"]:
        cnt = counter.get(lbl, 0)
        bar = "█" * int(cnt / total * 30)
        print(f"  {LABEL_EMOJI[lbl]:18s} {cnt:4d}  {bar}")

    # Ví dụ mẫu
    print("\n  Ví dụ mỗi nhãn:")
    for lbl in ["positive", "neutral", "negative"]:
        ex = df[df["label"] == lbl]["text"].iloc[0]
        print(f"    [{lbl}] {ex[:60]}")

    return df


# ══════════════════════════════════════════════════════════════════
# STAGE 2 │ TOKENIZER
# ══════════════════════════════════════════════════════════════════

def stage2_tokenizer(df: pd.DataFrame, model_path: str) -> "AutoTokenizer":
    print("\n" + "═"*60)
    print("STAGE 2 │ TOKENIZER  (PhoBERT BPE)")
    print("═"*60)

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print(f"  📚 Vocab size : {tokenizer.vocab_size:,}")
    print(f"  📏 Max length : {tokenizer.model_max_length}")
    print(f"  🔤 Type        : {tokenizer.__class__.__name__}")
    print(f"  🗜  Special tokens: [CLS]={tokenizer.cls_token}, [SEP]={tokenizer.sep_token},",
          f"[PAD]={tokenizer.pad_token}, [UNK]={tokenizer.unk_token}")

    # Demo tokenize 3 câu mẫu
    samples = [
        "Video hay quá, giảng viên nhiệt tình 👍",
        "Chán quá, nội dung không có gì đặc biệt 😒",
        "Cho hỏi học phí năm nay bao nhiêu?",
    ]
    print("\n  ── Demo tokenization ──────────────────────────────────")
    for txt in samples:
        enc = tokenizer(txt, add_special_tokens=True)
        tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"])
        print(f"\n  Câu   : {txt}")
        print(f"  Tokens: {tokens}")
        print(f"  IDs   : {enc['input_ids']}")
        print(f"  Mask  : {enc['attention_mask']}")

    # Thống kê độ dài token trên toàn dataset
    print("\n  ── Thống kê độ dài token trên dataset ─────────────────")
    sample_texts = df["text"].tolist()
    lengths = [len(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in sample_texts]
    print(f"  Min   : {min(lengths)}")
    print(f"  Max   : {max(lengths)}")
    print(f"  Mean  : {np.mean(lengths):.1f}")
    print(f"  Median: {np.median(lengths):.1f}")
    print(f"  > 128 tokens: {sum(l > 128 for l in lengths)} mẫu ({sum(l > 128 for l in lengths)/len(lengths)*100:.1f}%)")

    return tokenizer


# ══════════════════════════════════════════════════════════════════
# STAGE 3 │ EMBEDDING
# ══════════════════════════════════════════════════════════════════

def stage3_embedding(df: pd.DataFrame, tokenizer: "AutoTokenizer", model_path: str):
    print("\n" + "═"*60)
    print("STAGE 3 │ EMBEDDING  (Token + Positional trong PhoBERT)")
    print("═"*60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  💻 Device: {device}")

    # Load chỉ encoder (không có classification head)
    encoder = AutoModel.from_pretrained(model_path)
    encoder.eval()
    encoder.to(device)

    embed_dim = encoder.config.hidden_size
    print(f"  📐 Hidden size (embedding dim) : {embed_dim}")
    print(f"  📦 Vocab embedding matrix      : {encoder.embeddings.word_embeddings.weight.shape}")
    print(f"  📐 Position embedding matrix   : {encoder.embeddings.position_embeddings.weight.shape}")
    print(f"  🔢 Num transformer layers      : {encoder.config.num_hidden_layers}")
    print(f"  🧠 Num attention heads         : {encoder.config.num_attention_heads}")

    # Lấy embedding 3 câu demo
    demo_sentences = [
        "Video hay quá, giảng viên nhiệt tình 👍",
        "Chán quá, nội dung không có gì đặc biệt 😒",
    ]
    print("\n  ── [CLS] embedding của 2 câu demo (first 8 dims) ──────")
    with torch.no_grad():
        for sent in demo_sentences:
            enc = tokenizer(sent, return_tensors="pt",
                            truncation=True, max_length=128,
                            padding=True).to(device)
            out = encoder(**enc)
            cls_vec = out.last_hidden_state[:, 0, :].squeeze().cpu().numpy()
            print(f"\n  Câu  : {sent}")
            print(f"  [CLS]: {cls_vec[:8]}  ...  shape={cls_vec.shape}")
            print(f"  L2   : {np.linalg.norm(cls_vec):.4f}")

    del encoder
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════════════
# STAGE 4 │ TRANSFORMER  – tokenize + split dataset
# ══════════════════════════════════════════════════════════════════

def stage4_prepare_datasets(df: pd.DataFrame, tokenizer: "AutoTokenizer",
                             max_len: int = 128):
    print("\n" + "═"*60)
    print("STAGE 4 │ TRANSFORMER  – Chuẩn bị Dataset đưa vào Encoder")
    print("═"*60)

    # Train / Val / Test split
    train_val, test = train_test_split(
        df, test_size=0.15, stratify=df["label_id"], random_state=42
    )
    train, val = train_test_split(
        train_val, test_size=0.12, stratify=train_val["label_id"], random_state=42
    )
    print(f"  Train : {len(train)}  |  Val : {len(val)}  |  Test : {len(test)}")

    def _tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding=False,        # DataCollator sẽ padding động
        )

    def _to_hf(frame: pd.DataFrame) -> Dataset:
        ds = Dataset.from_dict({"text": frame["text"].tolist(),
                                 "labels": frame["label_id"].tolist()})
        ds = ds.map(_tokenize, batched=True, remove_columns=["text"])
        return ds

    train_ds = _to_hf(train)
    val_ds   = _to_hf(val)
    test_ds  = _to_hf(test)

    print(f"  Mỗi mẫu sau tokenize có keys: {list(train_ds.features.keys())}")
    print(f"  Ví dụ input_ids (câu đầu): {train_ds[0]['input_ids'][:12]} ...")
    print(f"  Attention mask            : {train_ds[0]['attention_mask'][:12]} ...")

    return train_ds, val_ds, test_ds, test


# ══════════════════════════════════════════════════════════════════
# STAGE 5 │ CLASSIFIER  – Fine-tune PhoBERT + Linear Head
# ══════════════════════════════════════════════════════════════════

def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted")),
        "f1_macro":    float(f1_score(labels, preds, average="macro")),
    }


def stage5_train(train_ds, val_ds, tokenizer: "AutoTokenizer",
                 model_path: str, epochs: int = 3, batch: int = 16):
    print("\n" + "═"*60)
    print("STAGE 5 │ CLASSIFIER  – Fine-tune + Linear Head")
    print("═"*60)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    fp16   = (device == "cuda")

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,
    )

    # In cấu trúc classifier head
    print(f"  🔩 Classifier head :")
    print(f"       {model.classifier}")
    total_params = sum(p.numel() for p in model.parameters())
    trainable    = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params     : {total_params:,}")
    print(f"  Trainable params : {trainable:,}")
    print(f"  Training on      : {device}  |  fp16={fp16}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    args = TrainingArguments(
        output_dir           = str(OUTPUT_DIR),
        num_train_epochs     = epochs,
        per_device_train_batch_size = batch,
        per_device_eval_batch_size  = batch,
        warmup_ratio         = 0.1,
        weight_decay         = 0.01,
        learning_rate        = 2e-5,
        lr_scheduler_type    = "cosine",
        eval_strategy        = "epoch",
        save_strategy        = "epoch",
        load_best_model_at_end    = True,
        metric_for_best_model     = "f1_weighted",
        greater_is_better         = True,
        logging_steps        = 20,
        save_total_limit     = 2,
        fp16                 = fp16,
        seed                 = 42,
        report_to            = "none",
    )

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model            = model,
        args             = args,
        train_dataset    = train_ds,
        eval_dataset     = val_ds,
        compute_metrics  = _compute_metrics,
        data_collator    = collator,
        callbacks        = [EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("\n  ▶ Bắt đầu training ...\n")
    train_result = trainer.train()
    print(f"\n  Training loss cuối : {train_result.training_loss:.4f}")
    print(f"  Runtime (s)         : {train_result.metrics.get('train_runtime', 0):.1f}")

    # Lưu model tốt nhất
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    print(f"\n  💾 Model lưu tại: {OUTPUT_DIR}")

    return trainer, model


# ══════════════════════════════════════════════════════════════════
# STAGE 6 │ OUTPUT  – Evaluate + Report + JSON
# ══════════════════════════════════════════════════════════════════

def stage6_output(trainer, model, tokenizer, test_ds, test_df: pd.DataFrame):
    print("\n" + "═"*60)
    print("STAGE 6 │ OUTPUT  – Đánh giá & Kết quả")
    print("═"*60)

    device = next(model.parameters()).device

    # ──── Predict trên test set ───────────────────────────────────
    pred_output  = trainer.predict(test_ds)
    logits       = pred_output.predictions             # (N, 3)
    true_labels  = pred_output.label_ids              # (N,)
    probs        = softmax(torch.tensor(logits, dtype=torch.float), dim=-1).numpy()
    pred_labels  = np.argmax(logits, axis=1)

    acc = accuracy_score(true_labels, pred_labels)
    f1w = f1_score(true_labels, pred_labels, average="weighted")
    f1m = f1_score(true_labels, pred_labels, average="macro")

    print(f"\n  ┌─────────────────────────────┐")
    print(f"  │  Accuracy      : {acc*100:6.2f} %  │")
    print(f"  │  F1 Weighted   : {f1w*100:6.2f} %  │")
    print(f"  │  F1 Macro      : {f1m*100:6.2f} %  │")
    print(f"  └─────────────────────────────┘")

    # Classification report chi tiết
    target_names = [ID2LABEL[i] for i in range(3)]
    print("\n" + classification_report(
        true_labels, pred_labels, target_names=target_names, digits=4
    ))

    # ──── Chi tiết từng mẫu trong test set ───────────────────────
    detail_rows = []
    texts = test_df["text"].tolist()
    true_lbls = test_df["label"].tolist()
    for i, (txt, true_lbl) in enumerate(zip(texts, true_lbls)):
        pred_id = int(pred_labels[i])
        pred_lbl = ID2LABEL[pred_id]
        row = {
            "text"      : txt,
            "true"      : true_lbl,
            "predicted" : pred_lbl,
            "correct"   : (true_lbl == pred_lbl),
            "confidence": round(float(probs[i][pred_id]), 4),
            "probs"     : {
                "positive": round(float(probs[i][2]), 4),
                "neutral" : round(float(probs[i][1]), 4),
                "negative": round(float(probs[i][0]), 4),
            },
        }
        detail_rows.append(row)

    # ──── Pipeline Flow Diagram (text) ────────────────────────────
    print("\n  ── Pipeline Architecture ───────────────────────────────")
    print("""
  ┌──────────────────────────────────────────────────────────────┐
  │                    Vietnamese Sentiment Pipeline              │
  ├──────────┬───────────────────────────────────────────────────┤
  │ Stage 1  │ Data Loading  ← labeled_dataset_final_tvu_v3.csv  │
  │          │  text, label (positive / neutral / negative)       │
  ├──────────┼───────────────────────────────────────────────────┤
  │ Stage 2  │ Tokenizer  (PhoBERT BPE)                          │
  │          │  text → [CLS] t₁ t₂ … tₙ [SEP]                   │
  │          │  → input_ids, attention_mask                       │
  ├──────────┼───────────────────────────────────────────────────┤
  │ Stage 3  │ Embedding                                          │
  │          │  input_ids → Token Embedding (vocab_size × 768)   │
  │          │             + Position Embedding (512 × 768)       │
  │          │             + Token-type Embedding (2 × 768)       │
  │          │  → embedding vectors  shape: (B, seq_len, 768)     │
  ├──────────┼───────────────────────────────────────────────────┤
  │ Stage 4  │ Transformer Encoder  (PhoBERT = 12 × RoBERTa)     │
  │          │  12 layers × Multi-Head Self-Attention (12 heads)  │
  │          │  → contextualized hidden states (B, seq_len, 768)  │
  ├──────────┼───────────────────────────────────────────────────┤
  │ Stage 5  │ Classifier Head                                    │
  │          │  [CLS] vector (768) → Dropout → Linear(768→3)      │
  │          │  → logits (B, 3) → Softmax → probabilities          │
  ├──────────┼───────────────────────────────────────────────────┤
  │ Stage 6  │ Output                                             │
  │          │  argmax(probs) → label  (positive/neutral/negative)│
  │          │  + Accuracy, F1, per-label metrics                  │
  └──────────┴───────────────────────────────────────────────────┘
  """)

    # ──── JSON Report ─────────────────────────────────────────────
    report = {
        "pipeline"  : "PhoBERT-TVU Sentiment",
        "dataset"   : str(DATASET.name),
        "test_size" : len(detail_rows),
        "metrics"   : {
            "accuracy"    : round(acc, 4),
            "f1_weighted" : round(f1w, 4),
            "f1_macro"    : round(f1m, 4),
        },
        "label_distribution": {
            lbl: int((np.array(true_labels) == LABEL2ID[lbl]).sum())
            for lbl in ["positive", "neutral", "negative"]
        },
        "samples": detail_rows[:30],           # top-30 mẫu để xem nhanh
    }

    out_file = OUTPUT_DIR / "pipeline_report.json"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"\n  📄 JSON report → {out_file}")

    # In 5 mẫu đúng & 5 mẫu sai
    wrong = [r for r in detail_rows if not r["correct"]]
    right = [r for r in detail_rows if  r["correct"]]
    print(f"\n  Mẫu đúng ({len(right)}/{len(detail_rows)}), Sai ({len(wrong)}):")
    print("\n  [ĐÚNG - mẫu đầu]")
    for r in right[:3]:
        print(f"    [{r['true']}] {r['text'][:50]}  conf={r['confidence']:.3f}")
    print("\n  [SAI - mẫu đầu]")
    for r in wrong[:3]:
        print(f"    true={r['true']} → pred={r['predicted']}  {r['text'][:50]}")

    return report


# ══════════════════════════════════════════════════════════════════
# DEMO MODE – không train, chỉ tokenize + embed 1 câu
# ══════════════════════════════════════════════════════════════════

def demo_single(text: str, model_path: str):
    """Chạy full inference pipeline trên 1 câu duy nhất"""
    print(f"\n{'═'*60}")
    print(f"INFERENCE MODE  |  Câu: '{text}'")
    print(f"{'═'*60}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Stage 2: Tokenize
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    enc = tokenizer(text, return_tensors="pt", truncation=True,
                    max_length=128, add_special_tokens=True)
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    print(f"\n  [Tokenizer]")
    print(f"  Tokens      : {tokens}")
    print(f"  input_ids   : {enc['input_ids'].tolist()}")
    print(f"  attn_mask   : {enc['attention_mask'].tolist()}")

    # Stage 3-5: Embed → Transformer → Classify
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, num_labels=3,
        id2label=ID2LABEL, label2id=LABEL2ID,
        ignore_mismatched_sizes=True
    )
    model.eval()
    model.to(device)
    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        # Embedding layer output
        emb = model.roberta.embeddings(enc["input_ids"],
                                        token_type_ids=torch.zeros_like(enc["input_ids"]))
        print(f"\n  [Embedding]")
        print(f"  Shape       : {emb.shape}  (batch=1, seq={emb.shape[1]}, dim={emb.shape[2]})")
        print(f"  [CLS] embed : {emb[0,0,:8].cpu().tolist()} ...")

        # Transformer → logits
        out    = model(**enc)
        logits = out.logits          # (1, 3)
        probs  = softmax(logits, dim=-1)[0]

    # Stage 6: Output
    idx  = int(torch.argmax(probs))
    lbl  = ID2LABEL[idx]
    print(f"\n  [Transformer] logits : {logits[0].cpu().tolist()}")
    print(f"\n  [Classifier] probabilities:")
    for i, name in enumerate(["negative", "neutral", "positive"]):
        bar = "█" * int(probs[i].item() * 30)
        print(f"    {LABEL_EMOJI[name]:20s} {probs[i].item()*100:5.1f}%  {bar}")
    print(f"\n  ✨ Kết quả: {LABEL_EMOJI[lbl]}  (confidence={probs[idx].item()*100:.1f}%)")


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="TVU NLP Pipeline")
    parser.add_argument("--demo",   action="store_true",
                        help="Chỉ chạy demo tokenize/embed, không train")
    parser.add_argument("--infer",  type=str, default=None,
                        help="Inference 1 câu đầu vào")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Số epoch training (default=3)")
    parser.add_argument("--batch",  type=int, default=16,
                        help="Batch size (default=16)")
    parser.add_argument("--model",  type=str, default=None,
                        help="Path hoặc HuggingFace model ID (default: auto detect)")
    args = parser.parse_args()

    # Chọn model: fine-tuned local > vinai/phobert-base
    if args.model:
        model_path = args.model
    elif MODEL_DIR.exists() and (MODEL_DIR / "config.json").exists():
        model_path = str(MODEL_DIR)
        print(f"  📦 Dùng fine-tuned model tại: {model_path}")
    else:
        model_path = BASE_MODEL
        print(f"  📦 Dùng PhoBERT base: {model_path}")

    # ─── inference mode ────────────────────────────────────────
    if args.infer:
        demo_single(args.infer, model_path)
        return

    # ─── load dataset ──────────────────────────────────────────
    if not DATASET.exists():
        print(f"[ERROR] Không tìm thấy dataset: {DATASET}")
        sys.exit(1)

    df = stage1_load(DATASET)

    tokenizer = stage2_tokenizer(df, model_path)

    # demo mode: dừng sau stage 3
    if args.demo:
        stage3_embedding(df, tokenizer, model_path)
        print("\n  Demo mode – dừng tại Stage 3 (không train).")
        return

    stage3_embedding(df, tokenizer, model_path)

    train_ds, val_ds, test_ds, test_df = stage4_prepare_datasets(df, tokenizer)

    trainer, model = stage5_train(
        train_ds, val_ds, tokenizer, model_path,
        epochs=args.epochs, batch=args.batch
    )

    report = stage6_output(trainer, model, tokenizer, test_ds, test_df)

    print("\n" + "═"*60)
    print("✅  Pipeline hoàn thành!")
    print(f"   Accuracy   : {report['metrics']['accuracy']*100:.2f}%")
    print(f"   F1 Weighted: {report['metrics']['f1_weighted']*100:.2f}%")
    print("═"*60)


if __name__ == "__main__":
    main()
