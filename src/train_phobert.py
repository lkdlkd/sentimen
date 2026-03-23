"""
train_phobert.py – Fine-tune PhoBERT cho phân tích sắc thái TikTok đại học
Dataset: labeled_dataset_university.csv (positive, negative, neutral)
Output: Model được lưu vào ../model/phobert-finetuned/
"""

import pandas as pd
import torch
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from datasets import Dataset
import warnings
warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────
BASE_MODEL = "vinai/phobert-base"  # PhoBERT base model
DATASET_PATH = Path(__file__).parent.parent / "labeled_dataset_university.csv"
OUTPUT_DIR = Path(__file__).parent.parent / "model" / "phobert-finetuned"
MAX_LENGTH = 256  # Maximum sequence length
BATCH_SIZE = 16   # Adjust based on GPU memory
EPOCHS = 5        # Number of training epochs
LEARNING_RATE = 2e-5
SEED = 42

# Label mapping
LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}

# ── Load and preprocess dataset ────────────────────────────────────

def load_dataset(csv_path):
    """Load CSV dataset and convert labels to numeric IDs"""
    print(f"📁 Loading dataset from {csv_path}")
    df = pd.read_csv(csv_path)
    
    # Check for missing values
    print(f"   Total samples: {len(df)}")
    print(f"   Missing values: {df.isnull().sum().sum()}")
    
    # Remove any rows with missing text or labels
    df = df.dropna(subset=['text', 'label'])
    
    # Convert labels to IDs
    df['label'] = df['label'].map(LABEL2ID)
    
    # Remove any rows with invalid labels
    df = df[df['label'].notna()]
    df['label'] = df['label'].astype(int)
    
    # Display label distribution
    print("\n📊 Label distribution:")
    label_counts = df['label'].value_counts()
    for label_id, count in label_counts.items():
        label_name = ID2LABEL[label_id]
        percentage = (count / len(df)) * 100
        print(f"   {label_name}: {count} ({percentage:.1f}%)")
    
    return df

def prepare_datasets(df, test_size=0.2, val_size=0.1):
    """Split dataset into train, validation, and test sets"""
    print(f"\n🔀 Splitting dataset (train/val/test)...")
    
    # First split: separate test set
    train_val_df, test_df = train_test_split(
        df, 
        test_size=test_size, 
        stratify=df['label'],
        random_state=SEED
    )
    
    # Second split: separate validation from training
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_size / (1 - test_size),  # Adjust ratio
        stratify=train_val_df['label'],
        random_state=SEED
    )
    
    print(f"   Training samples: {len(train_df)}")
    print(f"   Validation samples: {len(val_df)}")
    print(f"   Test samples: {len(test_df)}")
    
    return train_df, val_df, test_df

def tokenize_data(df, tokenizer):
    """Tokenize text data using PhoBERT tokenizer"""
    print(f"\n🔤 Tokenizing data...")
    
    def tokenize_function(examples):
        return tokenizer(
            examples['text'],
            padding='max_length',
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors=None
        )
    
    # Convert DataFrame to Hugging Face Dataset
    dataset = Dataset.from_pandas(df[['text', 'label']])
    
    # Tokenize
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=['text']
    )
    
    return tokenized_dataset

# ── Training ──────────────────────────────────────────────────────

def compute_metrics(eval_pred):
    """Compute accuracy and F1 scores"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    # Accuracy
    accuracy = (predictions == labels).mean()
    
    # Per-class metrics
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted'
    )
    
    return {
        'accuracy': accuracy,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def train_model(train_dataset, val_dataset, tokenizer):
    """Fine-tune PhoBERT model"""
    print(f"\n🚀 Starting training...")
    print(f"   Model: {BASE_MODEL}")
    print(f"   Batch size: {BATCH_SIZE}")
    print(f"   Epochs: {EPOCHS}")
    print(f"   Learning rate: {LEARNING_RATE}")
    
    # Load model
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        learning_rate=LEARNING_RATE,
        logging_dir=str(OUTPUT_DIR / "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        save_total_limit=2,  # Keep only best 2 checkpoints
        seed=SEED,
        fp16=torch.cuda.is_available(),  # Use mixed precision if GPU available
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    # Train
    print("\n" + "="*60)
    train_result = trainer.train()
    
    # Save final model
    print("\n💾 Saving model...")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    
    print(f"   ✅ Model saved to: {OUTPUT_DIR}")
    
    return trainer, train_result

def evaluate_model(trainer, test_dataset):
    """Evaluate model on test set"""
    print("\n📈 Evaluating on test set...")
    
    # Get predictions
    predictions = trainer.predict(test_dataset)
    pred_labels = np.argmax(predictions.predictions, axis=1)
    true_labels = predictions.label_ids
    
    # Print metrics
    print("\n" + "="*60)
    print("TEST SET RESULTS")
    print("="*60)
    
    print("\nClassification Report:")
    print(classification_report(
        true_labels,
        pred_labels,
        target_names=['negative', 'neutral', 'positive'],
        digits=4
    ))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(true_labels, pred_labels)
    print("              Predicted")
    print("              neg  neu  pos")
    for i, row in enumerate(cm):
        label = ['Actual neg', 'Actual neu', 'Actual pos'][i]
        print(f"{label:12} {row[0]:4} {row[1]:4} {row[2]:4}")
    
    # Calculate accuracy per class
    print("\nPer-class Accuracy:")
    for i, label_name in enumerate(['negative', 'neutral', 'positive']):
        class_acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"   {label_name}: {class_acc*100:.2f}%")
    
    return predictions

# ── Main ──────────────────────────────────────────────────────────

def main():
    print("="*60)
    print("PhoBERT Training for University TikTok Sentiment Analysis")
    print("="*60)
    
    # Set random seeds for reproducibility
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    # Check device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n💻 Device: {device}")
    if device == "cuda":
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
    
    # Load dataset
    df = load_dataset(DATASET_PATH)
    
    # Split dataset
    train_df, val_df, test_df = prepare_datasets(df)
    
    # Load tokenizer
    print(f"\n🔧 Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    # Tokenize datasets
    train_dataset = tokenize_data(train_df, tokenizer)
    val_dataset = tokenize_data(val_df, tokenizer)
    test_dataset = tokenize_data(test_df, tokenizer)
    
    # Train model
    trainer, train_result = train_model(train_dataset, val_dataset, tokenizer)
    
    # Evaluate on test set
    evaluate_model(trainer, test_dataset)
    
    print("\n" + "="*60)
    print("✅ Training completed successfully!")
    print(f"📁 Model saved to: {OUTPUT_DIR}")
    print("="*60)
    
    # Print usage instructions
    print("\n📖 To use the trained model:")
    print(f"   1. The model is saved at: {OUTPUT_DIR}")
    print(f"   2. sentiment_py.py will automatically use this model")
    print(f"   3. Or load manually: AutoModelForSequenceClassification.from_pretrained('{OUTPUT_DIR}')")

if __name__ == "__main__":
    main()
