"""
test_trained_model.py – Test model PhoBERT đã train
Kiểm tra xem model có hoạt động đúng không với các câu mẫu
"""

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path

MODEL_DIR = Path(__file__).parent.parent / "model" / "phobert-finetuned"

def test_model():
    """Test the trained model with sample texts"""
    print("="*60)
    print("Testing Trained PhoBERT Model")
    print("="*60)
    
    # Check if model exists
    if not MODEL_DIR.exists():
        print(f"\n❌ Model not found at: {MODEL_DIR}")
        print("   Please run train_phobert.py first to train the model.")
        return
    
    print(f"\n📁 Loading model from: {MODEL_DIR}")
    
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))
    model.eval()
    
    # Test samples (Vietnamese university TikTok comments)
    test_samples = [
        # Positive
        "Trường này tuyệt vời, giảng viên nhiệt tình lắm",
        "Video hay quá, đã subscribe kênh rồi 😍",
        "Cảm ơn trường đã chia sẻ video bổ ích 👍",
        "Giảng viên xinh quá, dạy lại hay nữa",
        "Môi trường học tập tốt, cơ sở vật chất hiện đại",
        
        # Negative
        "Cơ sở vật chất tệ quá, xuống cấp nghiêm trọng",
        "Giảng viên dạy dở, không tâm huyết",
        "Video quay mờ quá, không xem được",
        "Thất vọng về chất lượng đào tạo",
        "Học phí đắt mà chất lượng kém",
        
        # Neutral
        "Cho mình hỏi học phí năm nay bao nhiêu ạ?",
        "Trường có tuyển sinh ngành công nghệ thông tin không?",
        "Video về ngày tuyển sinh khi nào ra ạ?",
        "Thầy Nguyễn Văn A dạy môn gì vậy?",
        "Tại sao không thấy video về ký túc xá?",
    ]
    
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    
    for i, text in enumerate(test_samples, 1):
        # Tokenize
        inputs = tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0]
            predicted_class = torch.argmax(probs).item()
        
        # Get label
        label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}
        predicted_label = label_map[predicted_class]
        confidence = probs[predicted_class].item() * 100
        
        # Display result
        print(f"\n{i}. Text: {text[:60]}{'...' if len(text) > 60 else ''}")
        print(f"   Prediction: {predicted_label} ({confidence:.1f}%)")
        print(f"   Scores: Neg={probs[0]:.3f} | Neu={probs[1]:.3f} | Pos={probs[2]:.3f}")
    
    print("\n" + "="*60)
    print("✅ Testing completed!")
    print("="*60)

if __name__ == "__main__":
    test_model()
