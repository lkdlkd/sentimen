import sys; sys.path.insert(0, 'src')
from sentiment_svm import load_svm_model, predict_sentiment
print("Loading..."); load_svm_model(); print("Ready!\n")
tests = [
    ('Đại học chắc không phải trường 🤣🤣🤣🤣🤣', 'negative'),
    ('chắc là trường tốt lắm nhỉ 🤣', 'negative'),
    ('không hay lắm', 'negative'),
    ('ko chọn sai', 'positive'),
    ('không chán chút nào', 'positive'),
    ('ko hiểu', 'neutral'),
    ('cho mình hỏi học phí bao nhiêu?', 'neutral'),
    ('bình thường thôi', 'neutral'),
    ('trường ở đâu vậy?', 'neutral'),
    ('tuyệt vời quá', 'positive'),
    ('video hay quá', 'positive'),
    ('đẹp trai quá', 'positive'),
    ('giảng viên dạy hay lắm', 'positive'),
    ('tệ quá đi', 'negative'),
    ('thất vọng quá', 'negative'),
    ('dở quá', 'negative'),
    ('Không uy tín cho lắm , trông chán chán !', 'negative'),
    ('Nâng cấp chất lượng chứ đổi cách gọi chưa phải là gì', 'negative'),
    ('TỆ QUÁ!!!', 'negative'),
    ('hay hay hay quá!!!', 'positive'),
    ('@user @abc', 'neutral'),
    ('+1 máy hối hận khi ko chọn TV 😭', 'neutral'),
    ('vui lắm nhất là tìm được bạn chí cốt', 'positive'),
    ('không thành công cũng thành nhân', 'positive'),
]
ok = 0
for text, exp in tests:
    r = predict_sentiment(text)
    d = r.get('_debug', {})
    p = 'PASS' if r['label'] == exp else 'FAIL'
    if r['label'] == exp: ok += 1
    print(f"  {p} [{r['label']:8s}] exp={exp:8s} conf={r['score']:.3f} "
          f"PHO={d.get('phobert','?'):8s} SVM={d.get('svm','?'):8s} | {text[:55]}")
print(f"\nAccuracy: {ok}/{len(tests)} = {round(ok/len(tests)*100)}%")
