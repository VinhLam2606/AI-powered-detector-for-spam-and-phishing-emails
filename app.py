from flask import Flask, render_template, request
import joblib
import re
import string
from nltk.corpus import stopwords

app = Flask(__name__)

# --- 1. LOAD TẤT CẢ MODEL & VECTORIZER ---
try:
    # Load Spam assets
    spam_model = joblib.load("models/logistic_regression_optimized.joblib")
    spam_vectorizer = joblib.load("models/tfidf_ngram_vectorizer.joblib")
    
    # Load Phishing assets
    phish_model = joblib.load("models/ceas_svm_phishing.joblib")
    phish_vectorizer = joblib.load("models/ceas_tfidf_vectorizer.joblib")
    
    print("✅ Đã load toàn bộ Model (Spam & Phishing) thành công!")
except FileNotFoundError as e:
    print(f"❌ Lỗi: Không tìm thấy file model. Chi tiết: {e}")
    exit()

# Setup NLTK stopwords cho Spam
try:
    stopwords_en = set(stopwords.words('english'))
except LookupError:
    import nltk
    nltk.download('stopwords')
    stopwords_en = set(stopwords.words('english'))


# --- 2. HÀM TIỀN XỬ LÝ RIÊNG BIỆT ---

# Hàm xử lý cho SPAM (Có dùng stopwords - Theo file app.py cũ)
def preprocess_for_spam(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    # Quan trọng: Model Spam có lọc stopwords
    text = ' '.join(word for word in text.split() if word not in stopwords_en)
    return text

# Hàm xử lý cho PHISHING (Không dùng stopwords - Theo file train phishing)
def preprocess_for_phishing(text):
    text = str(text).lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    # Quan trọng: Model Phishing KHÔNG lọc stopwords
    return text


@app.route("/", methods=["GET", "POST"])
def index():
    spam_result = None
    phish_result = None
    email_text = ""
    
    if request.method == "POST":
        email_text = request.form.get("email", "")

        if email_text.strip():
            # --- XỬ LÝ SPAM ---
            clean_spam = preprocess_for_spam(email_text)
            vec_spam = spam_vectorizer.transform([clean_spam])
            pred_spam = spam_model.predict(vec_spam)[0]
            spam_result = "SPAM" if pred_spam == 1 else "HAM"

            # --- XỬ LÝ PHISHING ---
            clean_phish = preprocess_for_phishing(email_text)
            vec_phish = phish_vectorizer.transform([clean_phish])
            pred_phish = phish_model.predict(vec_phish)[0]
            phish_result = "PHISHING" if pred_phish == 1 else "SAFE"

    return render_template("index.html", 
                           email_text=email_text, 
                           spam_result=spam_result, 
                           phish_result=phish_result)

if __name__ == "__main__":
    app.run(port=5000, debug=True)