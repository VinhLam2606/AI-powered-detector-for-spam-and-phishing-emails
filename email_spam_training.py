import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV # <--- THÊM GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import re
from nltk.corpus import stopwords
import string
import os
import joblib 
import time

# --- Cấu hình Đường dẫn và Đọc Dữ liệu ---

file_path = 'dataset/email_spam/emails.csv'
model_dir = 'models/'
# Đổi tên file mô hình để phản ánh mô hình mới
model_path = os.path.join(model_dir, 'logistic_regression_optimized.joblib') # Đổi tên file để phân biệt
vectorizer_path = os.path.join(model_dir, 'tfidf_ngram_vectorizer.joblib') 

print(f"--- BẮT ĐẦU CHẠY CHƯƠNG TRÌNH TỐI ƯU {time.ctime()} ---")

try:
    df = pd.read_csv(file_path, encoding='latin-1', engine='python')
except FileNotFoundError:
    print(f"LỖI: Không tìm thấy file tại đường dẫn '{file_path}'. Vui lòng kiểm tra lại cấu trúc thư mục.")
    exit()
except Exception:
    try:
        df = pd.read_csv(file_path, encoding='ISO-8859-1', engine='python')
    except Exception as e:
        print(f"Lỗi đọc file cuối cùng: {e}")
        exit()

# Đặt tên và chọn cột
if len(df.columns) >= 2:
    df.columns = ['text', 'spam'] + list(df.columns[2:])
    df = df[['text', 'spam']]
    df['spam'] = pd.to_numeric(df['spam'], errors='coerce').astype('Int64')
    df = df.dropna(subset=['spam'])
else:
    print("LỖI CẤU TRÚC: File CSV không có đủ 2 cột (text và spam).")
    exit()

# --- 1. Tiền xử lý Dữ liệu ---

try:
    stopwords_en = set(stopwords.words('english'))
except LookupError:
    # Cần chạy: import nltk; nltk.download('stopwords')
    print("VUI LÒNG TẢI NLTK DATA: chạy: import nltk; nltk.download('stopwords')")
    stopwords_en = set()

def preprocess_text(text):
    if pd.isna(text): return ""
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    text = ' '.join(word for word in text.split() if word not in stopwords_en)
    return text

df['cleaned_text'] = df['text'].apply(preprocess_text)

# --- 2. Tách Dữ liệu Huấn luyện và Kiểm tra (90/10 - Ngẫu nhiên) ---
X = df['cleaned_text']
y = df['spam']
# Thêm random_state để đảm bảo kết quả chia nhất quán
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.1, 
    stratify=y,
    random_state=42 
)
print(f"Tổng số mẫu: {len(df)}")
print(f"Tỷ lệ chia: Train 90% ({len(X_train)} mẫu), Test 10% ({len(X_test)} mẫu)")

# --- 3. Trích xuất Đặc trưng (TF-IDF với N-grams tối ưu) ---

# *** ĐÃ TỐI ƯU: Mở rộng N-gram lên (1, 3) và tăng max_features lên 15000 ***
tfidf_vectorizer = TfidfVectorizer(max_features=15000, ngram_range=(1, 3)) 
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)

print(f"Kích thước ma trận TF-IDF (với N-grams (1,3), max_features=15k): {X_train_tfidf.shape}")

# --- 4. Huấn luyện Mô hình Tối ưu (Logistic Regression với GridSearchCV) ---

print("\n--- 4. Tối ưu Tham số (Hyperparameter Tuning) bằng GridSearchCV ---")

# Phạm vi tham số C (Inverse of regularization strength) để tìm kiếm
# Tìm kiếm quanh giá trị mặc định (C=1.0)
param_grid = {'C': [0.5, 1.0, 5.0, 10.0]} 

# Khởi tạo mô hình cơ sở
# 'liblinear' là solver tốt cho dữ liệu thưa và tập dữ liệu nhỏ/vừa
base_model = LogisticRegression(solver='liblinear', random_state=42) 

# Thực hiện Grid Search với Cross-Validation (cv=5) để tìm C tốt nhất
# n_jobs=-1 để sử dụng tất cả các lõi CPU
grid_search = GridSearchCV(
    estimator=base_model, 
    param_grid=param_grid, 
    cv=5, 
    scoring='accuracy', # Tối ưu hóa cho Accuracy
    verbose=1, 
    n_jobs=-1
)

start_time = time.time()
grid_search.fit(X_train_tfidf, y_train)
end_time = time.time()

# Chọn mô hình tốt nhất
model = grid_search.best_estimator_ 
best_c = grid_search.best_params_['C']
best_score = grid_search.best_score_

print(f"✅ Tối ưu hóa hoàn tất (Thời gian: {end_time - start_time:.2f}s).")
print(f"   Tham số C tốt nhất: {best_c}")
print(f"   Độ chính xác CV tốt nhất (trên tập Train): {best_score:.4f}")


# --- 5. LƯU MÔ HÌNH VÀ VECTORIZER ---
os.makedirs(model_dir, exist_ok=True)
joblib.dump(model, model_path)
print(f"\n✅ Mô hình Logistic Regression (Tối ưu) đã được lưu tại: {model_path}")
joblib.dump(tfidf_vectorizer, vectorizer_path)
print(f"✅ TfidfVectorizer (N-grams (1,3), 15k features) đã được lưu tại: {vectorizer_path}")

# --- 6. Đánh giá Mô hình ---

y_pred = model.predict(X_test_tfidf)

print("\n" + "="*50)
print(f"--- KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH TỐI ƯU (C={best_c}) ---")
print("="*50)

accuracy = accuracy_score(y_test, y_pred)
print(f"Độ chính xác Tổng thể (Accuracy): {accuracy:.4f}\n")

print("Báo cáo Phân loại:")
print(classification_report(y_test, y_pred, labels=[0, 1], target_names=['Ham (0)', 'Spam (1)'], zero_division=0))

conf_mat = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("\nMa trận Nhầm lẫn:")
print(conf_mat)
print(f"-> Email Spam được phân loại ĐÚNG (True Positives): {conf_mat[1, 1]}")
print(f"-> Email Ham bị phân loại SAI là Spam (False Positives): {conf_mat[0, 1]}")

print("="*50)

# --- 7. Hàm Dự đoán cho Email Mới ---

def predict_email(email_text):
    cleaned_email = preprocess_text(email_text)
    # Cần vectorizer đã được tối ưu hóa
    email_tfidf = tfidf_vectorizer.transform([cleaned_email])
    prediction = model.predict(email_tfidf)
    
    result = "SPAM 🚫" if prediction[0] == 1 else "HAM (Không phải Spam) ✅"
    print(f"Email: '{email_text[:60]}...' -> Kết quả: {result}")
    return result

print("\n--- THỬ NGHIỆM DỰ ĐOÁN VỚI DỮ LIỆU MỚI ---")
predict_email("Congratulations! You've won a free iPhone. Click here now to claim your prize.")
predict_email("Hi team, please review the final report I sent this morning and let me know your feedback.")