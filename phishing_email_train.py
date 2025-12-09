import pandas as pd
import re
import string
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ======== PREPROCESS TEXT ========
def preprocess(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text

print("\n--- LOADING DATASET CEAS_08 ---")
df = pd.read_csv("Dataset/email_phishing/CEAS_08.csv")

# Tạo field "text"
df["text"] = (df["subject"].fillna("") + " " + df["body"].fillna("")).apply(preprocess)

df = df[["text", "label"]]
print("Samples:", len(df))
print(df.head())

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.1, random_state=42, stratify=df["label"]
)

# ======== TF-IDF 1–5 grams ========
print("\n--- Creating TF-IDF Vectorizer ---")
tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1,3),
    sublinear_tf=True,
    min_df=2
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF shape:", X_train_tfidf.shape)

# ======== Linear SVM (Best for spam/phishing) ========
print("\n--- TRAINING LINEAR SVM ---")

svm = LinearSVC()

params = {
    "C": [0.5, 1.0, 2.0]
}

grid = GridSearchCV(svm, params, cv=5, scoring="accuracy", n_jobs=-1)
grid.fit(X_train_tfidf, y_train)

best_svm = grid.best_estimator_
print("Best C =", grid.best_params_["C"])

# ======== Evaluate ========
y_pred = best_svm.predict(X_test_tfidf)

acc = accuracy_score(y_test, y_pred)
print("\n================ MODEL REPORT ================")
print("Accuracy:", round(acc, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ======== Save Model ========
joblib.dump(best_svm, "models/ceas_svm_phishing.joblib")
joblib.dump(tfidf, "models/ceas_tfidf_vectorizer.joblib")

print("\nModel saved successfully!")

# ======== TEST SAMPLE ========
test_email = """
Congratulations! Your account has been selected for a prize.
Please verify your password here: http://fake-verification.com/login
"""

test_vec = tfidf.transform([preprocess(test_email)])
print("\nTEST RESULT:", "PHISHING ⚠️" if best_svm.predict(test_vec)[0] == 1 else "SAFE ✔️")
