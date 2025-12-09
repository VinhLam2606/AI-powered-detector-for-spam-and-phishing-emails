from flask import Flask, render_template, request
import joblib
import re
import string
from nltk.corpus import stopwords

# Load model & vectorizer
model = joblib.load("models/logistic_regression_optimized.joblib")
vectorizer = joblib.load("models/tfidf_ngram_vectorizer.joblib")

stopwords_en = set(stopwords.words('english'))

# Tiền xử lý giống lúc train
def preprocess_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', '', text)
    text = ' '.join(text.split())
    text = ' '.join(word for word in text.split() if word not in stopwords_en)
    return text

app = Flask(__name__)

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    email_text = ""

    if request.method == "POST":
        email_text = request.form["email"]

        cleaned = preprocess_text(email_text)
        tfidf = vectorizer.transform([cleaned])
        prediction = model.predict(tfidf)[0]

        result = "SPAM 🚫" if prediction == 1 else "HAM ✅ (Không phải spam)"

    return render_template("index.html", result=result, email_text=email_text)

if __name__ == "__main__":
    app.run(debug=True)
