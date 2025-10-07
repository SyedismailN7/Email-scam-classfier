import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pickle
import os
from flask import Flask, render_template, request

# --- Download stopwords ---
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# --- Paths ---
dataset_path = os.path.join('..', 'dataset', 'spam.csv')
model_path = 'spam_model.pkl'
tfidf_path = 'tfidf.pkl'

# --- Load dataset ---
data = pd.read_csv(dataset_path, encoding='latin-1')

# Detect columns automatically
if 'v1' in data.columns and 'v2' in data.columns:
    data = data[['v1', 'v2']]
    data.columns = ['label', 'message']
elif 'label' in data.columns and 'message' in data.columns:
    data = data[['label', 'message']]
else:
    raise ValueError("CSV columns not recognized. Please check the column names.")

data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

# --- Preprocess text ---
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

data['clean_message'] = data['message'].apply(preprocess)

# --- Train model if needed ---
if not os.path.exists(model_path) or not os.path.exists(tfidf_path):
    print("Training model...")
    tfidf = TfidfVectorizer(max_features=3000)
    X = tfidf.fit_transform(data['clean_message']).toarray()
    y = data['label_num']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)

    # Save model and vectorizer
    pickle.dump(model, open(model_path, 'wb'))
    pickle.dump(tfidf, open(tfidf_path, 'wb'))

    print("✅ Model trained and saved successfully!")

else:
    print("Loading existing model...")
    model = pickle.load(open(model_path, 'rb'))
    tfidf = pickle.load(open(tfidf_path, 'rb'))

# --- Compute metrics ---
X = tfidf.transform(data['clean_message']).toarray()
y = data['label_num']
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)  # just for metrics

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

print("📊 Model Performance Metrics:")
print(f"Accuracy : {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall   : {recall*100:.2f}%")
print(f"F1-score : {f1*100:.2f}%")
print("Confusion Matrix:")
print(conf_matrix)

# --- Flask App ---
app = Flask(__name__)

def preprocess_input(text):
    text = str(text).lower()
    text = re.sub(r'\W', ' ', text)
    text = ' '.join(word for word in text.split() if word not in stop_words)
    return text

@app.route('/', methods=['GET','POST'])
def index():
    prediction = None
    if request.method == 'POST':
        email_text = request.form['email_text']
        clean_text = preprocess_input(email_text)
        X_input = tfidf.transform([clean_text]).toarray()
        pred = model.predict(X_input)[0]
        prediction = 'Spam' if pred == 1 else 'Ham'
    return render_template('index.html',
                           prediction=prediction,
                           accuracy=accuracy,
                           precision=precision,
                           recall=recall,
                           f1=f1)

if __name__ == '__main__':
    app.run(debug=True)
