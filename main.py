import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
df = pd.read_csv(r"C:\Users\rimsh\OneDrive\Desktop\project MOVIE\IMDB Dataset.csv")

print(df.head())
print(df.shape)
print(df.columns)
(50000, 2)
['review', 'sentiment']
df['sentiment'] = df['sentiment'].map({
    'positive': 1,
    'negative': 0
})

print(df['sentiment'].value_counts())
def clean_text(text):
    text = text.lower()
    text = re.sub('<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)

    return text

df['clean_review'] = df['review'].apply(clean_text)

print(df[['review', 'clean_review']].head())
vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words='english'
)

X = vectorizer.fit_transform(df['clean_review'])
y = df['sentiment']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
def predict_sentiment(review):
    review = clean_text(review)
    vector = vectorizer.transform([review])
    pred = model.predict(vector)

    return "Positive 😊" if pred[0] == 1 else "Negative 😠"

print(predict_sentiment("This movie was amazing and emotional"))
print(predict_sentiment("Worst movie ever, boring"))


#self entetred reviewing 
def predict_sentiment(review):
    review = clean_text(review)
    vector = vectorizer.transform([review])
    prediction = model.predict(vector)

    if prediction[0] == 1:
        return "Positive 😊"
    else:
        return "Negative 😠"
while True:
    user_review = input("\nEnter a movie review (or type 'exit' to quit): ")

    if user_review.lower() == "exit":
        print("Exiting prediction...")
        break

    result = predict_sentiment(user_review)
    print("Predicted Sentiment:", result)

