import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

print("Loading local CSV dataset...")
try:
    df = pd.read_csv('emails.csv', encoding='latin-1')
except FileNotFoundError:
    print("Error: 'emails.csv' not found. Please make sure your file is in the same folder.")
    exit()

TEXT_COLUMN = 'text'     
LABEL_COLUMN = 'spam'   
df['label_num'] = df[LABEL_COLUMN]

X_train, X_test, y_train, y_test = train_test_split(
    df[TEXT_COLUMN].astype(str), df['label_num'], test_size=0.2, random_state=42
)

vect = CountVectorizer()
X_train_dtm = vect.fit_transform(X_train)
X_test_dtm = vect.transform(X_test)

print("Training Naïve Bayes model...")
nb_model = MultinomialNB()
nb_model.fit(X_train_dtm, y_train)

y_pred = nb_model.predict(X_test_dtm)
accuracy = accuracy_score(y_test, y_pred) * 100
print(f"Model trained successfully! Test Accuracy: {accuracy:.2f}%\n")

def classify_email(message):
    message_dtm = vect.transform([message])
    prediction = nb_model.predict(message_dtm)
    return "🚨 SPAM DETECTED" if prediction[0] == 1 else "✅ Legitimate Email"

print(" AUTOMATED SPAM CLASSIFIER IS READY !")

while True:
    user_input = input("\nEnter an email/message body to check (or type 'exit' to quit): ")
    if user_input.lower() == 'exit':
        print("Exiting application. Goodbye!")
        break
    if user_input.strip() == "":
        print("Please enter a valid message.")
        continue
    
    result = classify_email(user_input)
    print(result)


