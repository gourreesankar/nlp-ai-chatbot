import json
import pandas as pd
import numpy as np 
import random
import re
import ssl
import string
import pyttsx3
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import nltk

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context
nltk.download('punkt')


try:
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)
    engine.setProperty('volume', 1.0)
except Exception as e:
    engine = None
def speak(text):
    if engine:
        try:
            engine.say(text)
            engine.runAndWait()
        except RuntimeError:
            pass
file_path = '/Users/Goureesankar/Desktop/nlp chatbot/data.json'

try:
    with open(file_path, 'r') as file:
        data = json.load(file)
except FileNotFoundError:
    print(f"Error: The file at {file_path} was not found.")
    exit()
intent_data = {"patterns": [], "tag": []}
for intent in data["intents"]:
    for pattern in intent["patterns"]:
        intent_data["patterns"].append(pattern)
        intent_data["tag"].append(intent["tag"])

df = pd.DataFrame(intent_data)

def clean_text(text):
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = re.sub(r'\d+', '', text)
    text = text.strip()
    return text

df['cleaned_patterns'] = df['patterns'].apply(clean_text)

vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(df['cleaned_patterns'])
y = df['tag']

model = SVC(kernel='linear', probability=True)
model.fit(X_vec, y)

print("System Ready! (I will answer everything now)")

def extract_name(user_input):
    match = re.search(r"(?:my name is|i am|i'm|call me|this is) (\w+)", user_input, re.IGNORECASE)
    if match:
        return match.group(1).capitalize()
    words = user_input.strip().split()
    if len(words) <= 2 and all(w.isalpha() for w in words):
        return " ".join([w.capitalize() for w in words])
    return None

def predict_intent(user_input):
    user_input_clean = clean_text(user_input)
    user_input_vec = vectorizer.transform([user_input_clean])
    return model.predict(user_input_vec)[0]
user_name = None

def generate_response(user_input):
    global user_name
    if user_name is None:
        extracted = extract_name(user_input)
        if extracted:
            user_name = extracted
            return f"Hi {user_name}! How can I help you with university details today?"

   
    intent = predict_intent(user_input)
    
    if intent:
        for intent_obj in data["intents"]:
            if intent_obj["tag"] == intent:
                responses = intent_obj["responses"]
                response = random.choice(responses)
                
                if "[USER]" in response:
                    response = response.replace("[USER]", user_name if user_name else "Friend")
                return response
                
    return "I'm sorry, I didn't catch that. Could you rephrase?"

if __name__ == "__main__":
    print("-----")
    intro = "Hello! I am your University Assistant. What's your name?"
    print(f"Chatbot: {intro}")
    speak(intro)

    while True:
        try:
            user_input = input("You: ")
            
            if user_input.lower() in ["exit", "quit", "bye"]:
                farewell = f"Goodbye {user_name if user_name else ''}!"
                print(f"Chatbot: {farewell}")
                speak(farewell)
                break
            
            response = generate_response(user_input)
            print(f"Chatbot: {response}")
            speak(response)
        except KeyboardInterrupt:
            break

