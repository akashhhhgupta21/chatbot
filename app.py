import streamlit as st
import pickle
import random
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

# Load your frozen chatbot tools AND your new responses!
model = pickle.load(open('chatbot_model.pkl', 'rb'))
vectorizer = pickle.load(open('vectorizer.pkl', 'rb'))
le = pickle.load(open('label_encoder.pkl', 'rb'))
responses_dict = pickle.load(open('responses.pkl', 'rb'))

# Rebuild your text cleaning machine
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    tokens = word_tokenize(text)
    cleaned_tokens = [stemmer.stem(word) for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(cleaned_tokens)

# Build the Streamlit web page layout
st.title("My Fabulous Chatbot")
st.write("Welcome! Chat with me below.")

user_input = st.text_input("You:", "")

if st.button("Send"):
    if user_input:
        # 1. Clean the user's message
        cleaned_input = clean_text(user_input)
        
        # 2. Translate it into numbers
        vectorized_input = vectorizer.transform([cleaned_input])
        
        # 3. Predict the intent
        prediction = model.predict(vectorized_input)
        intent = le.inverse_transform(prediction)[0]
        
        # 4. Fetch a random response matching that intent!
        bot_reply = random.choice(responses_dict[intent])
        
        # 5. Show the actual chat response!
        st.success(f"Chatbot: {bot_reply}")