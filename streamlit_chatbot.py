import streamlit as st
import nltk
import numpy as np
import json
import random
import pickle
import os
from datetime import datetime
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

# ==================== Initialize Session State FIRST ====================
if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_context" not in st.session_state:
    st.session_state.conversation_context = {"last_intent": None, "last_input": None}

# --- Page Config & Styling ---
st.set_page_config(page_title="College Assistant Bot", layout="centered")

st.markdown("""
<style>
    .user-bubble {
        background-color: #007bff;
        color: white;
        border-radius: 18px;
        padding: 10px 15px;
        max-width: 70%;
        margin: 10px 5px;
        align-self: flex-end;
    }
    .bot-bubble {
        background-color: #e9ecef;
        color: black;
        border-radius: 18px;
        padding: 10px 15px;
        max-width: 70%;
        margin: 10px 5px;
        align-self: flex-start;
    }
    .user-message { display: flex; justify-content: flex-end; }
    .bot-message { display: flex; justify-content: flex-start; }
</style>
""", unsafe_allow_html=True)

st.title("🤖 College Assistant Chatbot")
st.markdown("**Your smart context-aware university helpdesk assistant**")

# --- Sidebar ---
with st.sidebar:
    st.header("Controls")
    if st.button("🗑️ Clear Chat History"):
        st.session_state.messages = []
        st.session_state.conversation_context = {"last_intent": None, "last_input": None}
        st.success("Chat cleared!")
        st.rerun()

    st.markdown("---")
    st.info("Ask about admissions, fees, placements, hostels, events, courses, etc.")

    st.markdown("### 📤 Export Chat")
    if st.session_state.messages:
        chat_text = "\n".join([
            f"{'You' if msg['role']=='user' else 'Bot'}: {msg['content']}"
            for msg in st.session_state.messages
        ])
        st.download_button(
            label="Download Chat History",
            data=chat_text,
            file_name=f"chat_{datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt",
            mime="text/plain"
        )
    else:
        st.write("No chat yet.")

# --- Setup ---
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
lemmatizer = WordNetLemmatizer()
ignore_letters = ['?', '!', '.', ',']

with open('intents.json', encoding='utf-8') as file:
    intents = json.load(file)

# Preprocessing
words = []
classes = []
documents = []
for intent in intents['intents']:
    for pattern in intent['patterns']:
        word_list = nltk.word_tokenize(pattern.lower())
        words.extend(word_list)
        documents.append((word_list, intent['tag']))
        if intent['tag'] not in classes:
            classes.append(intent['tag'])

words = [lemmatizer.lemmatize(w) for w in words if w not in ignore_letters]
words = sorted(set(words))
classes = sorted(set(classes))

# --- Model ---
model_path = 'chatbot_model.h5'
words_path = 'words.pkl'
classes_path = 'classes.pkl'

if os.path.exists(model_path):
    model = load_model(model_path)
    with open(words_path, 'rb') as f:
        words = pickle.load(f)
    with open(classes_path, 'rb') as f:
        classes = pickle.load(f)
else:
    training = []
    output_empty = [0] * len(classes)
    for doc in documents:
        bag = [1 if w in doc[0] else 0 for w in words]
        output_row = list(output_empty)
        output_row[classes.index(doc[1])] = 1
        training.append([bag, output_row])

    random.shuffle(training)
    training = np.array(training, dtype=object)
    X_train = np.array(list(training[:, 0]))
    y_train = np.array(list(training[:, 1]))

    model = Sequential([
        Dense(128, input_shape=(len(X_train[0]),), activation='relu'),
        Dense(64, activation='relu'),
        Dense(len(classes), activation='softmax')
    ])
    model.compile(loss='categorical_crossentropy', optimizer=Adam(0.01), metrics=['accuracy'])
    model.fit(X_train, y_train, epochs=200, batch_size=5, verbose=1)

    model.save(model_path)
    with open(words_path, 'wb') as f: pickle.dump(words, f)
    with open(classes_path, 'wb') as f: pickle.dump(classes, f)


# --- Functions ---
def clean_text(sentence):
    return [lemmatizer.lemmatize(w) for w in nltk.word_tokenize(sentence.lower()) if w not in ignore_letters]


def bag_of_words(sentence):
    return np.array([[1 if w in clean_text(sentence) else 0 for w in words]])


def predict_intent(sentence):
    bow = bag_of_words(sentence)
    res = model.predict(bow)[0]
    if np.max(res) < 0.7:
        return "unknown"
    return classes[np.argmax(res)]


def update_context(intent, user_input):
    st.session_state.conversation_context["last_intent"] = intent
    st.session_state.conversation_context["last_input"] = user_input


def generate_response(intent, user_input):
    last = st.session_state.conversation_context.get("last_intent")

    # Context rules
    if last == "placement" and intent in ["internship", "courses"]:
        return "Many companies offering placements also provide internships through our cell."
    if last == "admission" and intent == "fees":
        return "After admission, here's the fee structure..."

    if intent == "unknown":
        tag = random.choice(["admission", "fees", "placement", "hostel", "courses"])
        example = next((p for i in intents['intents'] if i['tag'] == tag for p in i['patterns']), "placement details")
        return f"Sorry, I didn't get that 😅 Try asking: \"{example}\""

    for i in intents['intents']:
        if i['tag'] == intent:
            return random.choice(i['responses'])
    return "That's interesting!"


# --- Chat History ---
st.markdown("### 💬 Conversation History")
if st.session_state.messages:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f'<div class="user-message"><div class="user-bubble"><strong>You:</strong> {msg["content"]}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="bot-message"><div class="bot-bubble"><strong>🤖 Bot:</strong> {msg["content"]}</div></div>', unsafe_allow_html=True)
else:
    st.info("No messages yet. Type or click 🎤 to speak!")

# --- Input (Text + Voice) ---
prompt = st.chat_input("Type your message or click 🎤 to speak...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})

    intent = predict_intent(prompt)
    update_context(intent, prompt)
    reply = generate_response(intent, prompt)

    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()
