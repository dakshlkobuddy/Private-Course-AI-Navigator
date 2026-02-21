import os
import json
import requests
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================
# LOAD .env FILE
# ============================================
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    print("❌ GROQ_API_KEY missing in .env")
    exit(1)


# ============================================
# CONFIG
# ============================================
LLM_MODEL = "llama-3.1-70b-versatile"

TOP_RESULTS = 5
SIMILARITY_THRESHOLD = 0.35
EMBEDDINGS_FILE = "embeddings.joblib"

# Load local embedding model
print("🔄 Loading local embedding model (bge-small-en)...")
embed_model = SentenceTransformer("BAAI/bge-small-en")
print("✅ Local embedding model loaded.")

# Load local summarizer
print("🔄 Loading summarizer model (flan-t5-small)...")
summary_tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
summary_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
print("✅ Summarizer loaded successfully!")


# ============================================
# UTIL: Seconds → MM:SS
# ============================================
def seconds_to_mmss(seconds):
    try:
        seconds = float(seconds)
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m:02d}:{s:02d}"
    except:
        return "00:00"


# ============================================
# EMBEDDINGS — Local Model
# ============================================
def create_embedding(text):
    return embed_model.encode([text], show_progress_bar=False)[0].tolist()


# ============================================
# SUMMARIZER (AVOIDS HUGE PROMPTS)
# ============================================
def summarize_text(text):
    inputs = summary_tokenizer(
        text,
        return_tensors="pt",
        max_length=512,
        truncation=True
    )
    outputs = summary_model.generate(
        inputs["input_ids"],
        max_new_tokens=250,
        num_beams=4
    )
    return summary_tokenizer.decode(outputs[0], skip_special_tokens=True)


# ============================================
# LLM — Groq (Llama-3.1 70B)
# ============================================
def inference(prompt):
    try:
        url = "https://api.groq.com/openai/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "You are an expert teaching assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
        }

        r = requests.post(url, headers=headers, json=payload)
        r.raise_for_status()

        return r.json()["choices"][0]["message"]["content"]

    except Exception as e:
        print("❌ LLM API Error:", e)
        print("⚠️ The prompt exceeded Groq's input size limit.")
        exit(1)


# ============================================
# SAFETY CHECK
# ============================================
if not os.path.exists(EMBEDDINGS_FILE):
    print("❌ embeddings.joblib not found. Generate embeddings first.")
    exit(1)


# ============================================
# LOAD DF + PREPROCESS
# ============================================
df = joblib.load(EMBEDDINGS_FILE)

df["start_mmss"] = df["start"].apply(seconds_to_mmss)
df["end_mmss"] = df["end"].apply(seconds_to_mmss)

embedding_matrix = np.vstack(df["embedding"])


# ============================================
# USER INPUT
# ============================================
incoming_query = input("\nAsk Your Query: ").strip()
question_embedding = create_embedding(incoming_query)


# ============================================
# SIMILARITY SEARCH
# ============================================
similarities = cosine_similarity(
    embedding_matrix,
    [question_embedding]
).flatten()

max_indx = similarities.argsort()[::-1][:TOP_RESULTS]
valid_indx = [i for i in max_indx if similarities[i] > SIMILARITY_THRESHOLD]

if not valid_indx:
    print("\n❌ Topic not found in course.")
    exit()

new_df = df.iloc[valid_indx]


# ============================================
# BUILD COMPRESSED CONTEXT  (IMPORTANT FIX)
# ============================================
combined_text = ""

for _, row in new_df.iterrows():
    combined_text += (
        f"Video {row['number']} ({row['start_mmss']}–{row['end_mmss']}): "
        f"{row['text']}\n\n"
    )

print("\n🔄 Compressing context to avoid large Groq prompt...")
compressed_context = summarize_text(
    f"Summarize the key ideas from the following content:\n\n{combined_text}"
)
print("✅ Context compressed successfully!")


# ============================================
# FINAL PROMPT (SAFEST FORMAT)
# ============================================
prompt = f"""
You are an AI Teaching Assistant.

Here is a compressed summary of lecture sections relevant to the question:

{compressed_context}

User Question: "{incoming_query}"

TASK:
- Give a simple, correct answer.
- Mention the VIDEO NUMBER.
- Mention the exact TIMESTAMP (MM:SS).
- Help user navigate the lecture.
"""

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)


# ============================================
# LLM RESPONSE
# ============================================
response = inference(prompt)

print("\n✅ FINAL ANSWER:\n")
print(response)

with open("response.txt", "w", encoding="utf-8") as f:
    f.write(response)


# ============================================
# CONFIDENCE SUMMARY
# ============================================
print("\n📊 Confidence Summary:\n")

video_confidence = {}

for idx in valid_indx:
    video_no = df.iloc[idx]["number"]
    score = similarities[idx]

    video_confidence[video_no] = max(
        score, video_confidence.get(video_no, 0)
    )

for video, score in video_confidence.items():
    print(f"Video {video} → Best Confidence: {round(score, 3)}")
