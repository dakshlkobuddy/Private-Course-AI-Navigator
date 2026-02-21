import os
import json
import joblib
import pandas as pd
import re
from sentence_transformers import SentenceTransformer

# ============================================
# CONFIG
# ============================================
JSON_FOLDER = "newjsons1"
OUTPUT_FILE = "embeddings.joblib"
BATCH_SIZE = 16  # safe batch size for local model

# Load local embedding model
print("🔄 Loading local embedding model (bge-small-en)...")
model = SentenceTransformer("BAAI/bge-small-en")
print("✅ Model loaded successfully!")


# ============================================
# TEXT CLEANING
# ============================================
def clean_text(text):
    """Sanitize transcript text before embedding."""
    if not isinstance(text, str):
        return None

    text = text.strip()
    if not text:
        return None

    # Remove null/control characters
    text = re.sub(r'[\x00-\x1F\x7F]', ' ', text)

    # Remove extremely long segments (rare)
    if len(text) > 5000:
        return None

    return text


# ============================================
# EMBEDDING FUNCTION
# ============================================
def embed_batch(text_batch):
    """Return embeddings for a batch of texts."""
    return model.encode(text_batch, show_progress_bar=False).tolist()


# ============================================
# MAIN PROCESS
# ============================================
if os.path.exists(OUTPUT_FILE):
    print("✅ Embeddings already exist. Loading from file...")
    df = joblib.load(OUTPUT_FILE)

else:
    print("🚀 Starting embedding generation (Local Model)...")

    json_files = os.listdir(JSON_FOLDER)
    all_chunks = []
    chunk_id = 0

    for json_file in json_files:
        if not json_file.endswith(".json"):
            continue

        print(f"\n🔹 Processing file: {json_file}")

        with open(f"{JSON_FOLDER}/{json_file}", encoding="utf-8") as f:
            content = json.load(f)

        raw_chunks = content["chunks"]
        clean_chunks = []
        clean_texts = []

        # Clean text
        for c in raw_chunks:
            text = clean_text(c.get("text"))
            if text:
                c = c.copy()
                c["text"] = text
                clean_chunks.append(c)
                clean_texts.append(text)

        print(f"   ✔ Valid chunks: {len(clean_chunks)}")

        if len(clean_chunks) == 0:
            print("⚠️ Skipping file — All chunks invalid.")
            continue

        # ============================
        # BATCH EMBEDDING
        # ============================
        for i in range(0, len(clean_texts), BATCH_SIZE):
            batch = clean_texts[i:i + BATCH_SIZE]
            print(f"   ↳ Embedding batch {i} - {i + len(batch)}")

            embeddings = embed_batch(batch)

            for j, emb in enumerate(embeddings):
                c = clean_chunks[i + j].copy()
                c["chunk_id"] = chunk_id
                c["embedding"] = emb

                all_chunks.append(c)
                chunk_id += 1

        print(f"✔ File completed: {json_file}")

    # ============================
    # SAVE FINAL DF
    # ============================
    df = pd.DataFrame(all_chunks)
    joblib.dump(df, OUTPUT_FILE)

    print(f"\n✅ ALL DONE! Embeddings saved → {OUTPUT_FILE}")

print(f"\n📦 Total chunks embedded: {len(df)}")
