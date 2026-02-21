import os
import json
import math

n = int(input("Enter the number that how many chunks you want to merge:- ")) # Number of chunks to merge together

INPUT_DIR = "jsons"
OUTPUT_DIR = "newjsons1"

os.makedirs(OUTPUT_DIR, exist_ok=True)

for filename in os.listdir(INPUT_DIR):
    if not filename.endswith(".json"):
        continue

    filepath = os.path.join(INPUT_DIR, filename)

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ✅ Safety check
    if "chunks" not in data or not data["chunks"]:
        print(f"⚠️ Skipping empty or invalid file: {filename}")
        continue

    new_chunks = []
    num_chunks = len(data["chunks"])
    num_groups = math.ceil(num_chunks / n)

    for i in range(num_groups):
        start_idx = i * n
        end_idx = min((i + 1) * n, num_chunks)
        chunk_group = data["chunks"][start_idx:end_idx]

        merged_text = " ".join(
            c.get("text", "").strip() for c in chunk_group
        )

        new_chunks.append({
            "number": chunk_group[0]["number"],        
            "title": chunk_group[0]["title"],
            "start": chunk_group[0]["start"],
            "end": chunk_group[-1]["end"],
            "text": merged_text
        })

    output_path = os.path.join(OUTPUT_DIR, filename)

    with open(output_path, "w", encoding="utf-8") as json_file:
        json.dump(
            {
                "chunks": new_chunks,
                "text": data.get("text", "")
            },
            json_file,
            indent=4,
            ensure_ascii=False
        )

    print(f"✅ Processed {filename} → {len(new_chunks)} merged chunks created")