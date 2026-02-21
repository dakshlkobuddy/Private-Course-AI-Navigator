# RAG AI Teaching Assistant — Quick Start

This repository contains a small Retrieval-Augmented Generation (RAG) pipeline that converts course videos into searchable embeddings and uses them to build prompts for an LLM. The steps below explain how to run the pipeline on your own data.

**Prerequisites**
- **Python:** 3.10 or newer
- **Required packages:** `pandas`, `numpy`, `scikit-learn`, `requests`, `joblib` (install with `pip install pandas numpy scikit-learn requests joblib`)
- **Optional:** a local Ollama embedding/LLM server if your scripts call it (or modify `9_ollama_api.py` to use a hosted API)

**Workspace layout (important files)**
- `Videos/` : put your raw video files here
- `Audios/` : output folder for generated MP3s
- `jsons/` : transcript/chunk JSON files produced from audio
- `Python Files/` : processing scripts (examples: `1_video_to_mp3.py`, `2_mp3_to_json.py`, `3_json_to_embeddings.py`, `4_cosine_similarity.py`, `5_saving_dataframe_to_joblib.py`, `6_process_incoming.py`, `7_prompt_LLM.py`, `9_ollama_api.py`)

**Step 1 — Add your videos**
- Move all course video files into the `Videos/` folder.

**Step 2 — Convert videos to MP3**
- Run the script that extracts audio from videos:

```powershell
python "Python Files/1_video_to_mp3.py"
```

The MP3 files will be written to the `Audios/` folder.

**Step 3 — Convert MP3 to JSON (transcription + chunking)**
- Run the transcription/segmentation script to produce one or more JSON files per audio file:

```powershell
python "Python Files/2_mp3_to_json.py"
```

These JSON files land in the `jsons/` folder and should include a `chunks` array with `text` for each chunk.

**Step 4 — Create embeddings and save as joblib**
- Produce embeddings for each chunk and save the combined DataFrame (including embeddings) to disk. Either:

```powershell
python "Python Files/3_json_to_embeddings.py"
# or
python "Python Files/5_saving_dataframe_to_joblib.py"
```

- The result is a joblib file you can load later to avoid re-computing embeddings.

**Step 5 — Querying / Prompt generation**
- Load the saved joblib DataFrame, find the most relevant chunks for a user query, and assemble a prompt to send to the LLM. Example utilities:

- Search / nearest-neighbor: `Python Files/4_cosine_similarity.py` or `Python Files/6_process_incoming.py`
- Prompt-builder: `Python Files/7_prompt_LLM.py`
- LLM API caller: `Python Files/9_ollama_api.py`

Example usage (interactive):

```powershell
# Load joblib inside a Python session
python -c "import joblib; df = joblib.load('path/to/your_embeddings.joblib'); print(len(df))"

# Run the search script
python "Python Files/4_cosine_similarity.py"
```

**Troubleshooting & tips**
- If embeddings fail, check that the embedding service (e.g., Ollama) is running and reachable.
- Ensure all stored embeddings have the same dimensionality before stacking with `np.vstack`.
- For large datasets, consider an ANN index (FAISS, Annoy) instead of full similarity sorting.
- Replace `input()` calls with CLI args for non-interactive runs or CI.

If you want, I can (pick one):
- run the pipeline locally to verify outputs (requires access to your environment),
- add a `requirements.txt`, or
- add a small example script that demonstrates loading the joblib and performing a sample query.

---
Last updated: November 2025