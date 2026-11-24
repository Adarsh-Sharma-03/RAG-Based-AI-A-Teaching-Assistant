
import requests
import json
import os
import pandas as pd
import joblib
import time


# -----------------------------------------
# 1. Ollama Embedding Function
# -----------------------------------------

def create_embedding(text_list):

    url = "http://localhost:11434/api/embed"

    payload = {
        "model": "bge-m3",
        "input": text_list
    }

    response = requests.post(
        url,
        json=payload,
        timeout=300
    )

    if not response.ok:
        raise RuntimeError(
            f"Ollama API Error: {response.status_code}\n"
            f"{response.text[:2000]}"
        )

    data = response.json()

    if "embeddings" not in data:
        raise RuntimeError(
            f"Embeddings not found in response: {data}"
        )

    return data["embeddings"]


# -----------------------------------------
# 2. Check JSON Folder
# -----------------------------------------

json_folder = "jsons"

if not os.path.exists(json_folder):
    raise FileNotFoundError(
        f"Folder '{json_folder}' not found!"
    )

jsons = sorted([
    file for file in os.listdir(json_folder)
    if file.lower().endswith(".json")
])

if not jsons:
    raise ValueError("No JSON files found in jsons folder!")

print("Total JSON files:", len(jsons))


# -----------------------------------------
# 3. Initialize Variables
# -----------------------------------------

my_dicts = []

chunk_id = 0

batch_size = 8


# -----------------------------------------
# 4. Process JSON Files
# -----------------------------------------

for file_number, json_file in enumerate(jsons, start=1):

    print("\n" + "=" * 60)
    print(f"File {file_number}/{len(jsons)}: {json_file}")
    print("=" * 60)

    file_path = os.path.join(json_folder, json_file)

    with open(file_path, "r", encoding="utf-8") as f:
        content = json.load(f)

    chunks = content.get("chunks", [])

    if not chunks:
        print("No chunks found. Skipping this file.")
        continue

    print("Total chunks:", len(chunks))

    total_batches = (len(chunks) + batch_size - 1) // batch_size

    file_embeddings = []

    # -------------------------------------
    # 5. Generate Embeddings in Batches
    # -------------------------------------

    for i in range(0, len(chunks), batch_size):

        batch = chunks[i:i + batch_size]

        batch_number = (i // batch_size) + 1

        batch_texts = [
            chunk["text"] for chunk in batch
        ]

        print(
            f"\nProcessing batch {batch_number}/{total_batches}"
        )

        print(
            "Maximum text length:",
            max(len(text) for text in batch_texts)
        )

        try:

            batch_embeddings = create_embedding(batch_texts)

            if len(batch_embeddings) != len(batch):
                raise RuntimeError(
                    "Number of embeddings does not match "
                    "number of chunks!"
                )

            file_embeddings.extend(batch_embeddings)

            print(
                f"Batch {batch_number} completed successfully!"
            )

        except Exception as e:

            print(
                f"\nERROR in file: {json_file}"
            )

            print(
                f"Failed batch: {batch_number}/{total_batches}"
            )

            print("Error:", str(e))

            raise

        time.sleep(0.2)

    # -------------------------------------
    # 6. Attach Embeddings to Chunks
    # -------------------------------------

    for i, chunk in enumerate(chunks):

        chunk["chunk_id"] = chunk_id

        chunk["embedding"] = file_embeddings[i]

        chunk_id += 1

        my_dicts.append(chunk)

    print(
        f"\nCompleted file: {json_file}"
    )


# -----------------------------------------
# 7. Create Pandas DataFrame
# -----------------------------------------

print("\nCreating DataFrame...")

df = pd.DataFrame.from_records(my_dicts)


# -----------------------------------------
# 8. Save Embeddings
# -----------------------------------------

output_file = "embedding.joblib"

joblib.dump(df, output_file)

print("\n" + "=" * 60)
print("EMBEDDING GENERATION COMPLETED!")
print("=" * 60)

print("Total chunks processed:", len(df))
print("Embedding dimensions:", len(df.iloc[0]["embedding"]) if not df.empty else 0)
print("Saved file:", output_file)

print("\nDataFrame Preview:")
print(df.head())
