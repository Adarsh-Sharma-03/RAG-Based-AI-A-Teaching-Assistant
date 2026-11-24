import requests
import json
import os
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import joblib

def create_embedding(text_list):
    # r = requests.post("http://localhost:11434/api/embeddings", json={ # this is a localhost port of bge-m3 model by ollama, you can find it in ollama documentation and simply in google search
    r = requests.post("http://localhost:11434/api/embed", json={ # this is for multiple requests means passing a lot of text in the form of list
        "model": "bge-m3",
        # "prompt": text # for single request
        "input": text_list # for multiple requests
    })
    # print(r.json())
    print("Status Code:", r.status_code)
    print("API Response:", r.text[:2000])

    r.raise_for_status()


    embedding = r.json()['embeddings']
    return embedding

jsons = os.listdir("jsons")

my_dicts = []
chunk_id = 0
for json_file in jsons:
    with open(f'jsons/{json_file}') as f:
        content = json.load(f) # loading content of each and every json file
        print(f"Creating Embeddings for {json_file}")
    embeddings = create_embedding([c['text'] for c in content['chunks']])
    for i, chunk in enumerate (content['chunks']): # enumerate gives index and iterables
        # print(chunk) # loading only chunks in json file
        chunk['chunk_id'] = chunk_id # adding new key 'chunk_id'
        chunk['embedding'] = embeddings[i]
        chunk_id+=1 # increase by 1 for every chunk
        my_dicts.append(chunk) # adding updated chunk in my_dicts

# print(my_dicts)

# creating pandas DataFrame of each embedding
df = pd.DataFrame.from_records(my_dicts)

#save the dataframe
joblib.dump(df, "embedding.joblib")
print(df)
