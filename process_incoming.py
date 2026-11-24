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

    embedding = r.json()['embeddings']
    return embedding

def inference(prompt):
    r = requests.post("http://localhost:11434/api/generate", json={
        "model": "deepseek-r1:1.5b",
        "prompt": prompt,
        "stream": False # Do not stream or show any unneccessary details
    })

    response = r.json()
    print(response)
    return response
df = joblib.load('embedding.joblib')

incoming_query = input("Ask a Question: ")
question_embedding = create_embedding(incoming_query)[0]
# print(question_embedding)


# Finding similarities of question embedding
# cosine_similarity function takes 2 dimensional vectors and if we print
# print(df['embedding'].values) #Output--> embeddings in list form
# print(df['embedding'].shape) #Output--> (812, ), which means it is a one dimensional vector

# To make it 2 dimensional, we use numpy's 2 vstack function
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding']).shape) #Output--> (6, 1024 ), a 2 dimensional vector

# So applying it
similarities = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten() # gives the flatten array of cosine similarity of embedding and our given input question embedding
# print(similarities) #Output-->[0.53249907 0.44942237 0.57512047 0.35956817 0.42459348 0.64482312]
# This array contain some values and the higher value means more similarity, at index 5 the higher value 0.6448... means 6th chunk's text is more similar to incoming query

top_results = 3 # Only top 3 chunks will be printed
max_indx = similarities.argsort()[::-1][0:top_results] # argsort() sorts an array in ascending order, we reversed it to get highest similarity first, and we just took only 3 values
# print(max_indx) #Output--> [5, 2, 0], 5th index has higher similarity then 2nd index then zeroth

# printing it in more clear way
new_df = df.loc[max_indx]
# print(new_df[["title", "number", "text"]])

prompt = f'''I am teaching web development in my Sigma Web Development Course. Here are video subtitle chunks containing the video title,
video number, start time in seconds, end time in seconds, the text at that time:

{new_df[["title", "number", "start", "end", "text"]].to_json(orient = "records")}

"{incoming_query}"
User marked this question related to the video chunks, you have to answer in human way (don't mention the above format, its hust for you) where and how much content is taught in which video (in which
video and at what timestamp) and guide the user to go to that particular video. If user asks unrelated question, tell him that you can
only answer questions related to the course'''

with open ("prompt.txt", "w") as f:
    f.write(prompt)

# printing the response of model in systematic manner
# for index, item in new_df.iterrows():
#     print(index, item['title'], item['number'], item['text'], item['start'], item['end'])

response = inference(prompt)["response"]
print(response)

# putting the response into response.txt
with open("response.txt", "w") as f:
    f.write(response)