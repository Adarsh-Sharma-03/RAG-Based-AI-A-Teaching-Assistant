import os
import whisper
import json

# Loading the model
model = whisper.load_model("large-v2")

audios = os.listdir("audios")

for audio in audios:
    if ("_" in audio): # to resolve the error of sample.mp3
        number = audio.split("_")[0]
        title = audio.split("_")[1][:-4] # last 4 characters excluded
        # print (audio)
        print (number, title)
        result = model.transcribe(audio=f"audios/sample.mp3",
        # result = model.transcribe(audio=f"audios/{audio}",
                                  language = 'hi',
                                  task = 'translate',
                                  word_timestamps = False)
        chunks = []
        for segment in result["segments"]:
            chunks.append({"Number": number, # video number
                           "Title": title, # video title
                           "Start": segment["start"],
                            "End": segment["end"],
                            "Text": segment["text"]
                   })

        chunks_with_metadata = {"Chunks": chunks, "Text": result['text']}
        with open(f"jsons/{audio}.json", "w") as f:
            json.dump(chunks_with_metadata, f)