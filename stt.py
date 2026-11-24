import whisper
import json
model = whisper.load_model("large-v2") # loads the model, size=2.87GB
result = model.transcribe(audio= "audios/sample.mp3",
                        language="hi",
                        task="translate")
# print(result["text"]) # prints only text part of whole result
# print(result["segments"]) # print only segment list

chunks = []
for segment in result["segments"]:
    chunks.append({"Start": segment["start"],
                   "End": segment["end"],
                   "Text": segment["text"]
                   })
print(chunks)

with open ("output.json", "w") as f:
    json.dump(chunks, f)