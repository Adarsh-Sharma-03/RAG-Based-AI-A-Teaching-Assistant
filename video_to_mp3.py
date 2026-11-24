# Converting all video into .mp3
import os
import subprocess
files = os.listdir("videos")

# print (files) # print all files in the 'videos' folder

for file in files:
    print(file)
    tutorial_no = (file.split("Tutorial _")[1].split("(3")[0]) #splitting file names until only tutorial number comes i.e. 3, 17 etc
    print(tutorial_no)
    file_name = (file.split("_")[0])
    print(file_name)
    # subprocess.run(["ffmpeg", "-i", f"videos/{file}", f"audios/{tutorial_no}_{file_name}.mp3"]) #only 1 time run, because already the .mp3 files have been created