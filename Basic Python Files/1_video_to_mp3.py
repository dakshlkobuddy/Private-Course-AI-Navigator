# converts the videos to mp3 
import os
import subprocess

files=os.listdir("Videos")
# print(files)

for file in files:
    # print(file)
    tutorial_number=file.split(".mp4")[0].split(" #")[1]
    # print(tutorial_number)
    file_name = file.split(" _ ")[0]
    print(tutorial_number, file_name)
    subprocess.run(['ffmpeg', '-i', f"Videos/{file}", f"Audios/{tutorial_number}_{file_name}.mp3"])