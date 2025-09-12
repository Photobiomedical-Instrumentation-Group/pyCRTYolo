# from mainprocess import runPipeline
# from os import listdir
# from pathlib import Path

# videosFolder = Path("Videos")
# videoPaths = [
#     string for string in sorted(listdir(videosFolder)) if ".mp4" in string
# ]

# conversionStrategy

# testValues = {
#     "v1_ffmpeg": 
# }

# for videoPath in videoPaths:
    

from dataOperationv2 import checkFFmpegAvailable
from logConfig import setupLogger

logger = setupLogger(
    "loggingConfig.toml", "messages.log", "fileAndStdout", "DEBUG"
)
print(checkFFmpegAvailable("penis"))
