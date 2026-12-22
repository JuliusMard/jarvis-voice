from pathlib import Path

import soundfile as sf

DATA_DIR = Path("data/LibriSpeech/dev-clean") #assumes you are in the directory containing data



if __name__ == "__main__":
    flac_files = list(DATA_DIR.rglob("*.flac"))
    print(f"Amount of Flac files: {len(flac_files)}")
    dd = {} #data dict
    for speaker_id in DATA_DIR.iterdir():
        voice_list = []
        for chapter_ids in speaker_id.iterdir():
            for voice in chapter_ids.iterdir():
                if voice.suffix == ".flac":
                    voice_list.append(voice)
        dd[speaker_id.name] = voice_list
    # Sanity checks
    print(f"Numbers of speakers: {len(dd)}")
    print(f"Min and max number of files per speaker: Min is {min(len(files) for files in dd.values())} max is {max(len(files) for files in dd.values())}")
    print(sum(len(files) for files in dd.values()) == len(flac_files))

    shortest = float("inf")
    longest = 0
    dur = 0
    durations = []
    for file in flac_files:
        time = sf.info(file).duration
        shortest = min(shortest, time)
        longest = max(longest, time)
        dur += time
        durations.append(time)
    average = dur / len(flac_files)
    print(f"shortest clip is: {shortest}")
    print(f"longest clip is: {longest}")
    print(f"average clip is: {average}")
    print(sum(1 for d in durations if d < 2))
    print(f"sample rate: {sf.info(flac_files[0]).samplerate}")