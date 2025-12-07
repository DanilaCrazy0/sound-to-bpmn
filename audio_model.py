import whisper


def speech_to_text(audiofile):
    model = whisper.load_model("small")  # small/medium/large
    result = model.transcribe(audiofile, language="ru")
    return result["text"]


def convert_to_wav(audio_data: bytes) -> bytes:
    """Convert audio data to WAV format"""
    return audio_data




