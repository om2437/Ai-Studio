import os
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()
api_key = os.getenv("ELEVENLABS_API_KEY")
client = ElevenLabs(api_key=api_key)

voices = client.voices.get_all()

print(f"You have {len(voices.voices)} voices available:\n")
for v in voices.voices:
    print(f"Name: {v.name}")
    print(f"Voice ID: {v.voice_id}")
    print(f"Category: {v.category}")
    print("---")
