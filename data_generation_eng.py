import os
from google.cloud import texttospeech
from google.api_core import exceptions

# --- Configuration ---
# We define variations of the text to force different prosody (rhythm/stress)
TEXT_VARIATIONS = {
    "positive": "One, two, three, light the Christmas tree!",
    "negative_1": "One, two, three, don't light the Christmas tree!",
    "negative_2": "One, two, three, off the Christmas tree!",
    "negative_3": "One, two, three, four, five!",
    "negative_4": "Christmas tree",
    "negative_5": "funny Christmas tree",
    "negative_5": "One, two, three",
}

LANGUAGE_CODE = "en-US"
OUTPUT_DIR = "en_dataset"


def get_voices(client):
    """Fetches all available voices."""
    print("🔍 Fetching available voices...")
    voices = client.list_voices(language_code=LANGUAGE_CODE)

    ru_voices = [
        voice.name for voice in voices.voices
        if LANGUAGE_CODE in voice.language_codes
    ]

    print(f"✅ Found {len(ru_voices)} unique voices.\n")
    return ru_voices


def generate_dataset():
    client = texttospeech.TextToSpeechClient()

    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    voice_list = get_voices(client)
    total_files = 0
    skipped_files = 0

    # 1. Loop through every Text Variation
    for variant_name, phrase_text in TEXT_VARIATIONS.items():
        print(f"\n--- Processing Variation: {variant_name} ('{phrase_text}') ---")

        # 2. Loop through every Voice
        for voice_name in voice_list:

            input_text = texttospeech.SynthesisInput(text=phrase_text)

            voice_params = texttospeech.VoiceSelectionParams(
                language_code=LANGUAGE_CODE,
                name=voice_name
            )

            audio_config = texttospeech.AudioConfig(
                audio_encoding=texttospeech.AudioEncoding.LINEAR16,
            )

            try:
                response = client.synthesize_speech(
                    input=input_text,
                    voice=voice_params,
                    audio_config=audio_config
                )

                # --- Construct Filename ---
                safe_voice = voice_name.replace("-", "_")
                filename = f"{safe_voice}_{variant_name}.wav"
                filepath = os.path.join(OUTPUT_DIR, filename)

                with open(filepath, "wb") as out:
                    out.write(response.audio_content)

                # Print progress on same line
                print(f"\r💾 Saved: {filename:<50}", end="", flush=True)
                total_files += 1

            except exceptions.InvalidArgument:
                skipped_files += 1
                continue
            except Exception as e:
                print(f"\n❌ Error: {e}")
                continue

    print(f"\n\n🎉 Dataset Generation Complete!")
    print(f"Total Clips: {total_files}")
    print(f"Location: {OUTPUT_DIR}")


if __name__ == "__main__":
    # os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "service_account.json"
    generate_dataset()