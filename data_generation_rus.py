import os
from google.cloud import texttospeech
from google.api_core import exceptions

# --- Configuration ---
# We define variations of the text to force different prosody (rhythm/stress)
TEXT_VARIATIONS = {
    "with_punct": "Раз, два, три, ёлочка ne гори!",  # Pauses, emphasis on end
    "no_punct": "Раз два три ёлочка ne гори",  # Flatter, faster, continuous
    # "see_figure": "Раз, два, три: морская фигура, на месте замри",
    # "look_here": "Раз, два, три! Ну-ка сюда смотри!",
    # "pommes_frittes": "Раз, два, три! Картошка фри!",
    # "repeat": "Раз, два, три! Ну-ка повтори!",
    # "freeze_tree": "Раз, два, три, ёлочка, замри!",
    # "look_girl": "Раз, два, три! Девочка, смотри!",
    # "burn_bread": "Раз, два, три! Булочка, гори!"
}

LANGUAGE_CODE = "ru-RU"
OUTPUT_DIR = "TTS_generated_positives"
# OUTPUT_DIR = "TTS_generated_false_triggers"

# --- Augmentation Parameters ---
# Rate: 1.0 is normal.
SPEAKING_RATES = [0.85, 1.0, 1.15, 1.3]

# Pitch: Standard voices only (Chirp/HD ignored)
PITCHES = [-2.0, 0.0, 2.0]


def get_russian_voices(client):
    """Fetches all available voices."""
    print("🔍 Fetching available Russian voices...")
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

    voice_list = get_russian_voices(client)
    total_files = 0
    skipped_files = 0

    # 1. Loop through every Text Variation
    for variant_name, phrase_text in TEXT_VARIATIONS.items():
        print(f"\n--- Processing Variation: {variant_name} ('{phrase_text}') ---")

        # 2. Loop through every Voice
        for voice_name in voice_list:

            # Smart Check: Disable pitch shift for Chirp/HD voices
            if "Chirp" in voice_name or "HD" in voice_name:
                current_pitches = [0.0]
            else:
                current_pitches = PITCHES

            # 3. Loop through Rates and Pitches
            for rate in SPEAKING_RATES:
                for pitch in current_pitches:

                    input_text = texttospeech.SynthesisInput(text=phrase_text)

                    voice_params = texttospeech.VoiceSelectionParams(
                        language_code=LANGUAGE_CODE,
                        name=voice_name
                    )

                    audio_config = texttospeech.AudioConfig(
                        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                        speaking_rate=rate,
                        pitch=pitch
                    )

                    try:
                        response = client.synthesize_speech(
                            input=input_text,
                            voice=voice_params,
                            audio_config=audio_config
                        )

                        # --- Construct Filename ---
                        # Format: voiceID_variant_rate_pitch.wav
                        # Example: ru-RU-Wavenet-A_no_punct_r1.0_p0.0.wav
                        safe_voice = voice_name.replace("ru-RU-", "")
                        filename = f"{safe_voice}_{variant_name}_r{rate}_p{pitch}.wav"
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
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "service_account.json"
    generate_dataset()
