from datetime import datetime

import pyaudio
import wave
import time
import threading
import sys
import os
import numpy as np  # Added for math operations
from pynput import keyboard

# --- Constants ---
SAMPLE_RATE = 44100
CHANNELS = 1
FORMAT = pyaudio.paInt16
CHUNK = 1024
OUTPUT_FILENAME_PREFIX = os.path.join("My_recordings_pos", "recording_")
os.makedirs(OUTPUT_FILENAME_PREFIX, exist_ok=True)

class AudioRecorder:
    def __init__(self):
        self.p = pyaudio.PyAudio()
        self.stream = None
        self.frames = []
        self.is_recording = False
        self.lock = threading.Lock()

    def callback(self, in_data, frame_count, time_info, status):
        if self.is_recording:
            with self.lock:
                self.frames.append(in_data)
        return (None, pyaudio.paContinue)

    def normalize_audio(self, raw_bytes):
        """
        Converts bytes to numpy array, normalizes to -0.1dB, 
        and converts back to bytes.
        """
        # 1. Convert raw bytes to numpy array (int16)
        audio_data = np.frombuffer(raw_bytes, dtype=np.int16)
        
        # 2. Find the peak amplitude (absolute value)
        if len(audio_data) == 0:
            return raw_bytes
            
        peak = np.max(np.abs(audio_data))
        
        # 3. Calculate scaling factor
        # 32767 is the max positive value for a 16-bit integer
        # We target slightly below max (32000) to leave a tiny bit of headroom
        target_level = 32000 
        
        if peak == 0:
            return raw_bytes # Avoid division by zero for silence
            
        scale_factor = target_level / peak
        
        # 4. Apply scaling
        # If the audio is already loud, scale_factor will be ~1.0
        # If quiet, it will be > 1.0
        normalized_data = (audio_data * scale_factor).astype(np.int16)
        
        return normalized_data.tobytes()

    def save_recording(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{OUTPUT_FILENAME_PREFIX}{timestamp}.wav"
        
        with self.lock:
            data_to_write = b''.join(self.frames)
            self.frames = [] 
        
        if len(data_to_write) < 1000: 
            return

        # --- NORMALIZATION STEP ---
        print(" Normalizing...", end="", flush=True)
        final_data = self.normalize_audio(data_to_write)
        # --------------------------

        wf = wave.open(filename, 'wb')
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(self.p.get_sample_size(FORMAT))
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(final_data)
        wf.close()
        
        print(f"\r Saved: {filename}        ") # Spaces clear the "Normalizing..." text

    def start(self):
        self.stream = self.p.open(format=FORMAT,
                                  channels=CHANNELS,
                                  rate=SAMPLE_RATE,
                                  input=True,
                                  frames_per_buffer=CHUNK,
                                  stream_callback=self.callback)
        self.stream.start_stream()
        print(f"--- Recorder Ready ---")
        print(f"Hold [SPACE] to record. Press [ESC] to quit.")

    def stop(self):
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
        self.p.terminate()

# --- Keyboard Handlers ---
def on_press(key, recorder):
    if key == keyboard.Key.space:
        if not recorder.is_recording:
            print("Recording...", end="\r", flush=True)
            recorder.is_recording = True

def on_release(key, recorder):
    if key == keyboard.Key.space:
        if recorder.is_recording:
            recorder.is_recording = False
            recorder.save_recording()
    if key == keyboard.Key.esc:
        return False 

# --- Main Execution ---
if __name__ == "__main__":
    recorder = AudioRecorder()
    recorder.start()

    with keyboard.Listener(
            on_press=lambda k: on_press(k, recorder),
            on_release=lambda k: on_release(k, recorder)) as listener:
        listener.join()

    recorder.stop()
    print("\nExiting.")