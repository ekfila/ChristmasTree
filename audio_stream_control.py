import pyaudio
import numpy as np
import time
import threading
import logging
from model_predict import detect_triggerword_audio

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

# --- Constants ---
SAMPLE_RATE = 44100
CHANNELS = 1
FORMAT = pyaudio.paInt16
WINDOW_SECONDS = 10
STRIDE_SECONDS = 1

FRAMES_PER_WINDOW = int(SAMPLE_RATE * WINDOW_SECONDS)
FRAMES_PER_STRIDE = int(SAMPLE_RATE * STRIDE_SECONDS)
CHUNK = FRAMES_PER_STRIDE

# --- Shared State Variables ---
# The buffer accessed by both threads
audio_buffer = np.zeros(FRAMES_PER_WINDOW, dtype=np.int16)

# A lock to ensure only one thread touches the buffer at a time
buffer_lock = threading.Lock()

# An event to signal the predictor that new data has arrived
new_data_event = threading.Event()

# A flag to control the main loops
running = True


def audio_callback(in_data, frame_count, time_info, status):
    new_frames = np.frombuffer(in_data, dtype=np.int16)

    latency_ms = (time_info['current_time'] - time_info['input_buffer_adc_time']) * 1000
    # logging.info(f"New {new_frames.shape[0] / SAMPLE_RATE}s of audio are available with {latency_ms:.0f} ms latency")

    # Update the shared buffer safely
    # This callback runs in a separate thread, so we still need the lock
    global audio_buffer
    with buffer_lock:
        audio_buffer[:-CHUNK] = audio_buffer[CHUNK:]
        audio_buffer[-CHUNK:] = new_frames

        # Signal the predictor
    new_data_event.set()

    return (None, pyaudio.paContinue if running else pyaudio.paAbort)


def start_audio_stream():
    p = pyaudio.PyAudio()
    # Open stream with callback
    stream = p.open(format=FORMAT,
                    channels=CHANNELS,
                    rate=SAMPLE_RATE,
                    input=True,
                    frames_per_buffer=CHUNK,
                    stream_callback=audio_callback)

    stream.start_stream()
    logging.info(f"Stream started with callback...")
    return p, stream


def predictor_thread():
    """
    Waits for the signal, copies the buffer, and runs detection.
    """
    logging.info('Predictor started')

    i = 0
    while running:
        # Wait until the listener signals that a new chunk is ready
        # timeout=1 allows the loop to check 'running' flag if no audio comes in
        if new_data_event.wait(timeout=1):
            logging.info("Recieved a signal")
            new_data_event.clear()  # Reset the event

            # Create a local copy of the buffer so we don't hold the lock
            # while the heavy model is running
            with buffer_lock:
                current_window = audio_buffer.copy()

            logging.info(f'Start detecting {i * STRIDE_SECONDS}s...')

            # Run detection on the copy (Slow operation)
            # if detect_triggerword_audio_extended(current_window):
            #     print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", end="")

            if detect_triggerword_audio(current_window):
                print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", end="")

            else:
                print("-\n", end="")

            logging.info(f'Finish detecting {i * STRIDE_SECONDS}s')
            i += 1

        # --- Main Execution ---


if __name__ == "__main__":
    try:
        t_predict = threading.Thread(target=predictor_thread)
        t_predict.start()

        p, stream = start_audio_stream()

        while t_predict.is_alive() and stream.is_active():
            time.sleep(0.1)

    except KeyboardInterrupt:
        print("\nStopping threads...")
        running = False

        # Unblock the predictor if it's waiting
        new_data_event.set()

        # Wait for threads to finish
        t_predict.join()
        print("System shutdown complete.")
