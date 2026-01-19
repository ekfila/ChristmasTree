
import logging
import numpy as np
import pyaudio
import threading
import time
import xled

from model_predict import detect_triggerword_audio
from twinkly_param import TWINKLY_IP, TWINKLY_MAC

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

time_offset = 0
last_recorded_time = 0

# A lock to ensure only one thread touches the buffer at a time
buffer_lock = threading.Lock()

# An event to signal the predictor that new data has arrived
new_data_event = threading.Event()

# A flag to control the main loops
running = True


def audio_callback(in_data, frame_count, time_info, status):
    new_frames = np.frombuffer(in_data, dtype=np.int16)

    latency_ms = (time_info['current_time'] - time_info['input_buffer_adc_time']) * 1000
    logging.info(f"New {new_frames.shape[0] / SAMPLE_RATE}s of audio are available with {latency_ms:.0f} ms latency")

    # Update the shared buffer safely
    # This callback runs in a separate thread, so we still need the lock
    global audio_buffer
    with buffer_lock:
        audio_buffer[:-CHUNK] = audio_buffer[CHUNK:]
        audio_buffer[-CHUNK:] = new_frames
        global last_recorded_time
        last_recorded_time = time_info['current_time']
        global time_offset
        if not time_offset:
            time_offset = last_recorded_time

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
    Waits for the signal, copies the buffer, runs detection,
    and activates Twinkly lights on success.
    """
    logging.info('Predictor started')

    twinkly_control = None
    try:
        twinkly_control = xled.ControlInterface(TWINKLY_IP, TWINKLY_MAC)
        logging.info("Twinkly interface initialized.")
    except Exception as e:
        logging.error(f"Could not connect to Twinkly: {e}")

    while running:
        # Wait until the listener signals that a new chunk is ready
        if new_data_event.wait(timeout=1):
            logging.info("Received a signal")
            new_data_event.clear()  # Reset the event

            # Create a local copy of the buffer
            with buffer_lock:
                current_window = audio_buffer.copy()
                current_time = last_recorded_time - time_offset

            logging.info(f'Start detecting {current_time}s...')

            # Run detection on the copy (Slow operation)
            if detect_triggerword_audio(current_window):
                print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n", end="")

                if twinkly_control:
                    try:
                        twinkly_control.set_mode('movie')
                    except Exception as e:
                        logging.error(f"Could not activate lights: {e}")

                with buffer_lock:
                    audio_buffer.fill(0)
            else:
                print("-\n", end="")

            logging.info(f'Finish detecting {current_time}s')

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
