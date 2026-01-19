import logging

from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Activation, Dropout, Input
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.layers import TimeDistributed, Reshape
from tensorflow.keras.layers import GRU, Conv1D
from tensorflow.keras import losses
from scipy.io import wavfile
import matplotlib.pyplot as plt
from pydub import AudioSegment
import numpy as np
import matplotlib.mlab as mlab


def spectrogram(audio_data):
    nfft = 200 # Length of each window segment
    fs = 8000 # Sampling frequencies
    noverlap = 120 # Overlap between windows
    nchannels = audio_data.ndim
    if nchannels == 1:
        pxx, freqs, bins = mlab.specgram(audio_data, nfft, fs, noverlap = noverlap)
    elif nchannels == 2:
        pxx, freqs, bins = mlab.specgram(audio_data[:,0], nfft, fs, noverlap = noverlap)
    return pxx


def graph_spectrogram(wav_file):
    rate, data = wavfile.read(wav_file)
    return spectrogram(data)


def get_base_model(input_shape = (5511, 101)):
    """
    Function creating the model's graph in Keras.

    Argument:
    input_shape -- shape of the model's input data (using Keras conventions)

    Returns:
    model -- Keras model instance
    """

    X_input = Input(shape = input_shape)
    X = Conv1D(filters=196,kernel_size=15,strides=4)(X_input)
    X = BatchNormalization()(X)
    X = Activation("relu")(X)
    X = Dropout(rate=0.8)(X)
    X = GRU(units=128, return_sequences = True)(X)
    X = Dropout(rate=0.8)(X)
    X = BatchNormalization()(X)
    X = GRU(units=128, return_sequences = True)(X)
    X = Dropout(rate=0.8)(X)
    X = BatchNormalization()(X)
    X = Dropout(rate=0.8)(X)
    X = TimeDistributed(Dense(1, activation = "sigmoid"))(X)

    model = Model(inputs = X_input, outputs = X)

    return model


def get_model(Tx=5511, n_freq=101):
    model = get_base_model(input_shape = (Tx, n_freq))
    # model.load_weights('model_22000_new.weights.h5')
    model.load_weights('model_22000_final.weights.h5')
    # model.load_weights('model_23000_ru_en.weights.h5')
    model.compile(loss=losses.binary_crossentropy,)
    return model


_MODEL = get_model()


# Used to standardize volume of audio clip
def match_target_amplitude(sound, target_dBFS):
    change_in_dBFS = target_dBFS - sound.dBFS
    return sound.apply_gain(change_in_dBFS)


def detect_triggerword_audio(audio_clip_arr):
    audio_clip_arr = correct_amplitude(audio_clip_arr)
    x = spectrogram(audio_clip_arr)
    x = x.swapaxes(0,1)
    x = np.expand_dims(x, axis=0)
    predictions = _MODEL.predict(x)

    Ty = predictions.shape[1]
    consecutive_timesteps = 0
    i = 0
    # Loop over the output steps in the y
    while i < Ty:
        consecutive_timesteps += 1
        if consecutive_timesteps > 45:
            logging.info("!!!!!!!!!!!!!!!!!!!!!!!!!")
            return True
        # if amplitude is smaller than the threshold,
        # reset the consecutive_timesteps counter
        if predictions[0, i, 0] < 0.47:
            consecutive_timesteps = 0
        i += 1
    logging.info("--------------")
    return False


def correct_amplitude(audio_clip):
    segment = AudioSegment(
        audio_clip.tobytes(),
        sample_width=2,
        frame_rate=44100,  # TODO: sync the constant with audio_stream_control.py
        channels=1)
    segment = match_target_amplitude(segment, -20.0)
    return np.frombuffer(segment.raw_data, dtype=np.int16)

