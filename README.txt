This project aims to detect the trigger phrase "One, two, three! Light the Christmas tree!"
 in Russian (primarily) and in English, and then send a signal to "Twinkly" Christmas lights
 to wake it up.

The metrics achieved:

1. for the model catching the the Russian phrase only
- accuracy: 0.9919
- precision: 0.9156
- recall: 0.9025

2. for the model catching both the Russian and English phrases
- accuracy: 0.9881
- precision: 0.8837
- recall: 0.8823

Audio data: self-recordings + Text-to-Speech, overlaying on 10-sec backgrounds.
Labels: vectors of zeros and ones set directly after triggers (50 consecutive ones each time).
Model: spectrograms -> Conv1D -> GRU -> classification
Loss: binary focal crossentropy loss with alpha=0.95, gamma=5
Threshold for the metrics: ~0.47

For the work in real time multithreading is used
 to separate audio stream control and model calculations.
