import numpy as np
from scipy.io import wavfile
import os

class AudioDetector:
    def __init__(self, target_min_freq=10, target_max_freq=50):
        # Elephants rumble between 10Hz and 50Hz
        self.min_freq = target_min_freq
        self.max_freq = target_max_freq
        print(f"Audio Detector initialized. Listening for frequencies between {self.min_freq}Hz and {self.max_freq}Hz.")

    def analyze_audio(self, filepath):
        try:
            # Read the audio file
            sample_rate, data = wavfile.read(filepath)
            
            # If stereo, convert to mono by averaging the two channels
            if len(data.shape) > 1:
                data = data.mean(axis=1)

            # Perform a Fast Fourier Transform (FFT)
            # This turns raw audio waves into a graph of frequencies
            fft_data = np.fft.fft(data)
            frequencies = np.fft.fftfreq(len(fft_data), 1 / sample_rate)

            # Look only at the positive frequencies
            positive_freqs = frequencies[:len(frequencies)//2]
            positive_amplitudes = np.abs(fft_data)[:len(fft_data)//2]

            # Find the frequency that is the loudest (Peak Frequency)
            peak_freq_index = np.argmax(positive_amplitudes)
            peak_frequency = positive_freqs[peak_freq_index]

            print(f" -> Analyzed '{filepath}': Peak Loudness is at {int(peak_frequency)} Hz")

            # Check if this loud frequency is an elephant rumble!
            if self.min_freq <= peak_frequency <= self.max_freq:
                print(" -> [ALERT] ELEPHANT RUMBLE DETECTED! Waking up camera...\n")
                return True
            else:
                print(" -> [SAFE] Background noise (Not an elephant).\n")
                return False

        except Exception as e:
            print(f"Error reading audio file: {e}")
            return False

# --- TESTING THE AUDIO DETECTOR ---
def create_test_files():
    """Generates fake audio files so we can test the math without downloading anything."""
    sample_rate = 44100 # Standard audio CD sample rate
    duration = 2 # seconds
    t = np.linspace(0, duration, int(sample_rate * duration), endpoint=False)
    
    # 1. Create a 25 Hz wave (Simulated Elephant Rumble)
    rumble_wave = 10000 * np.sin(2 * np.pi * 25 * t)
    wavfile.write("data/simulated_rumble.wav", sample_rate, rumble_wave.astype(np.int16))
    
    # 2. Create a 1500 Hz wave (Simulated Bird Chirp / Background Noise)
    bird_wave = 10000 * np.sin(2 * np.pi * 1500 * t)
    wavfile.write("data/simulated_bird.wav", sample_rate, bird_wave.astype(np.int16))
    
    print("Created test audio files in the 'data/' folder.\n")

if __name__ == "__main__":
    # 1. Generate our test data
    create_test_files()
    
    # 2. Boot up our detector
    detector = AudioDetector()
    
    # 3. Test 1: The Bird Chirp
    print("Testing File 1: simulated_bird.wav")
    detector.analyze_audio("data/simulated_bird.wav")
    
    # 4. Test 2: The Elephant Rumble
    print("Testing File 2: simulated_rumble.wav")
    detector.analyze_audio("data/simulated_rumble.wav")