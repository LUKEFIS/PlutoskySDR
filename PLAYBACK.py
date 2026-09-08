import glob
import os
import numpy as np
import scipy.io.wavfile as wavfile

# Configuration
target_sample_rate = 16000  # Standard audio sample rate (Hz)

# Find the latest recorded key fob text file
list_of_files = glob.glob("key_fob_*.txt")
if not list_of_files:
    raise FileNotFoundError("No 'key_fob_*.txt' capture files found in the current directory.")

latest_file = max(list_of_files, key=os.path.getctime)
print(f"Loading capture file: {latest_file}")

# Load complex IQ data correctly handling string complex format and header comments
try:
    iq_samples = np.loadtxt(latest_file, dtype=complex, delimiter=",", comments="#")
except Exception as e:
    print(f"Standard load failed ({e}), parsing manually...")
    with open(latest_file, "r") as f:
        lines = f.readlines()
    iq_samples = np.array([complex(line.strip()) for line in lines if not line.startswith("#") and line.strip()])

print(f"Loaded {len(iq_samples)} raw IQ samples.")

# 1. Take the magnitude of the IQ data (Envelope detection)
magnitude_signal = np.abs(iq_samples)

# 2. Remove DC offset/bias to center the audio waveform
magnitude_signal = magnitude_signal - np.mean(magnitude_signal)

# 3. Direct mapping: Play the samples directly at 44,100 Hz 
# (~262,144 samples / 44,100 Hz = ~5.94 seconds of audio)
audio_signal = magnitude_signal

# 4. Normalize audio track and convert to 16-bit PCM integer range for WAV export
peak_val = np.max(np.abs(audio_signal))
if peak_val > 0:
    audio_signal = audio_signal / peak_val

audio_int16 = np.int16(audio_signal * 32767)

# 5. Save to WAV file
base_name = os.path.splitext(os.path.basename(latest_file))[0]
output_wav = f"{base_name}_audio.wav"

wavfile.write(output_wav, target_sample_rate, audio_int16)
print(f"Audio successfully saved to WAV: {output_wav} ({len(audio_int16) / target_sample_rate:.2f} seconds)")

# Optional: Try exporting to MP3 if pydub is installed
try:
    from pydub import AudioSegment
    output_mp3 = f"{base_name}_audio.mp3"
    sound = AudioSegment.from_wav(output_wav)
    sound.export(output_mp3, format="mp3")
    print(f"Audio successfully saved to MP3: {output_mp3}")
except ImportError:
    print("\nNote: To auto-convert to MP3, install pydub and ffmpeg (pip install pydub). WAV file is saved and ready.")