import librosa
import soundfile as sf

def trim_first_minute(input_path, output_path, duration_sec=60):
    # Load the audio
    y, sr = librosa.load(input_path, sr=None)  # Keep original sampling rate

    # Calculate max length in samples
    max_samples = int(duration_sec * sr)

    # Trim to first N seconds
    y_trimmed = y[:max_samples]

    # Save trimmed audio
    sf.write(output_path, y_trimmed, sr)
    print(f"Saved first {duration_sec} seconds to: {output_path}")


if __name__ == "__main__":
    input_audio = "test.wav"        # Replace with your file
    output_audio = "test_60s.wav"   # Output file
    trim_first_minute(input_audio, output_audio, duration_sec=60)
