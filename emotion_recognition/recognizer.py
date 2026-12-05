from transformers import Wav2Vec2ForSequenceClassification, Wav2Vec2Processor
import torch
import librosa
import numpy as np
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / 'trained_model'

class EmotionRecognizer:
    def __init__(self):
        # Load the saved model and processor
        self.model = Wav2Vec2ForSequenceClassification.from_pretrained(MODEL_DIR)
        self.processor = Wav2Vec2Processor.from_pretrained(MODEL_DIR)

        # Set the model to evaluation mode
        self.model.eval()

        # Use CPU by default to avoid CUDA issues
        self.device = torch.device('cpu')
        self.model.to(self.device)

    def predict_emotion(self, audio_np):
        """
        Predict emotion from numpy array of audio data
        
        Args:
            audio_np: Numpy array of audio data (already at 16kHz sample rate)
        Returns:
            predicted_label: String containing the predicted emotion
        """
        try:
            # Preprocess the audio
            inputs = self.processor(
                audio_np, 
                sampling_rate=16000, 
                return_tensors='pt', 
                padding=True, 
                truncation=True,
                max_length=32000
            )

            # Get the input values
            input_values = inputs.input_values.squeeze().to(self.device)

            # Perform inference
            with torch.no_grad():
                outputs = self.model(input_values.unsqueeze(0))
                logits = outputs.logits

            # Get predicted class
            predicted_class = logits.argmax(dim=-1).item()

            # Map predicted class to label
            inverse_label_map = {
                0: 'disgust', 1: 'anger', 2: 'sad', 3: 'happy',
                4: 'surprise', 5: 'fear', 6: 'neutral'
            }
            return inverse_label_map[predicted_class]
        except Exception as e:
            print(f"Emotion prediction error: {e}")
            return 'neutral'  # Return neutral as fallback

    def predict_from_file(self, emotion_audio_path):
        """
        Predict emotion from an audio file path (kept for backwards compatibility)
        """
        try:
            # Load the audio file
            speech, _ = librosa.load(emotion_audio_path, sr=16000)
            return self.predict_emotion(speech)
        except Exception as e:
            print(f"Error loading audio file: {e}")
            return 'neutral'

def predict_audio(audio_path):
    return EmotionRecognizer().predict_from_file(audio_path)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python emotion_recognition/recognizer.py <path/to/audio.wav>")
    print(f"Predicted Emotion: {predict_audio(sys.argv[1])}")
