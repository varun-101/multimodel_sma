import os
import cv2
import numpy as np
import librosa
import torch
import warnings
from moviepy.editor import VideoFileClip
from transformers import pipeline, CLIPProcessor, CLIPModel, WhisperProcessor, WhisperForConditionalGeneration
import generate_mock_data

warnings.filterwarnings('ignore')

# Set device to CPU or GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

class MultimodalAnalyzer:
    def __init__(self):
        print("Loading Text Model...")
        self.text_pipeline = pipeline("sentiment-analysis")
        
        print("Loading Image/Video Model (CLIP)...")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        print("Loading Audio Model (Whisper)...")
        self.whisper_processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
        self.whisper_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny").to(device)
        
    def analyze_text(self, text):
        print("\n--- Analyzing Text ---")
        result = self.text_pipeline(text)[0]
        print(f"Text Input: '{text}'")
        print(f"Text Sentiment: {result['label']} (Score: {result['score']:.4f})")
        return result
        
    def analyze_video_frames(self, video_path):
        print("\n--- Analyzing Video Frames ---")
        # Extract 5 evenly spaced frames from video
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frame_indices = np.linspace(0, total_frames - 1, 5, dtype=int)
        frames = []
        
        # Create output directory for saved frames
        frames_dir = "extracted_frames"
        os.makedirs(frames_dir, exist_ok=True)
        
        for i, idx in enumerate(frame_indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                # Save the frame as PNG (BGR format for OpenCV imwrite)
                frame_path = os.path.join(frames_dir, f"frame_{i+1}.png")
                cv2.imwrite(frame_path, frame)
                print(f"Saved: {frame_path}")
                # Convert BGR to RGB for CLIP
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        cap.release()
        
        if not frames:
            print("No frames extracted.")
            return None
            
        # Analyze frames using CLIP
        # Zero-shot classification with generic, broadly applicable labels
        labels = [
            "a product demonstration or unboxing",
            "a screen recording or software demo",
            "text or graphics overlay",
            "an outdoor or natural scene",
            "a person talking to camera"
        ]
        inputs = self.clip_processor(text=labels, images=frames, return_tensors="pt", padding=True).to(device)
        
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            
        logits_per_image = outputs.logits_per_image # this is the image-text similarity score
        probs = logits_per_image.softmax(dim=1).cpu().numpy()
        
        avg_probs = np.mean(probs, axis=0)
        best_label_idx = np.argmax(avg_probs)
        best_label = labels[best_label_idx]
        
        print(f"Analyzed {len(frames)} frames.")
        print("Frame Classification Probabilities (Averaged):")
        for label, prob in zip(labels, avg_probs):
            print(f"  - {label}: {prob:.4f}")
            
        print(f"Visual Insight: The video mostly shows '{best_label}'")
        
        return {
            "best_label": best_label,
            "labels": labels,
            "probs": avg_probs.tolist(),
            "embeddings": outputs.image_embeds.mean(dim=0).cpu().numpy() # Average embedding
        }
        
    def analyze_audio(self, video_path):
        print("\n--- Analyzing Audio ---")
        # Extract audio using moviepy
        clip = VideoFileClip(video_path)
        audio_path = "temp_audio_extract.wav"
        if clip.audio is None:
            print("No audio found in video.")
            return None
            
        clip.audio.write_audiofile(audio_path, logger=None)
        
        # Load audio using librosa to extract acoustic features
        y, sr = librosa.load(audio_path, sr=16000)
        
        # 1. Acoustic Features: Spectral Centroid and RMS Energy to detect loud/harsh noise
        rms = librosa.feature.rms(y=y)
        avg_rms = np.mean(rms)
        is_loud_noise = avg_rms > 0.1  # threshold for loud/harsh sound
        
        print(f"Acoustic Insight: Average RMS Energy = {avg_rms:.4f}")
        if is_loud_noise:
            print(" -> Detected unusually loud or harsh background noise.")
        else:
            print(" -> Audio level is normal.")
            
        # 2. Whisper Transcription
        input_features = self.whisper_processor(y, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            predicted_ids = self.whisper_model.generate(input_features)
        transcription = self.whisper_processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        
        print(f"Audio Transcription (Whisper): '{transcription.strip()}'")
        
        os.remove(audio_path)
        return {
            "avg_rms": avg_rms,
            "is_loud_noise": is_loud_noise,
            "transcription": transcription.strip()
        }

    def multimodal_fusion(self, text_features, visual_features, audio_features):
        print("\n=== Multimodal Late Fusion & Insights ===")
        # Feature Concatenation (Late Fusion Demo)
        text_num = 1.0 if text_features['label'] == 'POSITIVE' else 0.0
        
        # Audio feature: noise level (normalized proxy 0 to 1)
        audio_num = 1.0 if audio_features['is_loud_noise'] else 0.0
        
        # Visual feature: top label and its confidence
        visual_top_prob = max(visual_features['probs'])
        
        # Run sentiment analysis on the Whisper transcription for cross-modal comparison
        transcription = audio_features['transcription']
        if transcription:
            transcript_sentiment = self.text_pipeline(transcription[:512])[0]
            transcript_label = transcript_sentiment['label']
            transcript_score = transcript_sentiment['score']
        else:
            transcript_label = "UNKNOWN"
            transcript_score = 0.0
        
        combined_vector = np.array([text_num, audio_num, visual_top_prob, 
                                     1.0 if transcript_label == 'POSITIVE' else 0.0])
        print(f"Concatenated Feature Vector [Text Score, Is Loud, Visual Top Prob, Transcript Sentiment]: {combined_vector}")
        
        # Cross-modal contradiction detection
        text_positive = text_num == 1.0
        transcript_negative = transcript_label == 'NEGATIVE'
        
        if text_positive and transcript_negative:
            overall_sentiment = "MIXED (Text caption is positive, but spoken audio reveals negative sentiment)"
        elif text_positive and audio_num == 1.0:
            overall_sentiment = "MIXED (Text is positive, but audio detects loud/harsh noise)"
        elif not text_positive and transcript_label == 'POSITIVE':
            overall_sentiment = "MIXED (Text caption is negative, but spoken audio is positive)"
        elif text_positive:
            overall_sentiment = "POSITIVE (Confirmed across modalities)"
        else:
            overall_sentiment = "NEGATIVE (Confirmed across modalities)"
            
        print(f"Transcript Sentiment: {transcript_label} (Score: {transcript_score:.4f})")
        print(f"Final Multimodal Sentiment: {overall_sentiment}\n")
        
        print("====== 3 MULTIMODAL INSIGHTS GENERATED ======")
        print(f"Insight 1 (Cross-modal Sentiment): The text caption has {text_features['label']} sentiment (Score: {text_features['score']:.4f}), while the spoken audio transcription has {transcript_label} sentiment (Score: {transcript_score:.4f}).")
        print(f"Insight 2 (Visual Content): CLIP classified the video as '{visual_features['best_label']}' (confidence: {visual_top_prob:.4f}), with acoustic energy RMS: {audio_features['avg_rms']:.4f}.")
        print(f"Insight 3 (Spoken Context): Whisper transcribed: \"{transcription[:120]}...\" — providing rich context beyond the short text caption.")
        print("=============================================\n")
        
        print("=== Example: Multimodal vs Text-Only ===")
        print(f"Text-Only Analysis Result    : {text_features['label']} — Action based strictly on text caption.")
        print(f"Multimodal Analysis Result   : {overall_sentiment}")
        print("Value Add: By fusing acoustic energy from librosa, spoken transcript sentiment from Whisper, and visual classification from CLIP, the system can detect sentiment contradictions that a text-only model completely misses.")


if __name__ == "__main__":
    video_path = "videoplayback.mp4"
    text_review = "DLSS 5 is going to make the games look fake"
    
    if not os.path.exists(video_path):
        generate_mock_data.create_mock_video(video_path)
        
    analyzer = MultimodalAnalyzer()
    
    text_results = analyzer.analyze_text(text_review)
    visual_results = analyzer.analyze_video_frames(video_path)
    audio_results = analyzer.analyze_audio(video_path)
    
    analyzer.multimodal_fusion(text_results, visual_results, audio_results)
