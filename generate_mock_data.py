import numpy as np
import cv2
import scipy.io.wavfile as wavfile
import moviepy.editor as mpy
import os

def create_mock_video(filename="sample_review.mp4", duration=3):
    fps = 24
    width, height = 640, 480
    num_frames = duration * fps
    
    # Generate random noisy frames simulating "violent shaking" or a blurry machine
    print(f"Generating synthetic video: {filename}...")
    frames = []
    for i in range(num_frames):
        # Base background - gray
        frame = np.ones((height, width, 3), dtype=np.uint8) * 150
        # Add some random red noise or "warning lights"
        if i % 5 == 0:
            frame[:, :] = [0, 0, 255] # Red flash
        else:
            # Shake effect
            offset = np.random.randint(-20, 20)
            frame = np.roll(frame, offset, axis=0)
            
        cv2.putText(frame, "User Review: Blender", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        frames.append(frame[:, :, ::-1]) # Convert BGR to RGB for MoviePy
        
    print("Generating synthetic loud noise audio...")
    # Generate loud grating audio (high amplitude square wave + noise)
    sample_rate = 44100
    t = np.linspace(0, duration, duration * sample_rate, False)
    # 400 Hz square wave
    audio_signal = np.sign(np.sin(2 * np.pi * 400 * t)) * 0.8
    # Add harsh white noise
    noise = np.random.normal(0, 0.5, audio_signal.shape)
    audio_signal = np.clip(audio_signal + noise, -1.0, 1.0)
    
    # Save audio temporarily
    audio_path = "temp_audio.wav"
    wavfile.write(audio_path, sample_rate, np.int16(audio_signal * 32767))
    
    # Combine video and audio using MoviePy
    clip = mpy.ImageSequenceClip(frames, fps=fps)
    audio_clip = mpy.AudioFileClip(audio_path)
    final_clip = clip.set_audio(audio_clip)
    
    # Write to file
    final_clip.write_videofile(filename, codec="libx264", audio_codec="aac", fps=fps, preset="ultrafast", logger=None)
    
    # Clean up
    os.remove(audio_path)
    print("Mock video created successfully!")

if __name__ == "__main__":
    create_mock_video()
