# Real-time Driver Drowsiness Detection System

This project implements a real-time driver drowsiness detection system using OpenCV and the `face_recognition` library. The system monitors the driver's eyes and mouth to detect signs of drowsiness or yawning and triggers an alarm when necessary.

## Features

- Real-time face and facial landmark detection
- Eye Aspect Ratio (EAR) calculation for blink detection
- Mouth Aspect Ratio (MAR) calculation for yawn detection
- Configurable thresholds for sensitivity
- Visual and audible alerts when drowsiness is detected
- Smooth scoring system to reduce false positives

## Prerequisites

- Python 3.7 or higher
- Windows, macOS, or Linux
- Webcam

## Installation

1. **Clone the repository** (if applicable) or navigate to the project directory.

2. **Install the required packages** using pip:
   ```bash
   pip install -r requirements.txt
   ```

   **Note for Windows users:** You might need to install CMake and Visual Studio Build Tools if you encounter issues with dlib installation.

## Usage

1. Run the drowsiness detection system:
   ```bash
   python drowsiness_detector.py
   ```

2. The system will access your default webcam and start monitoring for signs of drowsiness.

3. To exit the application, press 'q' in the video window.

## How It Works

1. The system captures video from your webcam and detects faces in real-time.
2. For each detected face, it identifies facial landmarks (eyes and mouth).
3. It calculates the Eye Aspect Ratio (EAR) to detect eye closure and the Mouth Aspect Ratio (MAR) to detect yawning.
4. A drowsiness score is maintained based on consecutive frames showing signs of drowsiness.
5. When the score exceeds a threshold, an alarm is triggered.

## Customization

You can adjust the following parameters in the `DrowsinessDetector` class:

- `EYE_AR_THRESH`: Lower values make eye closure detection more sensitive (default: 0.25)
- `MOUTH_AR_THRESH`: Higher values make yawn detection more sensitive (default: 0.6)
- `DROWSY_FRAMES_THRESHOLD`: Number of consecutive drowsy frames required to trigger an alert (default: 5)

## Adding a Custom Alarm Sound

1. Place your alarm sound file (e.g., `alarm.wav`) in the same directory as the script.
2. The system will automatically use this file for alerts.
3. If no custom sound is found, it will use a simple beep sound.

## Troubleshooting

- If you encounter issues with the webcam, ensure no other application is using it.
- For performance issues, try reducing the frame size in the code (look for `cap.set(3, 800)` and `cap.set(4, 600)`).
- On Windows, if you get dlib installation errors, try installing the pre-built wheel:
  ```bash
  pip install https://github.com/jloh02/dlib-wheels/raw/master/dlib-19.22.99-cp39-cp39-win_amd64.whl
  ```
  (Adjust the Python version in the filename as needed)

## License

This project is for educational purposes. Feel free to use and modify it as needed.

## Acknowledgments

- Uses the `face_recognition` library by Adam Geitgey
- Inspired by various computer vision and drowsiness detection tutorials
