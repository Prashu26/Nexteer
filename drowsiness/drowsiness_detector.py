import cv2
import numpy as np
import os
import warnings
import face_recognition
from scipy.spatial import distance
import time
import threading
import platform
import winsound

# Suppress warnings
warnings.filterwarnings("ignore")

class DrowsinessDetector:
    def __init__(self):
        # Initialize thresholds
        self.EYE_AR_THRESH = 0.25  # Eye Aspect Ratio threshold
        self.MOUTH_AR_THRESH = 0.6  # Mouth Aspect Ratio threshold
        self.DROWSY_FRAMES_THRESHOLD = 5  # Number of consecutive frames to trigger alert
        
        # Initialize counters and flags
        self.eye_closed_frames = 0
        self.mouth_open_frames = 0
        self.drowsy_score = 0
        self.alarm_on = False
        
        # Load alarm sound (using a simple beep as fallback)
        self.alarm_sound = "alarm.wav"
        if not os.path.exists(self.alarm_sound):
            # Create a simple beep sound if alarm.wav doesn't exist
            import winsound
            duration = 1000  # milliseconds
            freq = 1000  # Hz
            winsound.Beep(freq, duration)
    
    def eye_aspect_ratio(self, eye_points):
        # Calculate vertical distances
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        # Calculate horizontal distance
        C = distance.euclidean(eye_points[0], eye_points[3])
        # Calculate EAR
        ear = (A + B) / (2.0 * C)
        return ear
    
    def mouth_aspect_ratio(self, mouth_points):
        # Calculate vertical distances
        A = distance.euclidean(mouth_points[2], mouth_points[10])
        B = distance.euclidean(mouth_points[4], mouth_points[8])
        # Calculate horizontal distance
        C = distance.euclidean(mouth_points[0], mouth_points[6])
        # Calculate MAR
        mar = (A + B) / (2.0 * C)
        return mar
    
    def play_alarm(self):
        """Play alarm sound in a separate thread"""
        try:
            # Play a beep sound (1000 Hz for 1 second)
            winsound.Beep(1000, 1000)
        except Exception as e:
            print(f"Error playing alarm: {e}")
    
    def process_frame(self, frame):
        # Convert BGR to RGB (dlib uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Find all face locations and landmarks
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame)
        
        # Reset flags for each frame
        eye_closed = False
        mouth_open = False
        
        for face_landmarks in face_landmarks_list:
            # Extract eye and mouth landmarks
            left_eye = face_landmarks['left_eye']
            right_eye = face_landmarks['right_eye']
            mouth = face_landmarks['bottom_lip']
            
            # Calculate eye aspect ratio for both eyes
            left_ear = self.eye_aspect_ratio(left_eye)
            right_ear = self.eye_aspect_ratio(right_eye)
            avg_ear = (left_ear + right_ear) / 2.0
            
            # Calculate mouth aspect ratio
            mar = self.mouth_aspect_ratio(mouth)
            
            # Check for eye closure
            if avg_ear < self.EYE_AR_THRESH:
                eye_closed = True
            
            # Check for yawning
            if mar > self.MOUTH_AR_THRESH:
                mouth_open = True
            
            # Draw landmarks for visualization
            for point in left_eye + right_eye + mouth:
                cv2.circle(frame, point, 1, (0, 255, 0), -1)
        
        return eye_closed, mouth_open, frame
    
    def run(self):
        # Initialize video capture (0 for default webcam)
        cap = cv2.VideoCapture(0)
        
        # Set resolution (optional)
        cap.set(3, 800)  # Width
        cap.set(4, 600)  # Height
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
                
            # Flip the frame horizontally for a mirror effect
            frame = cv2.flip(frame, 1)
            
            # Process the frame
            eye_closed, mouth_open, processed_frame = self.process_frame(frame)
            
            # Update drowsiness score
            if eye_closed or mouth_open:
                self.drowsy_score += 1
            else:
                self.drowsy_score = max(0, self.drowsy_score - 1)
            
            # Check if drowsy
            is_drowsy = self.drowsy_score >= self.DROWSY_FRAMES_THRESHOLD
            
            # Display status
            status = "NORMAL"
            color = (0, 255, 0)  # Green
            
            if is_drowsy:
                status = "DROWSY!"
                color = (0, 0, 255)  # Red
                
                # Trigger alarm if not already on
                if not self.alarm_on:
                    self.alarm_on = True
                    # Start alarm in a separate thread
                    threading.Thread(target=self.play_alarm, daemon=True).start()
            else:
                self.alarm_on = False
            
            # Display status on frame
            cv2.putText(processed_frame, f"Status: {status}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(processed_frame, f"Score: {self.drowsy_score}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display the resulting frame
            cv2.imshow('Drowsiness Detection', processed_frame)
            
            # Break the loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()
