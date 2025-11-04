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
        # --- Thresholds ---
        self.EYE_AR_THRESH = 0.25      # Eye Aspect Ratio threshold
        self.MOUTH_AR_THRESH = 0.6     # Mouth Aspect Ratio threshold
        self.HEAD_TILT_THRESH = 15     # Degrees for head tilt detection (e.g., 15 degrees)
        self.DROWSY_FRAMES_THRESHOLD = 5 # Frames for eye/mouth drowsiness
        self.HEAD_INVISIBLE_TIME_LIMIT = 5 # Seconds for head invisibility alert
        
        # --- Counters and Flags ---
        self.drowsy_score = 0
        self.alarm_on = False
        self.head_invisible_timer = time.time() # Timer for head invisibility

        # --- Alarm Initialization (Windows-specific) ---
        if platform.system() == "Windows":
            self.alarm_sound = "alarm.wav"
            if not os.path.exists(self.alarm_sound):
                # Simple beep as fallback
                try:
                    winsound.Beep(1000, 100)
                except:
                    pass
    
    # --- Aspect Ratio Functions (Unchanged) ---
    def eye_aspect_ratio(self, eye_points):
        A = distance.euclidean(eye_points[1], eye_points[5])
        B = distance.euclidean(eye_points[2], eye_points[4])
        C = distance.euclidean(eye_points[0], eye_points[3])
        ear = (A + B) / (2.0 * C)
        return ear
    
    def mouth_aspect_ratio(self, mouth_points):
        A = distance.euclidean(mouth_points[2], mouth_points[10])
        B = distance.euclidean(mouth_points[4], mouth_points[8])
        C = distance.euclidean(mouth_points[0], mouth_points[6])
        mar = (A + B) / (2.0 * C)
        return mar

    # --- New: Head Tilt Calculation (Simplified Pitch/Roll) ---
    def calculate_head_tilt(self, landmarks):
        """
        Calculates a simplified head tilt (roll angle) using eye and nose landmarks.
        Tilt is the rotation around the Z-axis (ear-to-ear).
        """
        # Landmark indices (using dlib 68-point model implicit in face_recognition):
        # Left Eye Corner: 36, Right Eye Corner: 45
        # Nose Tip: 30
        
        # Use the corners of the eyes
        left_eye_corner = landmarks['left_eye'][0]
        right_eye_corner = landmarks['right_eye'][3]
        
        # Calculate the angle of the line connecting the eye corners
        delta_x = right_eye_corner[0] - left_eye_corner[0]
        delta_y = right_eye_corner[1] - left_eye_corner[1]
        
        # Calculate roll angle in degrees
        angle = np.degrees(np.arctan2(delta_y, delta_x))
        
        return angle

    # --- New: Alarm Function (Platform-Agnostic with Winsound fallback) ---
    def play_alarm(self):
        """Play alarm sound in a separate thread using winsound on Windows."""
        if platform.system() == "Windows":
            try:
                # Play a more noticeable sound: 1000 Hz for 500ms, repeated
                for _ in range(2):
                    winsound.Beep(1000, 500)
                    time.sleep(0.1)
            except Exception as e:
                # Fails if sound is not available
                print(f"Error playing alarm: {e}")
        # Add logic for other OS here (e.g., use 'aplay' on Linux or 'os.system' for sound files)
    
    def process_frame(self, frame):
        # Convert BGR to RGB (dlib uses RGB)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Find all face locations and landmarks
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame)
        
        # Reset flags for each frame
        is_face_visible = False
        eye_closed = False
        mouth_open = False
        head_tilted = False
        tilt_angle = 0
        
        for face_landmarks in face_landmarks_list:
            is_face_visible = True
            
            # --- Eye/Mouth Check ---
            left_eye = face_landmarks['left_eye']
            right_eye = face_landmarks['right_eye']
            mouth = face_landmarks['bottom_lip']
            
            avg_ear = (self.eye_aspect_ratio(left_eye) + self.eye_aspect_ratio(right_eye)) / 2.0
            mar = self.mouth_aspect_ratio(mouth)
            
            if avg_ear < self.EYE_AR_THRESH:
                eye_closed = True
            if mar > self.MOUTH_AR_THRESH:
                mouth_open = True
                
            # --- Head Tilt Check ---
            tilt_angle = self.calculate_head_tilt(face_landmarks)
            if abs(tilt_angle) > self.HEAD_TILT_THRESH:
                head_tilted = True
            
            # Draw landmarks for visualization
            for point in left_eye + right_eye + mouth:
                cv2.circle(frame, point, 1, (0, 255, 0), -1)
        
        return is_face_visible, eye_closed, mouth_open, head_tilted, tilt_angle, frame
    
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
                
            frame = cv2.flip(frame, 1) # Flip horizontally for mirror effect
            
            # Process the frame
            is_face_visible, eye_closed, mouth_open, head_tilted, tilt_angle, processed_frame = self.process_frame(frame)
            
            is_drowsy_event = False
            
            # 1. --- Eye/Mouth/Tilt Score Update ---
            if eye_closed or mouth_open or head_tilted:
                self.drowsy_score += 1
                self.head_invisible_timer = time.time() # Reset invisibility timer if face is detected
            elif is_face_visible:
                # Only decrement if the face is visible and the driver is alert
                self.drowsy_score = max(0, self.drowsy_score - 1)
                self.head_invisible_timer = time.time() # Reset invisibility timer
            
            is_drowsy_score_trigger = self.drowsy_score >= self.DROWSY_FRAMES_THRESHOLD
            
            # 2. --- Head Invisibility Check ---
            time_invisible = time.time() - self.head_invisible_timer
            is_invisible_trigger = False
            if not is_face_visible and time_invisible >= self.HEAD_INVISIBLE_TIME_LIMIT:
                is_invisible_trigger = True
                self.drowsy_score = self.DROWSY_FRAMES_THRESHOLD # Max out score to ensure alert
            
            # 3. --- Final Drowsy Status ---
            is_drowsy_event = is_drowsy_score_trigger or is_invisible_trigger
            
            # Display Status and Score
            status = "NORMAL"
            color = (0, 255, 0) # Green
            
            if is_drowsy_event:
                status = "DROWSY!"
                color = (0, 0, 255) # Red
                
                if not self.alarm_on:
                    self.alarm_on = True
                    threading.Thread(target=self.play_alarm, daemon=True).start()
            else:
                self.alarm_on = False

            # --- Display Text on Frame ---
            cv2.putText(processed_frame, f"Status: {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            cv2.putText(processed_frame, f"Score: {self.drowsy_score}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(processed_frame, f"Tilt: {tilt_angle:.1f} deg", (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Head Invisibility Alert
            if is_invisible_trigger:
                cv2.putText(processed_frame, "HEAD ABSENT! 🚨", (250, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            elif not is_face_visible:
                 cv2.putText(processed_frame, f"Absent Timer: {time_invisible:.1f}s", (10, 150),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
            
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