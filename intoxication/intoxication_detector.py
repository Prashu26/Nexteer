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
import collections

warnings.filterwarnings("ignore")

class DriverStateDetector:
    def __init__(self):
        # --- Drowsiness/Intoxication/Alert Thresholds ---
        self.EYE_AR_THRESH = 0.23        
        self.MOUTH_AR_THRESH = 0.65      
        self.HEAD_TILT_THRESH = 20.0     
        self.HEAD_MOVEMENT_VELOCITY_THRESH = 15.0 # Pixels/frame for ERRATIC movement
        self.HEAD_MOVEMENT_SENSITIVITY = 10    
        
        # **NEW: Asymmetry Threshold**
        self.ASYMMETRY_RATIO_THRESH = 0.15 # Max allowable difference between left/right facial feature sizes

        # **MODIFIED: Redness Threshold**
        # Score = 1 - (EAR / MAX_OPEN_EAR). A value > 0.6 means the eye is relatively closed or fatigued.
        self.REDNESS_SCORE_THRESHOLD = 0.6 
        
        # --- Scoring/Frame Thresholds ---
        self.FATIGUE_FRAMES_THRESHOLD = 15   
        self.ERRATIC_FRAMES_THRESHOLD = 5    
        self.HEAD_INVISIBLE_TIME_LIMIT = 3.0 
        
        # --- Counters and Flags ---
        self.fatigue_score = 0               
        self.erratic_score = 0               
        self.alarm_on = False
        self.head_invisible_timer = time.time()
        self.head_position_history = collections.deque(maxlen=self.HEAD_MOVEMENT_SENSITIVITY)
        
        # --- Alarm Initialization (Windows-specific) ---
        if platform.system() == "Windows":
            self.alarm_sound = "alarm.wav"
            if not os.path.exists(self.alarm_sound):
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

    # --- Head Tilt Calculation (Unchanged) ---
    def calculate_head_tilt(self, landmarks):
        left_eye_corner = landmarks['left_eye'][0]
        right_eye_corner = landmarks['right_eye'][3]
        delta_x = right_eye_corner[0] - left_eye_corner[0]
        delta_y = right_eye_corner[1] - left_eye_corner[1]
        angle = np.degrees(np.arctan2(delta_y, delta_x))
        return angle

    # --- Head Movement Velocity (Renamed variable in run to emphasize "Erratic") ---
    def calculate_head_velocity(self, current_nose_tip):
        self.head_position_history.append(current_nose_tip)
        
        if len(self.head_position_history) < self.HEAD_MOVEMENT_SENSITIVITY:
            return 0.0
        
        history_array = np.array(self.head_position_history)
        avg_pos = np.mean(history_array, axis=0)
        
        # This displacement check is the definition of ERRATIC MOVEMENT
        max_displacement = distance.euclidean(current_nose_tip, avg_pos)
        
        return max_displacement

    # **NEW: Facial Asymmetry Check**
    def calculate_asymmetry(self, landmarks):
        """
        Calculates asymmetry based on the ratio of vertical size (height) of the left vs right eyes.
        A ratio far from 1.0 suggests an asymmetric facial expression or position.
        """
        # Vertical distance for left eye
        left_eye_height = (distance.euclidean(landmarks['left_eye'][1], landmarks['left_eye'][5]) + 
                           distance.euclidean(landmarks['left_eye'][2], landmarks['left_eye'][4])) / 2.0
        
        # Vertical distance for right eye
        right_eye_height = (distance.euclidean(landmarks['right_eye'][1], landmarks['right_eye'][5]) + 
                            distance.euclidean(landmarks['right_eye'][2], landmarks['right_eye'][4])) / 2.0
        
        # Calculate the ratio and the deviation from perfect symmetry (1.0)
        # Avoid division by zero
        if right_eye_height == 0:
             return 1.0 # Max asymmetry if one eye is completely closed
             
        symmetry_ratio = left_eye_height / right_eye_height
        
        # Calculate absolute difference from ideal symmetry (ratio=1.0)
        asymmetry_deviation = abs(symmetry_ratio - 1.0)
        
        return asymmetry_deviation

    # **MODIFIED: Simulated Eye Redness Check (Removed 'Simulate' from name)**
    def eye_redness_score(self, avg_ear):
        """
        Score based on relative eye closure severity. Lower EAR implies higher score (more fatigue/redness).
        """
        MAX_OPEN_EAR = 0.40 # Max EAR for a typical open eye
        # Score increases as EAR decreases, normalized by MAX_OPEN_EAR
        redness_score = 1.0 - np.clip(avg_ear / MAX_OPEN_EAR, 0.0, 1.0)
        
        return redness_score

    # --- Alarm Function (Unchanged) ---
    def play_alarm(self):
        if platform.system() == "Windows":
            try:
                for _ in range(2):
                    winsound.Beep(1000, 500)
                    time.sleep(0.1)
            except Exception as e:
                print(f"Error playing alarm: {e}")

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame)

        # Reset state flags
        is_face_visible = False
        eye_closed = False
        mouth_open = False
        head_tilted = False
        head_moving_erratically = False # Kept the clear name
        facial_asymmetric = False # New flag
        
        # Reset metric values
        avg_ear = 1.0
        mar = 0.0
        tilt_angle = 0.0
        movement_velocity = 0.0
        redness_score = 0.0
        asymmetry_deviation = 0.0

        for face_landmarks in face_landmarks_list:
            is_face_visible = True

            # --- Drowsiness/Fatigue Metrics ---
            left_eye = face_landmarks['left_eye']
            right_eye = face_landmarks['right_eye']
            mouth = face_landmarks['bottom_lip']
            
            avg_ear = (self.eye_aspect_ratio(left_eye) + self.eye_aspect_ratio(right_eye)) / 2.0
            mar = self.mouth_aspect_ratio(mouth)
            
            if avg_ear < self.EYE_AR_THRESH:
                eye_closed = True
            if mar > self.MOUTH_AR_THRESH:
                mouth_open = True
                
            redness_score = self.eye_redness_score(avg_ear)
            
            # --- Intoxication/Erratic Metrics ---
            tilt_angle = self.calculate_head_tilt(face_landmarks)
            if abs(tilt_angle) > self.HEAD_TILT_THRESH:
                head_tilted = True
            
            # Erratic Movement Velocity
            if 'nose_bridge' in face_landmarks and len(face_landmarks['nose_bridge']) > 3:
                 nose_tip = face_landmarks['nose_bridge'][3]
            else:
                 nose_tip = face_landmarks['chin'][8]

            movement_velocity = self.calculate_head_velocity(nose_tip)
            if movement_velocity > self.HEAD_MOVEMENT_VELOCITY_THRESH:
                head_moving_erratically = True

            # Facial Asymmetry Check
            asymmetry_deviation = self.calculate_asymmetry(face_landmarks)
            if asymmetry_deviation > self.ASYMMETRY_RATIO_THRESH:
                facial_asymmetric = True

            # Draw landmarks for visualization
            for point in left_eye + right_eye + mouth:
                cv2.circle(frame, point, 1, (0, 255, 0), -1)

        return is_face_visible, eye_closed, mouth_open, head_tilted, head_moving_erratically, facial_asymmetric, \
               avg_ear, mar, tilt_angle, movement_velocity, redness_score, asymmetry_deviation, frame

    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(3, 800)
        cap.set(4, 600)

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break

            frame = cv2.flip(frame, 1)

            (is_face_visible, eye_closed, mouth_open, head_tilted, head_moving_erratically, facial_asymmetric, 
             avg_ear, mar, tilt_angle, movement_velocity, redness_score, asymmetry_deviation, processed_frame) = self.process_frame(frame)

            # --- Score Updates ---
            if is_face_visible:
                # Fatigue Score (Drowsiness/Simple Fatigue)
                if eye_closed or mouth_open or redness_score > self.REDNESS_SCORE_THRESHOLD:
                    self.fatigue_score += 1
                else:
                    self.fatigue_score = max(0, self.fatigue_score - 1)
                
                # Erratic Score (Intoxication/Severe Impairment)
                if head_tilted or head_moving_erratically or facial_asymmetric:
                    self.erratic_score += 2  # Heavier penalty for impairment signs
                else:
                    self.erratic_score = max(0, self.erratic_score - 1)
                
                self.head_invisible_timer = time.time()
            else:
                pass

            # --- Check for Alerts ---
            is_drowsy_alert = self.fatigue_score >= self.FATIGUE_FRAMES_THRESHOLD
            is_erratic_alert = self.erratic_score >= self.ERRATIC_FRAMES_THRESHOLD
            
            # Head Invisibility Check
            time_invisible = time.time() - self.head_invisible_timer
            is_invisible_trigger = False
            if not is_face_visible and time_invisible >= self.HEAD_INVISIBLE_TIME_LIMIT:
                is_invisible_trigger = True
                is_drowsy_alert = True
                is_erratic_alert = True 
                
            is_critical_event = is_drowsy_alert or is_erratic_alert or is_invisible_trigger

            # --- Display Status and Alarm Logic ---
            status = "NORMAL"
            color = (0, 255, 0)
            
            if is_erratic_alert:
                status = "🚨 CRITICAL IMPAIRMENT"
                color = (0, 0, 255) # Red
            elif is_drowsy_alert:
                status = "⚠️ DROWSINESS ALERT"
                color = (0, 165, 255) # Orange

            if is_critical_event:
                if not self.alarm_on:
                    self.alarm_on = True
                    threading.Thread(target=self.play_alarm, daemon=True).start()
            else:
                self.alarm_on = False

            # --- Display Text on Frame ---
            cv2.putText(processed_frame, f"STATUS: {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(processed_frame, f"Fatigue Score: {self.fatigue_score}/{self.FATIGUE_FRAMES_THRESHOLD}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            cv2.putText(processed_frame, f"Erratic Score: {self.erratic_score}/{self.ERRATIC_FRAMES_THRESHOLD}", (10, 95),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            
            # Line 1: Drowsiness/Fatigue Metrics
            cv2.putText(processed_frame, f"EAR: {avg_ear:.2f} | Redness (Sim): {redness_score:.2f}", (10, 120),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                        
            # Line 2: Impairment/Erratic Metrics
            cv2.putText(processed_frame, f"Tilt: {tilt_angle:.1f} | Velocity: {movement_velocity:.1f}", (10, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 1)
            
            # Line 3: New Asymmetry Metric
            cv2.putText(processed_frame, f"Asymmetry: {asymmetry_deviation:.2f}", (10, 170),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

            if is_invisible_trigger:
                cv2.putText(processed_frame, "HEAD ABSENT! IMMEDIATE ATTENTION!", (100, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            elif not is_face_visible:
                 cv2.putText(processed_frame, f"Absent Timer: {time_invisible:.1f}s", (10, 195),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)

            cv2.imshow('Driver State Detector', processed_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = DriverStateDetector()
    detector.run()