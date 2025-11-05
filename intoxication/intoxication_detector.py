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
from collections import deque # Used for tracking historical head positions

warnings.filterwarnings("ignore")

class DrowsinessDetector:
    def __init__(self):
        
        # --- Drowsiness/Fatigue Thresholds ---
        self.EYE_AR_THRESH = 0.25     
        self.MOUTH_AR_THRESH = 0.6    
        self.HEAD_TILT_THRESH = 15.0  # Degrees for head tilt detection
        # CHANGED: DROWSY_FRAMES_THRESHOLD is now 15
        self.DROWSY_FRAMES_THRESHOLD = 15 # Frames for eye/mouth drowsiness
        self.HEAD_INVISIBLE_TIME_LIMIT = 5 # Seconds for head invisibility alert

        # --- Intoxication/Erratic Thresholds (Kept for metric tracking) ---
        self.ASYMMETRY_THRESH = 0.15  # Ratio threshold for facial asymmetry
        self.ERRATIC_MOVEMENT_THRESH = 15 # Pixel distance for erratic head movement
        
        # --- Redness Threshold (EXPERIMENTAL) ---
        self.REDNESS_COUNT_THRESH = 1000 # Minimum pixel count of 'red' to trigger an alert
        
        # --- Counters and Flags ---
        self.drowsy_score = 0        # Drowsiness score (Eyes/Mouth/Tilt)
        self.alarm_on = False
        self.head_invisible_timer = time.time() 
        
        # --- History Tracking (Kept for Erratic Movement Calculation) ---
        self.head_centers_history = deque(maxlen=10) # Track last 10 face center positions
        
        # --- ROI Settings for Visual Isolation (New) ---
        self.ROI_MARGIN = 50 # Margin (in pixels) around the detected face to keep visible

        # --- Alarm Initialization (Windows-specific) ---
        if platform.system() == "Windows":
            self.alarm_sound = "alarm.wav"
            if not os.path.exists(self.alarm_sound):
                try:
                    winsound.Beep(1000, 100)
                except:
                    pass
    
    # --- Aspect Ratio Functions (unchanged) ---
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

    # --- Head Tilt Calculation (unchanged) ---
    def calculate_head_tilt(self, landmarks):
        """Calculates a simplified head tilt (roll angle)."""
        left_eye_corner = landmarks['left_eye'][0]
        right_eye_corner = landmarks['right_eye'][3]
        
        delta_x = right_eye_corner[0] - left_eye_corner[0]
        delta_y = right_eye_corner[1] - left_eye_corner[1]
        
        angle = np.degrees(np.arctan2(delta_y, delta_x))
        return angle
    
    # --- Facial Asymmetry (unchanged) ---
    def calculate_asymmetry(self, landmarks):
        """Calculates the ratio of asymmetry based on EAR difference."""
        left_ear = self.eye_aspect_ratio(landmarks['left_eye'])
        right_ear = self.eye_aspect_ratio(landmarks['right_eye'])
        
        if (left_ear + right_ear) > 0:
            asymmetry_ratio = abs(left_ear - right_ear) / ((left_ear + right_ear) / 2.0)
        else:
            asymmetry_ratio = 0.0
            
        return asymmetry_ratio

    # --- Erratic Head Movement (unchanged) ---
    def calculate_erratic_movement(self, face_rect):
        """
        Tracks the movement of the face center over time.
        Returns the distance moved from the average center.
        """
        (x, y, w, h) = face_rect
        current_center = (x + w // 2, y + h // 2)
        
        self.head_centers_history.append(current_center)
        
        if len(self.head_centers_history) < self.head_centers_history.maxlen:
            return 0.0

        history_array = np.array(self.head_centers_history)
        avg_center = np.mean(history_array, axis=0).astype(int)
        
        erratic_distance = distance.euclidean(current_center, avg_center)
        
        return erratic_distance
    
    # --- Experimental Eye Redness Detection (unchanged) ---
    def calculate_eye_redness(self, frame, landmarks):
        """
        Attempts to detect redness in the eye regions using HSV color space.
        Returns the total count of 'red' pixels in both eye bounding boxes.
        """
        all_eye_points = landmarks['left_eye'] + landmarks['right_eye']
        
        x_coords = [p[0] for p in all_eye_points]
        y_coords = [p[1] for p in all_eye_points]
        
        min_x = max(0, min(x_coords) - 10)
        max_x = min(frame.shape[1], max(x_coords) + 10)
        min_y = max(0, min(y_coords) - 10)
        max_y = min(frame.shape[0], max(y_coords) + 10)
        
        eye_region = frame[min_y:max_y, min_x:max_x]
        
        if eye_region.size == 0:
            return 0

        hsv_region = cv2.cvtColor(eye_region, cv2.COLOR_BGR2HSV)
        
        # Define range for red color in HSV
        lower_red_1 = np.array([0, 100, 100])
        upper_red_1 = np.array([10, 255, 255])
        
        lower_red_2 = np.array([160, 100, 100])
        upper_red_2 = np.array([180, 255, 255])
        
        mask1 = cv2.inRange(hsv_region, lower_red_1, upper_red_1)
        mask2 = cv2.inRange(hsv_region, lower_red_2, upper_red_2)
        
        red_mask = mask1 + mask2
        
        red_pixel_count = np.sum(red_mask > 0)
        
        return red_pixel_count


    # --- Alarm Function (unchanged) ---
    def play_alarm(self):
        """Play alarm sound in a separate thread using winsound on Windows."""
        if platform.system() == "Windows":
            try:
                for _ in range(2):
                    winsound.Beep(1000, 500)
                    time.sleep(0.1)
            except Exception as e:
                print(f"Error playing alarm: {e}")
    
    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        face_locations = face_recognition.face_locations(rgb_frame)
        face_landmarks_list = face_recognition.face_landmarks(rgb_frame, face_locations)
        
        # Enforce single-person detection: Keep only the first detected face (or the largest)
        if face_landmarks_list:
             # Find the largest face (based on area)
            largest_face_index = 0
            max_area = 0
            for i, rect in enumerate(face_locations):
                top, right, bottom, left = rect
                area = (right - left) * (bottom - top)
                if area > max_area:
                    max_area = area
                    largest_face_index = i
            
            # Use only the largest face's location and landmarks
            face_landmarks_list = [face_landmarks_list[largest_face_index]]
            face_locations = [face_locations[largest_face_index]]
        else:
             # If no faces, make sure the lists are empty
            face_landmarks_list = []
            face_locations = []
        
        # Reset flags and metrics for each frame
        is_face_visible = False
        eye_closed = False
        mouth_open = False
        head_tilted = False
        head_erratic = False
        face_asymmetric = False
        redness_detected = False
        
        tilt_angle = 0.0
        avg_ear = 0.0 
        mar = 0.0 
        asymmetry_value = 0.0
        erratic_value = 0.0
        redness_count = 0
        face_rect_for_isolation = None # New variable to store the single face ROI

        
        if face_landmarks_list:
            is_face_visible = True
            face_landmarks = face_landmarks_list[0]
            face_rect = face_locations[0]

            top, right, bottom, left = face_rect
            face_rect_xywh = (left, top, right - left, bottom - top)
            face_rect_for_isolation = (top, right, bottom, left) # Store tuple (top, right, bottom, left)
            
            # --- Drowsiness Metrics ---
            left_eye = face_landmarks['left_eye']
            right_eye = face_landmarks['right_eye']
            mouth = face_landmarks['bottom_lip']
            
            avg_ear = (self.eye_aspect_ratio(left_eye) + self.eye_aspect_ratio(right_eye)) / 2.0
            mar = self.mouth_aspect_ratio(mouth)
            tilt_angle = self.calculate_head_tilt(face_landmarks)

            if avg_ear < self.EYE_AR_THRESH:
                eye_closed = True
            if mar > self.MOUTH_AR_THRESH:
                mouth_open = True
            if abs(tilt_angle) > self.HEAD_TILT_THRESH:
                head_tilted = True
            
            # --- Secondary Metrics ---
            asymmetry_value = self.calculate_asymmetry(face_landmarks)
            erratic_value = self.calculate_erratic_movement(face_rect_xywh)
            redness_count = self.calculate_eye_redness(frame, face_landmarks)
            
            if asymmetry_value > self.ASYMMETRY_THRESH:
                face_asymmetric = True
            if erratic_value > self.ERRATIC_MOVEMENT_THRESH:
                head_erratic = True
            if redness_count > self.REDNESS_COUNT_THRESH:
                redness_detected = True
            
            # Draw landmarks for visualization
            for point in left_eye + right_eye + mouth:
                cv2.circle(frame, point, 1, (0, 255, 0), -1)
            
        return is_face_visible, eye_closed, mouth_open, head_tilted, head_erratic, face_asymmetric, redness_detected, tilt_angle, avg_ear, mar, asymmetry_value, erratic_value, redness_count, frame, face_rect_for_isolation
    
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
            
            # Process the frame and get the single face location
            is_face_visible, eye_closed, mouth_open, head_tilted, head_erratic, face_asymmetric, redness_detected, tilt_angle, avg_ear, mar, asymmetry_value, erratic_value, redness_count, original_frame, face_rect = self.process_frame(frame)
            
            # --- Visual Isolation / Pseudo-Background Removal ---
            processed_frame = original_frame.copy()
            
            if is_face_visible and face_rect is not None:
                # Black out the entire frame initially
                processed_frame[:, :] = 0 
                
                top, right, bottom, left = face_rect
                
                # Apply margin and clamp coordinates to frame bounds
                h, w, _ = original_frame.shape
                t = max(0, top - self.ROI_MARGIN)
                b = min(h, bottom + self.ROI_MARGIN)
                l = max(0, left - self.ROI_MARGIN)
                r = min(w, right + self.ROI_MARGIN)

                # Copy the region of interest (ROI) from the original frame back onto the blacked-out frame
                processed_frame[t:b, l:r] = original_frame[t:b, l:r]
                
                # Draw a bounding box around the ROI (optional, for clarity)
                cv2.rectangle(processed_frame, (l, t), (r, b), (255, 0, 0), 2)
            else:
                 # If face is invisible, display the blacked-out frame
                processed_frame[:, :] = 0 
            # --- End Visual Isolation Logic ---

            is_drowsy_event = False
            
            # 1. --- Drowsiness Score Update (Primary) ---
            if eye_closed or mouth_open or head_tilted:
                self.drowsy_score += 1
                if is_face_visible:
                    self.head_invisible_timer = time.time()
            elif is_face_visible:
                self.drowsy_score = max(0, self.drowsy_score - 1)
                self.head_invisible_timer = time.time()
            
            # This comparison now uses the new, lower threshold of 15
            is_drowsy_score_trigger = self.drowsy_score >= self.DROWSY_FRAMES_THRESHOLD

            is_fatigue_score_trigger = False 
            
            # 2. --- Head Invisibility Check ---
            time_invisible = time.time() - self.head_invisible_timer
            is_invisible_trigger = False
            if not is_face_visible and time_invisible >= self.HEAD_INVISIBLE_TIME_LIMIT:
                is_invisible_trigger = True
                self.drowsy_score = self.DROWSY_FRAMES_THRESHOLD # Force trigger the alarm
            
            # 3. --- Final Alert Status ---
            is_drowsy_event = is_drowsy_score_trigger or is_invisible_trigger
            
            # Display Status and Score
            status = "NORMAL"
            color = (0, 255, 0)
            
            if is_drowsy_event:
                status = "🚨 ALERT! DROWSY 🚨"
                color = (0, 0, 255)
                
                if not self.alarm_on:
                    self.alarm_on = True
                    threading.Thread(target=self.play_alarm, daemon=True).start()
            else:
                self.alarm_on = False

            # --- Display Text on Frame (Place text in a corner outside the face ROI) ---
            text_color = (255, 255, 255) # White text for better visibility on black background
            
            # Main Status
            cv2.putText(processed_frame, f"Status: {status}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # Score Overview (Now shows /15)
            cv2.putText(processed_frame, f"Drowsy Score: {self.drowsy_score}/{self.DROWSY_FRAMES_THRESHOLD}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1)

            # Drowsiness Metrics
            cv2.putText(processed_frame, f"EAR: {avg_ear:.2f}", (10, 130),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
            cv2.putText(processed_frame, f"MAR: {mar:.2f}", (10, 155),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.putText(processed_frame, f"Tilt: {tilt_angle:.1f} deg", (10, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 1)

            # Secondary Metrics
            cv2.putText(processed_frame, f"Asymmetry: {asymmetry_value:.2f}", (10, 215),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
            cv2.putText(processed_frame, f"Erratic: {erratic_value:.1f} px", (10, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (128, 0, 128), 1)
            
            # Redness Detection 
            red_color_text = (0, 0, 255) if redness_detected else (0, 100, 255)
            red_status = "YES!" if redness_detected else "No"
            cv2.putText(processed_frame, f"Redness: {red_status} (Count: {redness_count})", (10, 265),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, red_color_text, 1)

            # Head Invisibility Alert
            if is_invisible_trigger:
                cv2.putText(processed_frame, "HEAD ABSENT! 🚨", (250, 250),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            elif not is_face_visible:
                 cv2.putText(processed_frame, f"Absent Timer: {time_invisible:.1f}s", (10, 290),
                             cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 1)
            
            # Display the resulting frame
            cv2.imshow('Drowsiness and Fatigue Detection', processed_frame)
            
            # Break the loop on 'q' key press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Release resources
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = DrowsinessDetector()
    detector.run()