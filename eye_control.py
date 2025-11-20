#!/usr/bin/env python3
"""
Eye-Controlled Laptop Controller

Control your laptop with your eyes!
- Look around to move cursor
- Blink to click
- Wink (right eye) for right-click
- Look at screen edges to scroll

Press 'q' to quit.
"""

import cv2
import numpy as np
import pyautogui
import time
import math
import os
from collections import deque

# Disable GPU for MediaPipe (fixes OpenGL errors)
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'

try:
    import mediapipe as mp
    MP_AVAILABLE = True
except ImportError:
    MP_AVAILABLE = False
    print("[ERROR] MediaPipe not available!")

# ============================================================================
# CONFIGURATION
# ============================================================================

CAMERA_ID = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# Cursor settings
CURSOR_SMOOTHING = 0.15  # Lower = smoother but slower
DEAD_ZONE = 5  # Pixels - ignore small movements

# Click settings
BLINK_THRESHOLD = 0.18  # Eye aspect ratio threshold (increased for better detection)
WINK_DURATION = 0.2  # Right eye blink for 0.2 seconds = click
CLICK_COOLDOWN = 0.5  # Seconds between clicks

# Scroll settings
SCROLL_HOLD_TIME = 1.0  # Seconds to hold eye closed to start scrolling
SCROLL_SPEED = 3  # Scroll amount per frame while holding
SCROLL_COOLDOWN = 0.05  # Cooldown between scroll updates

# Disable PyAutoGUI safety features for smooth control
pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0


# ============================================================================
# EYE TRACKING
# ============================================================================

class EyeTracker:
    def __init__(self):
        if not MP_AVAILABLE:
            raise RuntimeError("MediaPipe is required!")
        
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # Enable iris tracking
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Calibration (will be set during first few frames)
        self.calibrated = False
        self.calibration_frames = []
        self.calibration_count = 30  # Frames to calibrate
        self.center_x = 0.5
        self.center_y = 0.5
        self.range_x = 0.15
        self.range_y = 0.15
    
    def get_eye_aspect_ratio(self, eye_landmarks):
        """Calculate eye aspect ratio (EAR) to detect blinks."""
        # Vertical distances
        v1 = math.dist(eye_landmarks[1], eye_landmarks[5])
        v2 = math.dist(eye_landmarks[2], eye_landmarks[4])
        # Horizontal distance
        h = math.dist(eye_landmarks[0], eye_landmarks[3])
        # EAR formula
        ear = (v1 + v2) / (2.0 * h)
        return ear
    
    def get_gaze_position(self, face_landmarks):
        """Get normalized gaze position (0-1 range)."""
        if not face_landmarks:
            return None
        
        # Use iris centers for more accurate gaze tracking
        left_iris_indices = [468, 469, 470, 471, 472]
        right_iris_indices = [473, 474, 475, 476, 477]
        
        try:
            # Get iris positions
            left_iris_x = np.mean([face_landmarks.landmark[i].x for i in left_iris_indices])
            left_iris_y = np.mean([face_landmarks.landmark[i].y for i in left_iris_indices])
            right_iris_x = np.mean([face_landmarks.landmark[i].x for i in right_iris_indices])
            right_iris_y = np.mean([face_landmarks.landmark[i].y for i in right_iris_indices])
            
            # Average both eyes
            gaze_x = (left_iris_x + right_iris_x) / 2
            gaze_y = (left_iris_y + right_iris_y) / 2
            
            # Calibration phase
            if not self.calibrated:
                self.calibration_frames.append((gaze_x, gaze_y))
                if len(self.calibration_frames) >= self.calibration_count:
                    # Calculate center and range
                    xs = [p[0] for p in self.calibration_frames]
                    ys = [p[1] for p in self.calibration_frames]
                    self.center_x = np.mean(xs)
                    self.center_y = np.mean(ys)
                    self.range_x = max(0.1, np.std(xs) * 3)
                    self.range_y = max(0.1, np.std(ys) * 3)
                    self.calibrated = True
                    print(f"[INFO] Calibration complete! Center: ({self.center_x:.3f}, {self.center_y:.3f})")
                return (0.5, 0.5)  # Return center during calibration
            
            # Normalize based on calibration
            norm_x = (gaze_x - self.center_x) / self.range_x + 0.5
            norm_y = (gaze_y - self.center_y) / self.range_y + 0.5
            
            # Clamp to 0-1 range
            norm_x = max(0.0, min(1.0, norm_x))
            norm_y = max(0.0, min(1.0, norm_y))
            
            return (norm_x, norm_y)
        except:
            return None
    
    def detect_blinks(self, face_landmarks):
        """Detect left blink, right blink, or both."""
        if not face_landmarks:
            return False, False
        
        # Left eye landmarks
        left_eye = [
            (face_landmarks.landmark[362].x, face_landmarks.landmark[362].y),
            (face_landmarks.landmark[385].x, face_landmarks.landmark[385].y),
            (face_landmarks.landmark[387].x, face_landmarks.landmark[387].y),
            (face_landmarks.landmark[263].x, face_landmarks.landmark[263].y),
            (face_landmarks.landmark[373].x, face_landmarks.landmark[373].y),
            (face_landmarks.landmark[380].x, face_landmarks.landmark[380].y),
        ]
        
        # Right eye landmarks
        right_eye = [
            (face_landmarks.landmark[33].x, face_landmarks.landmark[33].y),
            (face_landmarks.landmark[160].x, face_landmarks.landmark[160].y),
            (face_landmarks.landmark[158].x, face_landmarks.landmark[158].y),
            (face_landmarks.landmark[133].x, face_landmarks.landmark[133].y),
            (face_landmarks.landmark[153].x, face_landmarks.landmark[153].y),
            (face_landmarks.landmark[144].x, face_landmarks.landmark[144].y),
        ]
        
        left_ear = self.get_eye_aspect_ratio(left_eye)
        right_ear = self.get_eye_aspect_ratio(right_eye)
        
        left_closed = left_ear < BLINK_THRESHOLD
        right_closed = right_ear < BLINK_THRESHOLD
        
        return left_closed, right_closed
    
    def process_frame(self, frame):
        """Process frame and return gaze position and blink states."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            gaze_pos = self.get_gaze_position(face_landmarks)
            left_blink, right_blink = self.detect_blinks(face_landmarks)
            return gaze_pos, left_blink, right_blink
        
        return None, False, False
    
    def close(self):
        self.face_mesh.close()


# ============================================================================
# EYE CONTROLLER
# ============================================================================

class EyeController:
    def __init__(self):
        self.tracker = EyeTracker()
        self.screen_w, self.screen_h = pyautogui.size()
        
        # Cursor smoothing
        self.prev_cursor_pos = None
        self.kalman = self._init_kalman()
        
        # Click detection (wink right eye - time-based)
        self.right_wink_start_time = None
        self.wink_triggered = False
        self.last_click_time = 0
        
        # Scroll state (hold left/right eye for 1+ seconds)
        self.left_eye_close_start = None
        self.right_eye_close_start = None
        self.last_scroll_time = 0
        self.is_scrolling_up = False
        self.is_scrolling_down = False
    
    def _init_kalman(self):
        """Initialize Kalman filter for smooth cursor movement."""
        kalman = cv2.KalmanFilter(4, 2)
        kalman.measurementMatrix = np.array([[1, 0, 0, 0],
                                             [0, 1, 0, 0]], np.float32)
        kalman.transitionMatrix = np.array([[1, 0, 1, 0],
                                            [0, 1, 0, 1],
                                            [0, 0, 1, 0],
                                            [0, 0, 0, 1]], np.float32)
        kalman.processNoiseCov = np.array([[1, 0, 0, 0],
                                           [0, 1, 0, 0],
                                           [0, 0, 1, 0],
                                           [0, 0, 0, 1]], np.float32) * 0.03
        kalman.measurementNoiseCov = np.array([[1, 0],
                                               [0, 1]], np.float32) * 1
        kalman.errorCovPost = np.eye(4, dtype=np.float32) * 1
        kalman.statePost = np.zeros((4, 1), dtype=np.float32)
        return kalman
    
    def map_to_screen(self, gaze_pos):
        """Map normalized gaze position to screen coordinates with smoothing."""
        if gaze_pos is None:
            return None
        
        norm_x, norm_y = gaze_pos
        target_x = int(norm_x * self.screen_w)
        target_y = int(norm_y * self.screen_h)
        
        # Kalman prediction
        self.kalman.predict()
        measurement = np.array([[np.float32(target_x)], [np.float32(target_y)]])
        self.kalman.correct(measurement)
        predicted = self.kalman.statePost
        pred_x, pred_y = int(predicted[0]), int(predicted[1])
        
        # Exponential smoothing
        if self.prev_cursor_pos:
            prev_x, prev_y = self.prev_cursor_pos
            smooth_x = int(prev_x + (pred_x - prev_x) * CURSOR_SMOOTHING)
            smooth_y = int(prev_y + (pred_y - prev_y) * CURSOR_SMOOTHING)
            
            # Dead zone
            dx = abs(smooth_x - prev_x)
            dy = abs(smooth_y - prev_y)
            if dx < DEAD_ZONE and dy < DEAD_ZONE:
                return self.prev_cursor_pos
            
            self.prev_cursor_pos = (smooth_x, smooth_y)
            return (smooth_x, smooth_y)
        else:
            self.prev_cursor_pos = (pred_x, pred_y)
            return (pred_x, pred_y)
    
    def handle_cursor(self, gaze_pos):
        """Move cursor based on gaze position."""
        screen_pos = self.map_to_screen(gaze_pos)
        if screen_pos:
            x, y = screen_pos
            pyautogui.moveTo(x, y)
            return screen_pos
        return None
    
    def handle_scroll(self, left_closed, right_closed):
        """
        Scroll based on eye closure:
        - Left eye closed for 1+ sec = Scroll up
        - Right eye closed for 1+ sec = Scroll down
        """
        current_time = time.time()
        
        # Left eye - Scroll UP
        if left_closed and not right_closed:
            if self.left_eye_close_start is None:
                self.left_eye_close_start = current_time
            else:
                hold_time = current_time - self.left_eye_close_start
                if hold_time >= SCROLL_HOLD_TIME:
                    # Start scrolling up
                    if current_time - self.last_scroll_time >= SCROLL_COOLDOWN:
                        pyautogui.scroll(SCROLL_SPEED)
                        self.last_scroll_time = current_time
                        self.is_scrolling_up = True
        else:
            self.left_eye_close_start = None
            self.is_scrolling_up = False
        
        # Right eye - Scroll DOWN
        if right_closed and not left_closed:
            if self.right_eye_close_start is None:
                self.right_eye_close_start = current_time
            else:
                hold_time = current_time - self.right_eye_close_start
                if hold_time >= SCROLL_HOLD_TIME:
                    # Start scrolling down
                    if current_time - self.last_scroll_time >= SCROLL_COOLDOWN:
                        pyautogui.scroll(-SCROLL_SPEED)
                        self.last_scroll_time = current_time
                        self.is_scrolling_down = True
        else:
            self.right_eye_close_start = None
            self.is_scrolling_down = False
    
    def handle_clicks(self, left_closed, right_closed):
        """
        Handle clicks:
        - Right eye closed for 0.2 seconds = Click
        """
        current_time = time.time()
        
        if current_time - self.last_click_time < CLICK_COOLDOWN:
            self.right_wink_start_time = None
            self.wink_triggered = False
            return
        
        # Check for right wink (right closed, left open)
        right_wink = right_closed and not left_closed
        
        if right_wink:
            # Start timing the wink
            if self.right_wink_start_time is None:
                self.right_wink_start_time = current_time
                print("[DEBUG] Right wink started!")
            else:
                # Check if wink duration reached 0.2 seconds
                wink_duration = current_time - self.right_wink_start_time
                if wink_duration >= WINK_DURATION and not self.wink_triggered:
                    # Click!
                    pyautogui.click()
                    self.last_click_time = current_time
                    self.wink_triggered = True
                    print(f"[ACTION] ✅ CLICK! (wink duration: {wink_duration:.2f}s)")
        else:
            # Eye opened - reset
            if self.right_wink_start_time is not None:
                wink_duration = current_time - self.right_wink_start_time
                if wink_duration < WINK_DURATION:
                    print(f"[DEBUG] Wink cancelled (too short: {wink_duration:.2f}s)")
            self.right_wink_start_time = None
            self.wink_triggered = False
    
    def draw_ui(self, frame, gaze_pos, screen_pos, calibrated, left_closed, right_closed):
        """Draw UI overlay."""
        h, w = frame.shape[:2]
        current_time = time.time()
        
        # Calibration status
        if not calibrated:
            cv2.putText(frame, "CALIBRATING... Look at center of screen", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
            progress = len(self.tracker.calibration_frames) / self.tracker.calibration_count
            bar_w = int(w * 0.8)
            bar_x = int(w * 0.1)
            cv2.rectangle(frame, (bar_x, 50), (bar_x + bar_w, 70), (100, 100, 100), -1)
            cv2.rectangle(frame, (bar_x, 50), (bar_x + int(bar_w * progress), 70), (0, 255, 255), -1)
        else:
            # Instructions
            instructions = [
                "CONTROLS:",
                "Look around → Move cursor",
                "Close RIGHT eye (0.2s) → Click",
                "Hold LEFT eye (1s+) → Scroll UP",
                "Hold RIGHT eye (1s+) → Scroll DOWN",
                "Press 'q' to quit"
            ]
            
            for i, text in enumerate(instructions):
                y = 25 + i * 25
                cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 
                           0.5, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Eye status indicators
            left_status = "CLOSED" if left_closed else "OPEN"
            right_status = "CLOSED" if right_closed else "OPEN"
            left_color = (0, 0, 255) if left_closed else (0, 255, 0)
            right_color = (0, 0, 255) if right_closed else (0, 255, 0)
            
            cv2.putText(frame, f"Left Eye: {left_status}", 
                       (w - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, left_color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"Right Eye: {right_status}", 
                       (w - 200, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, right_color, 2, cv2.LINE_AA)
            
            # Wink timer for click feedback
            if self.right_wink_start_time and not self.wink_triggered:
                wink_duration = current_time - self.right_wink_start_time
                progress = min(1.0, wink_duration / WINK_DURATION)
                
                # Progress bar
                bar_w = 150
                bar_x = w - 200
                bar_y = 90
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+20), (100,100,100), -1)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+int(bar_w*progress), bar_y+20), (0,255,0), -1)
                cv2.putText(frame, f"Click: {wink_duration:.2f}s", (bar_x, bar_y-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
                
                # Show ready message
                if wink_duration >= WINK_DURATION:
                    cv2.putText(frame, "CLICKING!", (int(w*0.35), int(h*0.3)), 
                               cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 0), 3)
            
            # Scroll hold timers with progress bars
            if self.left_eye_close_start and not right_closed:
                hold_time = current_time - self.left_eye_close_start
                progress = min(1.0, hold_time / SCROLL_HOLD_TIME)
                if self.is_scrolling_up:
                    cv2.putText(frame, "SCROLLING UP!", (int(w * 0.4), int(h * 0.2)), 
                               cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
                else:
                    # Progress bar
                    bar_w = 150
                    bar_x = w - 220
                    bar_y = 110
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 20), (100, 100, 100), -1)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + 20), (0, 255, 255), -1)
                    cv2.putText(frame, f"Scroll UP: {hold_time:.1f}s", 
                               (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            
            if self.right_eye_close_start and not left_closed:
                hold_time = current_time - self.right_eye_close_start
                progress = min(1.0, hold_time / SCROLL_HOLD_TIME)
                if self.is_scrolling_down:
                    cv2.putText(frame, "SCROLLING DOWN!", (int(w * 0.35), int(h * 0.2)), 
                               cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 0, 255), 2, cv2.LINE_AA)
                else:
                    # Progress bar
                    bar_w = 150
                    bar_x = w - 220
                    bar_y = 140
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 20), (100, 100, 100), -1)
                    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_w * progress), bar_y + 20), (255, 0, 255), -1)
                    cv2.putText(frame, f"Scroll DOWN: {hold_time:.1f}s", 
                               (bar_x, bar_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
            
            # Gaze indicator
            if gaze_pos:
                gx = int(gaze_pos[0] * w)
                gy = int(gaze_pos[1] * h)
                cv2.circle(frame, (gx, gy), 20, (0, 255, 0), 2)
                cv2.circle(frame, (gx, gy), 5, (0, 255, 0), -1)
            
            # Screen position
            if screen_pos:
                cv2.putText(frame, f"Cursor: ({screen_pos[0]}, {screen_pos[1]})", 
                           (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    
    def run(self):
        """Main control loop."""
        cap = cv2.VideoCapture(CAMERA_ID)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        
        print("=" * 60)
        print("👁️  Eye-Controlled Laptop Controller")
        print("=" * 60)
        print("Starting calibration...")
        print("Look at the CENTER of your screen for a few seconds.")
        print("=" * 60)
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Flip for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process eye tracking
                gaze_pos, left_blink, right_blink = self.tracker.process_frame(frame)
                
                screen_pos = None
                if self.tracker.calibrated:
                    # Move cursor
                    screen_pos = self.handle_cursor(gaze_pos)
                    
                    # Handle scrolling (hold eye for 1+ seconds)
                    self.handle_scroll(left_blink, right_blink)
                    
                    # Handle clicks (wink right eye)
                    self.handle_clicks(left_blink, right_blink)
                
                # Draw UI
                self.draw_ui(frame, gaze_pos, screen_pos, self.tracker.calibrated, left_blink, right_blink)
                
                # Show frame
                cv2.imshow("Eye Control", frame)
                
                # Quit
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
        
        finally:
            cap.release()
            self.tracker.close()
            cv2.destroyAllWindows()
            print("\n[INFO] Eye controller stopped.")


# ============================================================================
# MAIN
# ============================================================================

def main():
    if not MP_AVAILABLE:
        print("[ERROR] MediaPipe is required!")
        print("Install it with: pip install mediapipe")
        return
    
    controller = EyeController()
    controller.run()


if __name__ == "__main__":
    main()

