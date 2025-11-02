# ========== IMPORTS ==========
from flask import Flask, render_template, Response, request, jsonify
import cv2
import os
import face_recognition
import mediapipe as mp
import numpy as np
import time
import collections
import threading
from datetime import datetime
import logging

# ========== INITIALIZE FLASK APP ==========
app = Flask(__name__)

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# ========== GLOBAL STATE MANAGEMENT ==========
lock = threading.Lock()

# --- System State ---
g_system_state = "WAITING"
g_session_events = collections.deque(maxlen=50)

# --- User & Session Data ---
g_user_name = ""
g_user_face_encodings = []
g_violation_count = 0
g_session_start_time = 0

# --- Authentication State ---
auth_settings = {
    'TOLERANCE': 0.5,
    'SUCCESS_THRESHOLD': 3,
    'FAILURE_THRESHOLD': 30
}
auth_state = {
    'consecutive_successes': 0,
    'consecutive_failures': 0,
    'last_known_locations': [],
    'last_known_names': []
}

# --- Gaze Monitoring State ---
gaze_settings = {
    'VIOLATION_LIMIT': 3,  # CHANGED FROM 5 TO 3
    'TIME_AWAY_LIMIT_SEC': 1.5,
    'AT_SCREEN_LOWER_BOUND': 0.67,
    'AT_SCREEN_UPPER_BOUND': 0.73,
    'SMOOTHING_WINDOW_SIZE': 5
}
gaze_state = {
    'consecutive_away_frames': 0,
    'is_currently_in_violation': False,
    'frames_per_second': 25.0,
    'frame_count': 0,
    'gaze_history': collections.deque(maxlen=gaze_settings['SMOOTHING_WINDOW_SIZE'])
}

# ========== FACE REGISTRATION MODULE ==========
def register_new_user(username, images):
    """Register a new user with captured images"""
    user_folder = os.path.join('images', username)
    os.makedirs(user_folder, exist_ok=True)
    
    saved_count = 0
    for i, image in enumerate(images):
        filename = os.path.join(user_folder, f'{i+1}.jpg')
        cv2.imwrite(filename, image)
        saved_count += 1
    
    return saved_count

# ========== FACE AUTHENTICATION MODULE ==========
def load_face_encodings(folder_path):
    """Load face encodings with improved error handling"""
    face_encodings = []
    if not os.path.exists(folder_path):
        logger.warning(f"Folder not found: {folder_path}")
        return []
    
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(valid_extensions)]
    
    if not image_files:
        logger.warning(f"No valid image files found in {folder_path}")
        return []
    
    logger.info(f"Found {len(image_files)} image files for encoding")
    
    for file in image_files:
        img_path = os.path.join(folder_path, file)
        try:
            image = face_recognition.load_image_file(img_path)
            encodings = face_recognition.face_encodings(image)
            if encodings:
                face_encodings.append(encodings[0])
            else:
                logger.warning(f"No face detected in {file}")
        except Exception as e:
            logger.error(f"Error processing {file}: {str(e)}")
    
    logger.info(f"Loaded {len(face_encodings)} face encodings")
    return face_encodings

def add_session_event(message):
    """Add event to session log"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    event = f"[{timestamp}] {message}"
    g_session_events.append(event)
    logger.info(f"Session Event: {message}")

def process_authentication_logic(frame, user_name, user_encodings):
    global g_system_state, g_session_start_time
    
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    
    auth_state['last_known_locations'] = []
    auth_state['last_known_names'] = []
    
    user_found_in_frame = False
    if not face_locations:
        auth_state['consecutive_successes'] = 0
        auth_state['consecutive_failures'] += 1
    else:
        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(user_encodings, face_encoding, tolerance=auth_settings['TOLERANCE'])
            name = "Unknown"
            face_distances = face_recognition.face_distance(user_encodings, face_encoding)
            
            if True in matches:
                best_match_index = np.argmin(face_distances)
                if face_distances[best_match_index] < auth_settings['TOLERANCE']:
                    name = user_name
                    user_found_in_frame = True
            
            top, right, bottom, left = face_location
            auth_state['last_known_locations'].append((top * 4, right * 4, bottom * 4, left * 4))
            auth_state['last_known_names'].append(name)

    if user_found_in_frame:
        auth_state['consecutive_successes'] += 1
        auth_state['consecutive_failures'] = 0
        
        if auth_state['consecutive_successes'] >= auth_settings['SUCCESS_THRESHOLD']:
            with lock:
                g_system_state = "MONITORING"
                g_session_start_time = time.time()
            add_session_event(f"User {user_name} successfully authenticated")
        
    else:
        auth_state['consecutive_successes'] = 0
        auth_state['consecutive_failures'] += 1

        if auth_state['consecutive_failures'] >= auth_settings['FAILURE_THRESHOLD']:
            with lock:
                g_system_state = "ELIMINATED"
            add_session_event("Authentication failed - too many consecutive failures")

# ========== GAZE MONITORING MODULE ==========
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False, 
    refine_landmarks=True, 
    max_num_faces=1, 
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def process_gaze_frame(frame):
    global g_violation_count, g_system_state
    
    img_h, img_w, _ = frame.shape
    frame.flags.writeable = False
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)
    frame.flags.writeable = True

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]
        face_2d = np.array([(int(lm.x * img_w), int(lm.y * img_h)) for lm in face_landmarks.landmark])

        try:
            lx_score = (face_2d[468,0] - face_2d[130,0]) / (face_2d[243,0] - face_2d[130,0])
            ly_score = (face_2d[468,1] - face_2d[27,1]) / (face_2d[23,1] - face_2d[27,1])
            rx_score = (face_2d[473,0] - face_2d[463,0]) / (face_2d[359,0] - face_2d[463,0])
            ry_score = (face_2d[473,1] - face_2d[257,1]) / (face_2d[253,1] - face_2d[257,1])
        except (ZeroDivisionError, IndexError):
            return frame

        general_gaze = np.sqrt(((lx_score + rx_score) / 2)**2 + ((ly_score + ry_score) / 2)**2)
        
        gaze_state['gaze_history'].append(general_gaze)
        if len(gaze_state['gaze_history']) < gaze_settings['SMOOTHING_WINDOW_SIZE']:
            return frame

        smoothed_gaze = sum(gaze_state['gaze_history']) / len(gaze_state['gaze_history'])
        is_away = smoothed_gaze < gaze_settings['AT_SCREEN_LOWER_BOUND'] or smoothed_gaze > gaze_settings['AT_SCREEN_UPPER_BOUND']

        if is_away:
            gaze_state['consecutive_away_frames'] += 1
            away_seconds = gaze_state['consecutive_away_frames'] / gaze_state['frames_per_second']
            
            if away_seconds > gaze_settings['TIME_AWAY_LIMIT_SEC'] and not gaze_state['is_currently_in_violation']:
                with lock: 
                    g_violation_count += 1
                gaze_state['is_currently_in_violation'] = True
                add_session_event(f"Gaze violation detected - Count: {g_violation_count}")
        else:
            gaze_state['consecutive_away_frames'] = 0
            gaze_state['is_currently_in_violation'] = False

        if g_violation_count >= gaze_settings['VIOLATION_LIMIT']:
            with lock: 
                g_system_state = "ELIMINATED"
            add_session_event("Session terminated - too many gaze violations")

    gaze_state['frame_count'] += 1
    elapsed_time = time.time() - (g_session_start_time or time.time())
    if elapsed_time > 1:
        gaze_state['frames_per_second'] = gaze_state['frame_count'] / elapsed_time
    return frame

# ========== FLASK VIDEO STREAMING ==========
camera = cv2.VideoCapture(0)

def generate_frames():
    frame_counter = 0
    fps_counter = 0
    fps_time = time.time()
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        frame = cv2.flip(frame, 1)
        frame_counter += 1
        fps_counter += 1

        # Calculate FPS every second
        current_time = time.time()
        if current_time - fps_time >= 1.0:
            gaze_state['frames_per_second'] = fps_counter
            fps_counter = 0
            fps_time = current_time

        with lock:
            current_state = g_system_state
        
        # --- STATE MACHINE LOGIC ---
        if current_state == "AUTHENTICATING":
            # Calculate authentication progress percentage
            auth_progress = min(100, (auth_state['consecutive_successes'] / auth_settings['SUCCESS_THRESHOLD']) * 100)
            
            # Heavy processing only on every 5th frame
            if frame_counter % 5 == 0:
                process_authentication_logic(frame.copy(), g_user_name, g_user_face_encodings)
            
            # Draw visualization
            for (top, right, bottom, left), name in zip(auth_state['last_known_locations'], auth_state['last_known_names']):
                box_color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
                cv2.rectangle(frame, (left, top), (right, bottom), box_color, 2)
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), box_color, cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
            
            status_text = f"Authentication: {auth_progress:.0f}%"
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        elif current_state == "MONITORING":
            if frame_counter % 2 == 0:
                frame = process_gaze_frame(frame)
            
            status_text = "Status: Monitoring - Session Active"
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            violations_text = f"Violations: {g_violation_count} / {gaze_settings['VIOLATION_LIMIT']}"
            cv2.putText(frame, violations_text, (frame.shape[1] - 250, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       (255, 255, 255) if g_violation_count < gaze_settings['VIOLATION_LIMIT'] - 1 else (0, 0, 255), 2)
            
            session_time = int(time.time() - g_session_start_time)
            minutes, seconds = divmod(session_time, 60)
            timer_text = f"Time: {minutes:02d}:{seconds:02d}"
            cv2.putText(frame, timer_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            fps_text = f"FPS: {gaze_state['frames_per_second']:.1f}"
            cv2.putText(frame, fps_text, (frame.shape[1] - 120, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        elif current_state == "ELIMINATED":
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            
            warning_text = "SESSION TERMINATED"
            cv2.putText(frame, warning_text, (frame.shape[1]//2 - 200, frame.shape[0]//2 - 30), 
                       cv2.FONT_HERSHEY_DUPLEX, 1.2, (255, 255, 255), 2)
            
            reason_text = "Too many violations or authentication failures"
            cv2.putText(frame, reason_text, (frame.shape[1]//2 - 280, frame.shape[0]//2 + 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Encode and stream the frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# ========== FLASK ROUTES ==========
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_auth', methods=['POST'])
def start_auth():
    data = request.get_json()
    user_name_input = data.get('username', '').lower().strip()
    
    if not user_name_input:
        return jsonify({'success': False, 'message': 'Username cannot be empty.'})

    user_folder = os.path.join('images', user_name_input)
    
    if not os.path.exists(user_folder):
        return jsonify({'success': False, 'message': f'No registered data found for user: {user_name_input}. Please register your face first.'})
    
    encodings = load_face_encodings(user_folder)
    
    if not encodings:
        return jsonify({'success': False, 'message': f'No valid face encodings found for user: {user_name_input}. Please check your registered images.'})
    
    with lock:
        global g_user_name, g_user_face_encodings, g_violation_count, g_session_start_time, g_system_state, g_session_events
        # Reset all global state for a new session
        g_user_name = user_name_input
        g_user_face_encodings = encodings
        g_violation_count = 0
        g_session_start_time = 0
        g_system_state = "AUTHENTICATING"
        g_session_events.clear()
        
        auth_state.update({
            'consecutive_successes': 0, 
            'consecutive_failures': 0, 
            'last_known_locations': [], 
            'last_known_names': []
        })
        gaze_state.update({
            'consecutive_away_frames': 0, 
            'is_currently_in_violation': False, 
            'frame_count': 0,
            'gaze_history': collections.deque(maxlen=gaze_settings['SMOOTHING_WINDOW_SIZE'])
        })
        
        add_session_event(f"Authentication started for user: {user_name_input}")

    return jsonify({'success': True})

@app.route('/register_face', methods=['POST'])
def register_face():
    """Register a new user face directly from web interface"""
    data = request.get_json()
    user_name_input = data.get('username', '').lower().strip()
    
    if not user_name_input:
        return jsonify({'success': False, 'message': 'Username cannot be empty.'})
    
    # Check if user already exists
    user_folder = os.path.join('images', user_name_input)
    if os.path.exists(user_folder) and len(os.listdir(user_folder)) > 0:
        return jsonify({'success': False, 'message': f'User {user_name_input} already exists. Please choose a different username.'})
    
    return jsonify({
        'success': True, 
        'message': 'Ready to capture face data',
        'redirect_url': f'/face_capture?username={user_name_input}'
    })

@app.route('/face_capture')
def face_capture():
    """Face registration page"""
    username = request.args.get('username', '')
    return render_template('face_capture.html', username=username)

@app.route('/capture_face_images', methods=['POST'])
def capture_face_images():
    """Capture face images for registration"""
    # This would need to be implemented with WebRTC or similar
    # For now, we'll return a message to use the standalone datacollect.py
    return jsonify({
        'success': False, 
        'message': 'Please use the standalone datacollect.py script for face registration.'
    })

@app.route('/session_status')
def session_status():
    """Provide current session status for frontend updates"""
    with lock:
        auth_progress = 0
        if g_system_state == "AUTHENTICATING":
            auth_progress = min(100, (auth_state['consecutive_successes'] / auth_settings['SUCCESS_THRESHOLD']) * 100)
        
        # Get recent events
        recent_events = list(g_session_events)[-5:]  # Last 5 events
        
        return jsonify({
            'system_state': g_system_state,
            'violation_count': g_violation_count,
            'violation_limit': gaze_settings['VIOLATION_LIMIT'],
            'frame_rate': gaze_state['frames_per_second'],
            'auth_progress': auth_progress,
            'events': recent_events,
            'session_duration': int(time.time() - g_session_start_time) if g_session_start_time > 0 else 0
        })

@app.route('/end_session', methods=['POST'])
def end_session():
    """Manually end the current session"""
    with lock:
        global g_system_state
        g_system_state = "WAITING"
        add_session_event("Session manually ended by user")
    
    return jsonify({'success': True, 'message': 'Session ended successfully.'})

# ========== MAIN EXECUTION BLOCK ==========
if __name__ == '__main__':
    print("="*50)
    print("Secure Proctoring System Started")
    print("Violation Limit: 3")  # Updated message
    print("Open your web browser and go to http://127.0.0.1:5000")
    print("="*50)
    
    # Check if images directory exists
    if not os.path.exists('images'):
        os.makedirs('images')
        print("Created 'images' directory for user data storage")
    
    app.run(host='0.0.0.0', debug=False, threaded=True)