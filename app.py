import streamlit as st
import cv2
import numpy as np
import time
import os
import urllib.request
import threading
from scipy.spatial import distance
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(page_title="Driver Drowsiness System", page_icon="🚗", layout="wide")

# ==========================================
# CUSTOM CSS FOR MODERN UI
# ==========================================
st.markdown("""
    <style>
    /* Main background */
    .stApp { background-color: #0E1117; }
    /* Buttons */
    .stButton>button {
        width: 100%; border-radius: 10px; height: 50px;
        font-weight: 600; font-size: 16px; transition: 0.3s; border: None;
    }
    .stButton>button:hover {
        transform: scale(1.02); box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    /* Status Cards */
    .status-card {
        padding: 25px; border-radius: 15px; text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.4); color: white;
        margin-bottom: 20px; transition: all 0.3s ease;
    }
    .status-active { background: linear-gradient(135deg, #11998e, #38ef7d); }
    .status-warning {
        background: linear-gradient(135deg, #ff416c, #ff4b2b);
        animation: pulse 1.2s infinite;
    }
    .status-idle { background: linear-gradient(135deg, #333333, #555555); }
    @keyframes pulse {
        0% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 65, 108, 0.7); }
        50% { transform: scale(1.02); box-shadow: 0 0 20px 10px rgba(255, 65, 108, 0.4); }
        100% { transform: scale(1); box-shadow: 0 0 0 0 rgba(255, 65, 108, 0); }
    }
    /* Metric Cards */
    .metric-card {
        background-color: #1E2130; padding: 20px; border-radius: 12px;
        text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.2);
        border: 1px solid #2d3142; margin-bottom: 15px;
    }
    .metric-value { font-size: 32px; font-weight: 800; color: #4da6ff; margin-top: 10px; }
    .metric-label { font-size: 16px; font-weight: 500; color: #a0aabf; text-transform: uppercase; letter-spacing: 1px; }
    hr { border-color: #2d3142; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# AUDIO & CORE LOGIC
# ==========================================
def calculate_EAR(eye):
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])
    C = distance.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def async_beep():
    try:
        import winsound
        winsound.Beep(1500, 500)
    except Exception:
        print('\a') 

def play_alert_sound():
    t = threading.Thread(target=async_beep)
    t.start()

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

# ==========================================
# MODERN AI ENGINE DOWNLOAD & LOAD
# ==========================================
MODEL_PATH = "face_landmarker.task"
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"

@st.cache_resource
def load_ai_engine():
    if not os.path.exists(MODEL_PATH):
        with st.spinner("Downloading Google's Ultra-Fast AI Model (~9MB)..."):
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

    base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1
    )
    detector = vision.FaceLandmarker.create_from_options(options)
    return detector

# ==========================================
# MAIN APP FUNCTION
# ==========================================
def detect_drowsiness():
    detector = load_ai_engine()
    
    st.sidebar.markdown("<h2 style='text-align: center; color: #4da6ff;'>⚙️ Control Panel</h2>", unsafe_allow_html=True)
    st.sidebar.markdown("<hr>", unsafe_allow_html=True)
    
    app_mode = st.sidebar.radio("Input Source", ["Live Webcam", "Upload Video"])
    
    source = 0
    if app_mode == "Upload Video":
        uploaded_video = st.sidebar.file_uploader("Upload a Video file", type=['mp4', 'avi', 'mov'])
        if uploaded_video is not None:
            with open("temp_vid.mp4", "wb") as tfile:
                tfile.write(uploaded_video.read())
            source = "temp_vid.mp4"
        else:
            source = None
            
    col_start, col_stop = st.sidebar.columns(2)
    with col_start:
        start_btn = st.button("▶️ START", type="primary")
    with col_stop:
        stop_btn = st.button("⏹️ STOP")

    st.sidebar.markdown("<br>", unsafe_allow_html=True)
    st.sidebar.markdown("### 🎛️ Parameters")
    ear_thresh = st.sidebar.slider("EAR Threshold", min_value=0.15, max_value=0.35, value=0.25, step=0.01)
    frame_thresh = st.sidebar.slider("Frames threshold for Alert", min_value=5, max_value=60, value=20)
    
    st.sidebar.markdown("<hr>", unsafe_allow_html=True)
    st.sidebar.info("ℹ️ **Engine Check**\nUsing MediaPipe Fast-Tasks API to bypass any PC CPU freezing issues.")

    st.title("🚗 AI Driver Drowsiness Detection")
    st.markdown("Real-time visual monitoring to prevent fatigue-related accidents.")
    
    main_col1, main_col2 = st.columns([2.5, 1])
    with main_col1:
        stframe = st.empty()
        
    with main_col2:
        status_placeholder = st.empty()
        status_placeholder.markdown("<div class='status-card status-idle'><h2>💤 System Idle</h2><p>Press START to begin monitoring</p></div>", unsafe_allow_html=True)
        
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            ear_placeholder = st.empty()
            blink_placeholder = st.empty()
        with m_col2:
            score_placeholder = st.empty()
            fps_placeholder = st.empty()
            
        def init_metrics():
            ear_placeholder.markdown("<div class='metric-card'><div class='metric-label'>Current EAR</div><div class='metric-value'>-</div></div>", unsafe_allow_html=True)
            blink_placeholder.markdown("<div class='metric-card'><div class='metric-label'>Total Blinks</div><div class='metric-value'>0</div></div>", unsafe_allow_html=True)
            score_placeholder.markdown("<div class='metric-card'><div class='metric-label'>Drowsy Alerts</div><div class='metric-value'>0</div></div>", unsafe_allow_html=True)
            fps_placeholder.markdown("<div class='metric-card'><div class='metric-label'>Live FPS</div><div class='metric-value'>-</div></div>", unsafe_allow_html=True)
            
        init_metrics()

    if 'run_system' not in st.session_state:
        st.session_state.run_system = False
        
    if start_btn:
        st.session_state.run_system = True
    if stop_btn:
        st.session_state.run_system = False
        
    if st.session_state.run_system and source is not None:
        cap = cv2.VideoCapture(source)
            
        if not cap.isOpened():
            st.error("Error connecting to Video Source. Please check your camera.")
            return
            
        counter = 0
        blink_count = 0
        drowsy_score = 0
        prev_time = time.time()
        
        while st.session_state.run_system:
            ret, frame = cap.read()
            if not ret or frame is None:
                st.info("Video feed ended or camera disconnected.")
                break
                
            if len(frame.shape) < 2 or frame.shape[0] < 10:
                continue
                
            frame = cv2.resize(frame, (640, 480))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time
            
            # Use strict new MediaPipe Tasks API
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = detector.detect(mp_image)
            
            current_status = "No Face Found"
            current_ear = 0.0
            
            if detection_result.face_landmarks:
                current_status = "Active"
                face_landmarks = detection_result.face_landmarks[0]
                h, w, _ = frame.shape
                
                left_coords = [(int(face_landmarks[idx].x * w), int(face_landmarks[idx].y * h)) for idx in LEFT_EYE]
                right_coords = [(int(face_landmarks[idx].x * w), int(face_landmarks[idx].y * h)) for idx in RIGHT_EYE]
                
                left_EAR = calculate_EAR(left_coords)
                right_EAR = calculate_EAR(right_coords)
                ear = (left_EAR + right_EAR) / 2.0
                current_ear = ear
                
                left_hull = cv2.convexHull(np.array(left_coords))
                right_hull = cv2.convexHull(np.array(right_coords))
                cv2.drawContours(frame, [left_hull], -1, (0, 255, 0), 1)
                cv2.drawContours(frame, [right_hull], -1, (0, 255, 0), 1)
                
                if ear < ear_thresh:
                    counter += 1
                    cv2.putText(frame, "EYES CLOSED", (10, 30), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 0, 255), 2)
                    
                    if counter >= frame_thresh:
                        current_status = "Drowsy"
                        cv2.putText(frame, "!!! DROWSINESS WARNING !!!", (10, 70), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
                        
                        if counter == frame_thresh:
                            drowsy_score += 1
                            play_alert_sound()
                else:
                    if 2 <= counter < frame_thresh:
                        blink_count += 1
                    counter = 0
                    current_status = "Active"
                        
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            stframe.image(frame_rgb, channels="RGB", use_container_width=True)
            
            if current_status == "Active":
                html = "<div class='status-card status-active'><h2 style='margin:0'>✅ ACTIVE</h2><p style='margin:0; opacity:0.8'>Monitoring eyes...</p></div>"
            elif current_status == "Drowsy":
                html = "<div class='status-card status-warning'><h2 style='margin:0'>🚨 DROWSY!</h2><p style='margin:0; opacity:0.9'>Wake up immediately!</p></div>"
            else:
                html = "<div class='status-card' style='background-color:#2d3142'><h2 style='margin:0'>👤 NO FACE</h2><p style='margin:0; opacity:0.8'>Position face in frame</p></div>"
                
            status_placeholder.markdown(html, unsafe_allow_html=True)
            
            ear_placeholder.markdown(f"<div class='metric-card'><div class='metric-label'>Current EAR</div><div class='metric-value'>{current_ear:.3f}</div></div>", unsafe_allow_html=True)
            blink_placeholder.markdown(f"<div class='metric-card'><div class='metric-label'>Total Blinks</div><div class='metric-value'>{blink_count}</div></div>", unsafe_allow_html=True)
            score_placeholder.markdown(f"<div class='metric-card'><div class='metric-label'>Drowsy Alerts</div><div class='metric-value'>{drowsy_score}</div></div>", unsafe_allow_html=True)
            fps_placeholder.markdown(f"<div class='metric-card'><div class='metric-label'>Live FPS</div><div class='metric-value'>{fps:.1f}</div></div>", unsafe_allow_html=True)

        cap.release()
        status_placeholder.markdown("<div class='status-card status-idle'><h2>💤 System Idle</h2><p>Press START to begin monitoring</p></div>", unsafe_allow_html=True)
        init_metrics()

if __name__ == "__main__":
    detect_drowsiness()
