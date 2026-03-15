# app.py

import cv2
import threading
import time
import queue
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
import os
import serial

from flask import Flask, render_template, request, redirect, url_for, session
from flask_socketio import SocketIO, emit
from ultralytics import YOLO

# =================================================================
# GLOBAL VARIABLES AND CONFIGURATION
# =================================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'yolorealsecret' 
socketio = SocketIO(app)

VALID_USERNAME = "JugadEXP"
VALID_PASSWORD = "Vision123"

# Video and YOLO setup
yolo_model = YOLO('yolov8n.pt')
video_source = 0 
camera = None
is_running = False

# Email setup
SENDER_EMAIL = "nikhilnegi2112004@gmail.com"
SENDER_PASSWORD = "ovop gzvd dovk wnhb"
RECIPIENT_EMAIL = "negi66534@gmail.com"
email_queue = queue.Queue()
last_email_time = 0
EMAIL_INTERVAL_SECONDS = 30

# LORA & SERIAL CONFIGURATION
SERIAL_PORT = 'COM6'  # !!! IMPORTANT: Change this to your ESP32's port
BAUD_RATE = 115200
latest_lora_data = "Hardware Disconnected" # Default status
ser = None # Serial object will be managed by the thread

# =================================================================
# SERIAL READER THREAD (MODIFIED FOR DISCONNECTION HANDLING)
# =================================================================
def serial_reader_thread():
    """A background thread to read data and handle serial connection status."""
    global latest_lora_data, ser
    
    while is_running:
        try:
            # If serial is not connected, try to connect
            if ser is None or not ser.is_open:
                ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
                latest_lora_data = "Hardware Connected. Waiting for data..."
                print(f"Successfully opened serial port {SERIAL_PORT}.")
                socketio.emit('hardware_status', {'status': 'Connected', 'data': latest_lora_data})

            # If connected, read a line
            if ser.in_waiting > 0:
                line = ser.readline().decode('utf-8').strip()
                if line: # Process any non-empty line
                    latest_lora_data = line
                    print(f"Received from Hardware: {latest_lora_data}")
                    # Emit both status and data
                    socketio.emit('hardware_status', {'status': 'Connected', 'data': latest_lora_data})

        except serial.SerialException as e:
            # This exception is raised when the device is disconnected
            if ser is not None and ser.is_open:
                ser.close()
            ser = None # Reset the serial object
            latest_lora_data = "Hardware Disconnected"
            print(f"Hardware disconnected from {SERIAL_PORT}: {e}")
            socketio.emit('hardware_status', {'status': 'Disconnected', 'data': latest_lora_data})
            time.sleep(2) # Wait 2 seconds before trying to reconnect
        
        time.sleep(0.1)

    # Clean up when the thread stops
    if ser is not None and ser.is_open:
        ser.close()
    print("Serial reader thread stopped.")


# =================================================================
# EMAIL WORKER
# =================================================================
def email_worker():
    print("Email worker started.")
    while True:
        task = email_queue.get()
        if task is None:
            break

        subject, body, image_data = task
        print("Worker thread received task. Sending email...")

        try:
            msg = MIMEMultipart()
            msg['Subject'] = subject
            msg['From'] = SENDER_EMAIL
            msg['To'] = RECIPIENT_EMAIL
            
            msg.attach(MIMEText(body, 'plain'))

            if image_data:
                img = MIMEImage(image_data, name='detection_alert.jpg')
                img.add_header('Content-Disposition', 'attachment', filename='detection_alert.jpg')
                msg.attach(img)

            with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
                server.login(SENDER_EMAIL, SENDER_PASSWORD)
                server.sendmail(SENDER_EMAIL, RECIPIENT_EMAIL, msg.as_string())
            
            print("Alert email sent successfully!")
        except Exception as e:
            print(f"Error sending email from worker: {e}")
        finally:
            email_queue.task_done()
    print("Email worker finished.")

# =================================================================
# VIDEO STREAM THREAD (WITH DETECTION DATA EMIT)
# =================================================================
def video_stream_thread():
    """A background thread to capture video and send it to the frontend."""
    global camera, is_running, last_email_time, latest_lora_data
    camera = cv2.VideoCapture(video_source)
    if not camera.isOpened():
        print("Error: Could not open video source.")
        return

    print("Video stream thread started.")

    while is_running:
        ret, frame = camera.read()
        if not ret:
            break

        results = yolo_model.track(frame, imgsz=320, conf=0.5, verbose=False)
        person_detected = False
        annotated_frame = frame
        
        # <<< MODIFICATION START: Extract and Send Detection Data >>>
        detection_data_to_send = []
        # <<< MODIFICATION END: Extract and Send Detection Data >>>

        for r in results:
            annotated_frame = r.plot()
            if 0 in r.boxes.cls.tolist(): # 0 is the class ID for 'person' in COCO dataset
                person_detected = True

            # <<< MODIFICATION START: Extract and Send Detection Data >>>
            # Get class names from the model
            names = r.names
            # Iterate over each detected box
            for box in r.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                detection_data_to_send.append({
                    'class_name': names[class_id],
                    'confidence': confidence
                })
        
        # Emit the structured detection data to the frontend
        if detection_data_to_send:
            socketio.emit('detection_data', detection_data_to_send)
        # <<< MODIFICATION END: Extract and Send Detection Data >>>

        # Email logic (remains the same)
        if person_detected and (time.time() - last_email_time) > EMAIL_INTERVAL_SECONDS:
            print("Person detected, preparing email...")
            
            email_body = (
                "A person has been detected by the camera.\n\n"
                "--- Hardware Sensor Report ---\n"
                f"{latest_lora_data}\n"
                "--------------------------\n\n"
                "See the attached image for details."
            )

            is_success, buffer = cv2.imencode(".jpg", annotated_frame)
            if is_success:
                email_queue.put(
                    ("TrackVision Alert: Person Detected!", email_body, buffer.tobytes())
                )
                last_email_time = time.time()
        
        # Video frame streaming (remains the same)
        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        if ret:
            socketio.emit('video_frame', buffer.tobytes())

    camera.release()
    print("Video stream thread stopped.")

# =================================================================
# FLASK ROUTES AND SOCKETIO EVENTS
# =================================================================
@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        if request.form['username'] == VALID_USERNAME and request.form['password'] == VALID_PASSWORD:
            session['logged_in'] = True
            return redirect(url_for('index'))
        else:
            error = 'Invalid credentials. Please try again.'
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    return redirect(url_for('login'))

@app.route('/')
def index():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('index.html')

@socketio.on('connect')
def on_connect():
    if not session.get('logged_in'): return False 
    print('Client connected.')

@socketio.on('disconnect')
def on_disconnect():
    print('Client disconnected.')

@socketio.on('start_stream')
def on_start_stream():
    """Starts the video, email, and serial reader threads."""
    if not session.get('logged_in'): return
    global is_running
    if not is_running:
        is_running = True
        print('Starting all threads...')
        
        threading.Thread(target=video_stream_thread, daemon=True).start()
        threading.Thread(target=email_worker, daemon=True).start()
        threading.Thread(target=serial_reader_thread, daemon=True).start()

@socketio.on('stop_stream')
def on_stop_stream():
    """Stops all background threads."""
    if not session.get('logged_in'): return
    global is_running
    if is_running:
        is_running = False
        print('Stopping all threads...')
        email_queue.put(None)

if __name__ == '__main__':
    socketio.run(app, debug=True, allow_unsafe_werkzeug=True)