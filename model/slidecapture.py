import cv2
import os
from skimage.metrics import structural_similarity as ssim
import numpy as np

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def has_face(image, min_faces=1):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    return len(faces) >= min_faces


def is_different(img1, img2, threshold=0.97):
    
    img_1_gray = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    img_2_gray = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    score, _ = ssim(img_1_gray, img_2_gray, full=True)
    return score < threshold

def extract_slides(video_path, output_folder, interval=2):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    cap = cv2.VideoCapture(video_path)
    prev_frame = None
    idx=0
    
    while True:
        cap.set(cv2.CAP_PROP_POS_MSEC, idx*interval*1000)  # Set the position in milliseconds   
        ret, frame = cap.read()
        if not ret:
            break
        # if prev_frame is None or (is_different(prev_frame, frame) and not has_face(frame)):
        if prev_frame is None or (is_different(prev_frame, frame)):
            output_path = os.path.join(output_folder, f"slide_{idx}.jpg")
            cv2.imwrite(output_path, frame)
            print(f"Slide saved: {output_path}")
            prev_frame = frame
        idx += 1
    cap.release()