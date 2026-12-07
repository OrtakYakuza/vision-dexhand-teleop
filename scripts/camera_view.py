"""Show live camera image in a window. Press q to quit

now we have this camera view file which opens camera takes picture,
applies mediapipe and streams us live ouput. 
The idea is that we now make a mediapipe_tracker.py file which takes frame object from camera view 
feeds it into mediapipe_tracker.py where we apply media pipe logic and turn output into handobservation 
which we then pass back to camera_view to watch and to retargeter for data"""


import time

import cv2
import mediapipe as mp
import numpy as np

from tracking.types import Frame

cap = cv2.VideoCapture(0)  # 0 = built-in camera
if not cap.isOpened():
    raise RuntimeError("Could not open the camera")

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path="models/hand_landmarker.task"),  # which model file
    running_mode=mp.tasks.vision.RunningMode.VIDEO,  # live video, not single photos
    num_hands=1,  # look for one hand
)
landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)  # create the hand finder

while True:
    ok, image = cap.read()  # grab one picture

    if not ok:
        print("Could not read from the camera")
        continue

    rgb = np.asarray(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB), dtype=np.uint8
    )  # OpenCV stores colors as BGR, MediaPipe wants RGB
    # convert to what is defined by frame layer
    frame = Frame(image=rgb, timestamp=time.monotonic())
    # wrap it in MediaPipes image type
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame.image)
    result = landmarker.detect_for_video(mp_image, int(frame.timestamp * 1000))  # find the hand

    for hand in result.hand_landmarks:
        mp.tasks.vision.drawing_utils.draw_landmarks(
            image, hand, mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
        )  # draw the 21 points, plus lines connecting them

    cv2.imshow("camera", image)  # show it in window called "camera"

    if cv2.waitKey(1) == ord("q"):  # stop on q
        break

cap.release()
landmarker.close()
cv2.destroyAllWindows()
