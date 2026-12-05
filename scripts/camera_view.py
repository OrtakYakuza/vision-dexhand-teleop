"""Show live camera image in a window. Press q to quit."""

import time

import cv2
import mediapipe as mp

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

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV stores colors as BGR, MediaPipe wants RGB
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)  # wrap it in MediaPipes image type
    timestamp_ms = int(time.monotonic() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)  # find the hand
    # print("hands found:", len(result.hand_landmarks))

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
