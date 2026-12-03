import streamlit as st
import cv2
import mediapipe as mp
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av

st.title("AI Live Face Detection")
st.write("MediaPipe + OpenCV + Streamlit")

mp_face = mp.solutions.face_detection

class FaceDetector(VideoProcessorBase):

    def __init__(self):
        self.detector = mp_face.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.5
        )

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = self.detector.process(rgb)

        count = 0

        if result.detections:

            for d in result.detections:

                count += 1

                box = d.location_data.relative_bounding_box

                h, w, _ = img.shape

                x = max(0, int(box.xmin * w))
                y = max(0, int(box.ymin * h))

                x2 = min(w, int((box.xmin + box.width) * w))
                y2 = min(h, int((box.ymin + box.height) * h))

                cv2.rectangle(
                    img, (x, y), (x2, y2),
                    (0, 255, 0), 2
                )

        cv2.putText(
            img,
            f"Faces: {count}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        return av.VideoFrame.from_ndarray(
            img, format="bgr24"
        )


webrtc_streamer(
    key="face-detection",
    video_processor_factory=FaceDetector,
    media_stream_constraints={
        "video": True,
        "audio": False
    },
    async_processing=True
)
