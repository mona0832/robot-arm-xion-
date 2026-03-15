import cv2
import mediapipe as mp
import math


class VisionProcessor:
    def __init__(self):
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.7
        )

        # Cyberpunk Drawing Specs
        self.landmark_spec = self.mp_draw.DrawingSpec(
            color=(255, 0, 255),  # Magenta
            thickness=2,
            circle_radius=3
        )

        self.connection_spec = self.mp_draw.DrawingSpec(
            color=(0, 255, 255),  # Cyan
            thickness=2
        )

    def process_frame(self, frame):
        """
        Processes a single frame.
        Returns:
            annotated_frame,
            {
                "index": (x, y),
                "thumb": (x, y),
                "pinch": True/False
            }
        OR
            annotated_frame, None (if no hand detected)
        """

        # Flip for natural mirror effect
        frame = cv2.flip(frame, 1)

        # Convert BGR → RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = self.hands.process(rgb_frame)

        h, w, _ = frame.shape

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:

                # Draw cyberpunk skeleton
                self.mp_draw.draw_landmarks(
                    frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.landmark_spec,
                    self.connection_spec
                )

                # Extract index tip (8) and thumb tip (4)
                index_tip = hand_landmarks.landmark[8]
                thumb_tip = hand_landmarks.landmark[4]

                # Convert normalized → pixel coordinates
                ix, iy = int(index_tip.x * w), int(index_tip.y * h)
                tx, ty = int(thumb_tip.x * w), int(thumb_tip.y * h)

                # Calculate pinch distance
                distance = math.hypot(ix - tx, iy - ty)

                # Threshold for pinch detection
                pinch = distance < 40  # Adjust if needed

                data = {
                    "index": (ix, iy),
                    "thumb": (tx, ty),
                    "pinch": pinch
                }

                return frame, data

        # If no hand detected
        return frame, None

    def release(self):
        self.hands.close()