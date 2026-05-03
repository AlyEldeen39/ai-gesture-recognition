import cv2
import mediapipe as mp  # type: ignore[import-untyped]

from mouse_controller import MouseController
from util import HandAnalyzer


def getPinchedFinger(ha: HandAnalyzer) -> str | None:
    for finger in ha.all_fingers:
        if finger == ha.thumb:
            continue

        if ha.is_pinched(finger):
            return finger.name
    return None


mp_hands = mp.solutions.hands
mp_drawings = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.7)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Failed to Start Up the Camera!")
    exit()

hand_analyzer: HandAnalyzer | None = None
mouse = MouseController()

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to Capture Frame!")
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    frame_h, frame_w, _ = frame.shape
    margin_x, margin_y = mouse.get_touchpad_margins()

    cv2.rectangle(
        frame,
        (margin_x, margin_y),
        (frame_w - margin_x, frame_h - margin_y),
        (255, 0, 255),
        2,
    )

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            mp_drawings.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            hand_analyzer = HandAnalyzer(hand_landmarks.landmark)

            hand_label = handedness.classification[0].label

            if hand_label == "Right":
                if hand_analyzer.is_pointing():
                    index_x, index_y = hand_analyzer.get_coords(hand_analyzer.index.tip)
                    mouse.move_cursor(index_x, index_y, frame_w, frame_h)
                    cv2.putText(
                        frame,
                        "Right: Moving Cursor",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 0, 0),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "Right: PAUSED (Clutch)",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 165, 255),
                        2,
                    )

            elif hand_label == "Left":
                is_index_pinched = hand_analyzer.is_pinched(hand_analyzer.index)
                mouse.handle_click(is_index_pinched)

                is_pinky_pinched = hand_analyzer.is_pinched(hand_analyzer.pinky)
                _, wrist_y = hand_analyzer.get_coords(hand_analyzer.thumb.base)
                mouse.handle_scroll(is_pinky_pinched, wrist_y)

                if is_index_pinched:
                    cv2.putText(
                        frame,
                        "Left: CLICKING",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2,
                    )
                elif is_pinky_pinched:
                    cv2.putText(
                        frame,
                        "Left: SCROLLING",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2,
                    )
                else:
                    cv2.putText(
                        frame,
                        "Left: Ready",
                        (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                status_text = "Left: PINCHED!" if is_index_pinched else "Left: Ready"
                color = (0, 255, 0) if is_index_pinched else (0, 0, 255)
                cv2.putText(
                    frame, status_text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2
                )

    cv2.imshow("Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
