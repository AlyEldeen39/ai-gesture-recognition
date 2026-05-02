import cv2
import mediapipe as mp  # type: ignore[import-untyped]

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

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to Capture Frame!")
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawings.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            hand_analyzer = HandAnalyzer(hand_landmarks.landmark)

    isIndexPinched = (
        hand_analyzer.is_pinched(hand_analyzer.index) if hand_analyzer else False
    )

    if hand_analyzer and (finger := getPinchedFinger(hand_analyzer)):
        cv2.putText(
            frame,
            "Pinching " + finger.capitalize(),
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    cv2.imshow("Camera Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
