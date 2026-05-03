from dataclasses import dataclass
from enum import IntEnum, Enum
from typing import Tuple

import numpy as np


class Point(IntEnum):
    WRIST = 0

    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4

    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8

    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12

    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16

    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


@dataclass
class Finger:
    name: str
    joints: Tuple[Point, Point, Point, Point]

    @property
    def base(self) -> Point:
        return self.joints[0]

    @property
    def primary_hinge(self) -> Point:
        return self.joints[1]

    @property
    def secondary_hinge(self) -> Point:
        return self.joints[2]

    @property
    def tip(self) -> Point:
        return self.joints[3]


class BendState(Enum):
    STRAIGHT = "STRAIGHT"
    SLIGHTLY_BENT = "SLIGHTLY_BENT"
    NINETY_DEGREE = "NINETY_DEGREE"
    CURLED = "CURLED"
    UNKNOWN = "UNKNOWN"


class HandAnalyzer:
    def __init__(self, landmarks):
        self.landmarks = landmarks

        self.thumb = Finger(
            "Thumb", (Point.THUMB_CMC, Point.THUMB_MCP, Point.THUMB_IP, Point.THUMB_TIP)
        )
        self.index = Finger(
            "Index",
            (Point.INDEX_MCP, Point.INDEX_PIP, Point.INDEX_DIP, Point.INDEX_TIP),
        )
        self.middle = Finger(
            "Middle",
            (Point.MIDDLE_MCP, Point.MIDDLE_PIP, Point.MIDDLE_DIP, Point.MIDDLE_TIP),
        )
        self.ring = Finger(
            "Ring", (Point.RING_MCP, Point.RING_PIP, Point.RING_DIP, Point.RING_TIP)
        )
        self.pinky = Finger(
            "Pinky",
            (Point.PINKY_MCP, Point.PINKY_PIP, Point.PINKY_DIP, Point.PINKY_TIP),
        )

        self.all_fingers = [self.thumb, self.index, self.middle, self.ring, self.pinky]

    def get_coords(self, point: Point):
        landmark = self.landmarks[point]
        return landmark.x, landmark.y

    def calc_angle(self, p1: Point, p2: Point, p3: Point) -> float:
        a, b, c = self.get_coords(p1), self.get_coords(p2), self.get_coords(p3)
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(
            a[1] - b[1], a[0] - b[0]
        )
        angle = np.abs(np.degrees(radians))
        return 360 - angle if angle > 180.0 else angle

    def calc_distance(self, p1: Point, p2: Point) -> float:
        x1, y1 = self.get_coords(p1)
        x2, y2 = self.get_coords(p2)
        dist = np.hypot(x2 - x1, y2 - y1)
        return np.interp(dist, [0, 1], [0, 1000])

    def get_bend_state(self, finger: Finger) -> BendState:
        angle = self.calc_angle(
            finger.base, finger.primary_hinge, finger.secondary_hinge
        )

        if angle > 160:
            return BendState.STRAIGHT
        elif 120 < angle <= 160:
            return BendState.SLIGHTLY_BENT
        elif 70 < angle <= 120:
            return BendState.NINETY_DEGREE
        else:
            return BendState.CURLED

    def get_tip_distance(self, f1: Finger, f2: Finger) -> float:
        return self.calc_distance(f1.tip, f2.tip)

    def is_pinched(self, finger: Finger, threshold=40.0) -> bool:
        dist = self.get_tip_distance(finger, self.thumb)
        return dist < threshold

    def is_pointing(self) -> bool:
        index_up = self.get_bend_state(self.index) in [
            BendState.STRAIGHT,
            BendState.SLIGHTLY_BENT,
        ]

        middle_down = self.get_bend_state(self.middle) in [
            BendState.CURLED,
            BendState.NINETY_DEGREE,
        ]
        ring_down = self.get_bend_state(self.ring) in [
            BendState.CURLED,
            BendState.NINETY_DEGREE,
        ]
        pinky_down = self.get_bend_state(self.pinky) in [
            BendState.CURLED,
            BendState.NINETY_DEGREE,
        ]

        return index_up and middle_down and ring_down and pinky_down
