import numpy as np
import pyautogui as pya  # type: ignore[import-untyped]


class MouseController:
    def __init__(self):
        pya.FAILSAFE = False
        pya.PAUSE = 0

        self.margin_x, self.margin_y = 100, 100
        self.screen_w, self.screen_h = pya.size()
        self.is_prev_pinched = False
        self.prev_x, self.prev_y = 0, 0
        self.smooth_x, self.smooth_y = 0, 0
        self.smoothing = 0.5
        self.is_scrolling = False
        self.scroll_start_y = 0

    def get_touchpad_margins(self):
        return self.margin_x, self.margin_y

    def move_cursor(self, x_norm, y_norm, frame_w, frame_h):

        cam_x = x_norm * frame_w
        cam_y = y_norm * frame_h

        margin_x, margin_y = 100, 100

        target_x = np.interp(cam_x, (margin_x, frame_w - margin_x), (0, self.screen_w))
        target_y = np.interp(cam_y, (margin_y, frame_h - margin_y), (0, self.screen_h))

        target_x, target_y = int(target_x), int(target_y)

        self.smooth_x = self.smooth_x + (self.smoothing * (target_x - self.smooth_x))
        self.smooth_y = self.smooth_y + (self.smoothing * (target_y - self.smooth_y))
        pya.moveTo(int(self.smooth_x), int(self.smooth_y))

    def handle_click(self, is_pinched):
        if is_pinched and not self.is_prev_pinched:
            pya.click()
        self.is_prev_pinched = is_pinched

    def handle_scroll(self, is_pinky_pinched, y_norm):
        if is_pinky_pinched:
            if not self.is_scrolling:
                self.is_scrolling = True
                self.scroll_start_y = y_norm
            else:
                delta_y = y_norm - self.scroll_start_y
                if abs(delta_y) > 0.05:
                    pya.scroll(int(-delta_y * 5000))
                    self.scroll_start_y = y_norm
        else:
            self.is_scrolling = False
