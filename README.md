# 06-2--1-
import cv2
import numpy as np


class LineFollower:
    def __init__(
        self,
        base_speed=170.0,
        kp=0.22,
        kd=0.40,
        min_speed=0.0,
        max_speed=255.0,
        debug=True
    ):
        self.base_speed = base_speed
        self.kp = kp
        self.kd = kd
        self.min_speed = min_speed
        self.max_speed = max_speed
        self.prev_error = 0.0
        self.debug = debug

    @staticmethod
    def clamp(value, vmin, vmax):
        return max(vmin, min(vmax, value))

    def detect_line(self, frame):
        h, w = frame.shape[:2]
        vis = frame.copy()

        roi_y1 = int(h * 0.55)
        roi = frame[roi_y1:h, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)

        _, mask = cv2.threshold(blur, 100, 255, cv2.THRESH_BINARY_INV)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return 0.0, vis, False

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)

        if area < 500:
            return 0.0, vis, False

        M = cv2.moments(cnt)
        if M["m00"] == 0:
            return 0.0, vis, False

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

        center_x = w // 2
        error_px = cx - center_x
        error_norm = error_px / (w / 2.0)

        if self.debug:
            cnt_shifted = cnt.copy()
            cnt_shifted[:, 0, 1] += roi_y1

            cv2.drawContours(vis, [cnt_shifted], -1, (0, 255, 0), 2)
            cv2.circle(vis, (cx, cy + roi_y1), 6, (0, 0, 255), -1)
            cv2.line(vis, (center_x, 0), (center_x, h), (255, 0, 0), 2)

            cv2.putText(
                vis,
                f"error={error_norm:.3f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2
            )

        return error_norm, vis, True

    def compute_speeds(self, error):
        d_error = error - self.prev_error
        self.prev_error = error

        control = self.kp * error + self.kd * d_error

        left_speed = self.base_speed + control * self.base_speed
        right_speed = self.base_speed - control * self.base_speed

        left_speed = self.clamp(left_speed, self.min_speed, self.max_speed)
        right_speed = self.clamp(right_speed, self.min_speed, self.max_speed)

        return left_speed, right_speed


def save_log(log_path, speeds):
    with open(log_path, "w", encoding="utf-8") as f:
        for frame_num, (left, right) in enumerate(speeds, start=1):
            left_i = int(round(left))
            right_i = int(round(right))
            f.write(f"{frame_num} {left_i} {right_i}\n")


def process_video(video_path, output_log="user.txt", output_video="debug.avi"):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Frames: {total_frames}, FPS: {fps}, Size: {w}x{h}")

    follower = LineFollower(
        base_speed=170.0,
        kp=0.22,
        kd=0.40,
        min_speed=0.0,
        max_speed=255.0,
        debug=True
    )

    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps if fps > 0 else 20.0,
        (w, h)
    )

    speeds = []
    last_left = follower.base_speed
    last_right = follower.base_speed
    frame_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        error, vis, found = follower.detect_line(frame)

        if found:
            left_speed, right_speed = follower.compute_speeds(error)
            last_left, last_right = left_speed, right_speed
        else:
            left_speed, right_speed = last_left, last_right

        speeds.append((left_speed, right_speed))

        cv2.putText(
            vis,
            f"L={int(round(left_speed))} R={int(round(right_speed))}",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 0, 255),
            2
        )

        cv2.putText(
            vis,
            f"frame={frame_id + 1}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 128, 255),
            2
        )

        writer.write(vis)
        frame_id += 1

    cap.release()
    writer.release()

    save_log(output_log, speeds)

    print(f"Log saved: {output_log}")
    print(f"Debug video saved: {output_video}")
    print(f"Lines written: {len(speeds)}")


if __name__ == "__main__":
    video_path = r"C:\Users\GIA\Desktop\day1 расп\Day1\TraficControl\for_pub\robot_2026-03-13_11-11-07.avi"
    process_video(
        video_path=video_path,
        output_log="robot_logs.txt",
        output_video="debug.avi"
    )
