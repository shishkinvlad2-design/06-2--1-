# 06-2--1-
import os
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np

# ===== Попытка подключить PIL для нормального русского текста =====
try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False



VIDEO_PATH = r"C:\Users\GIA\Desktop\Day2\Wherehaus\robot_2026-03-13_13-29-26.avi"

SAVE_RESULT = True
OUTPUT_VIDEO_PATH = r"C:\Users\GIA\result_video_fixed.mp4"

SHOW_VIDEO = True


CLASS_NAMES_RU: Dict[int, str] = {
    1: "Пожаротушение",
    2: "Наводнение",
    3: "Неотложная помощь",
    4: "Техногенная авария",
}

CLASS_NAMES_ASCII: Dict[int, str] = {
    1: "Fire",
    2: "Flood",
    3: "First Aid",
    4: "Accident",
}

BOX_COLORS: Dict[int, Tuple[int, int, int]] = {
    1: (0, 0, 255),      # красный
    2: (255, 0, 0),      # синий
    3: (0, 140, 255),    # оранжевый
    4: (0, 255, 255),    # жёлтый
}
HSV_RANGES: Dict[int, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    1: [((0, 140, 90), (8, 255, 255)), ((172, 140, 90), (179, 255, 255))],  # красный
    2: [((100, 120, 70), (130, 255, 255))],                                  # синий
    3: [((10, 150, 120), (20, 255, 255))],                                   # оранжевый
    4: [((21, 120, 100), (35, 255, 255))],                                   # жёлтый
}


@dataclass
class Detection:
    cls_id: int
    bbox: Tuple[int, int, int, int]
    area: int
    score: float


def find_font_path() -> str:
    candidates = [
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return ""


FONT_PATH = find_font_path()


def draw_text_pil(
    image_bgr: np.ndarray,
    text: str,
    position: Tuple[int, int],
    text_color=(255, 255, 255),
    bg_color=None,
    font_size=22,
) -> np.ndarray:
    if not PIL_AVAILABLE or not FONT_PATH:
        return image_bgr

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(image_rgb)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(FONT_PATH, font_size)

    x, y = position
    bbox = draw.textbbox((x, y), text, font=font)

    if bg_color is not None:
        bg_rgb = (bg_color[2], bg_color[1], bg_color[0])
        draw.rectangle(bbox, fill=bg_rgb)

    text_rgb = (text_color[2], text_color[1], text_color[0])
    draw.text((x, y), text, font=font, fill=text_rgb)

    result_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return result_bgr


class WarehouseDetector:
    def __init__(self, stop_frames: int = 5):
        self.stop_frames = stop_frames
        self.target_counter = 0

    @staticmethod
    def build_mask(hsv: np.ndarray, cls_id: int) -> np.ndarray:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)

        for lower, upper in HSV_RANGES[cls_id]:
            lower_np = np.array(lower, dtype=np.uint8)
            upper_np = np.array(upper, dtype=np.uint8)
            mask |= cv2.inRange(hsv, lower_np, upper_np)

        kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        kernel_mid = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_mid, iterations=2)
        return mask

    @staticmethod
    def nms(detections: List[Detection], iou_thr: float = 0.25) -> List[Detection]:
        if not detections:
            return []

        boxes = np.array([d.bbox for d in detections], dtype=np.float32)
        scores = np.array([d.score for d in detections], dtype=np.float32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []

        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            inds = np.where(iou <= iou_thr)[0]
            order = order[inds + 1]

        return [detections[i] for i in keep]

    @staticmethod
    def is_good_candidate(
        frame_bgr: np.ndarray,
        frame_hsv: np.ndarray,
        color_mask: np.ndarray,
        cnt: np.ndarray,
    ) -> Tuple[bool, Tuple[int, int, int, int], float, int]:
        area = cv2.contourArea(cnt)
        if area < 180:
            return False, (0, 0, 0, 0), 0.0, 0

        x, y, w, h = cv2.boundingRect(cnt)
        if w < 16 or h < 16:
            return False, (0, 0, 0, 0), 0.0, 0

        aspect = w / float(h)
        rect_area = w * h
        if rect_area < 220:
            return False, (0, 0, 0, 0), 0.0, 0

        if not (0.60 <= aspect <= 1.30):
            return False, (0, 0, 0, 0), 0.0, 0

        hull = cv2.convexHull(cnt)
        hull_area = cv2.contourArea(hull) + 1e-6
        solidity = area / hull_area
        fill_ratio = area / float(rect_area + 1e-6)

        if solidity < 0.82:
            return False, (0, 0, 0, 0), 0.0, 0

        if fill_ratio < 0.45:
            return False, (0, 0, 0, 0), 0.0, 0

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
        if len(approx) < 4 or len(approx) > 8:
            return False, (0, 0, 0, 0), 0.0, 0

        roi_bgr = frame_bgr[y:y + h, x:x + w]
        roi_hsv = frame_hsv[y:y + h, x:x + w]
        roi_mask = color_mask[y:y + h, x:x + w]

        if roi_bgr.size == 0:
            return False, (0, 0, 0, 0), 0.0, 0

        color_ratio = cv2.countNonZero(roi_mask) / float(rect_area)
        if not (0.35 <= color_ratio <= 0.92):
            return False, (0, 0, 0, 0), 0.0, 0

        white_mask = cv2.inRange(roi_hsv, (0, 0, 160), (179, 95, 255))
        white_ratio = cv2.countNonZero(white_mask) / float(rect_area)
        if not (0.02 <= white_ratio <= 0.40):
            return False, (0, 0, 0, 0), 0.0, 0

        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        border_mask = np.zeros((h, w), dtype=np.uint8)
        t = max(2, int(min(h, w) * 0.12))

        border_mask[:t, :] = 255
        border_mask[-t:, :] = 255
        border_mask[:, :t] = 255
        border_mask[:, -t:] = 255

        dark_mask = cv2.inRange(gray, 0, 110)
        dark_border_ratio = cv2.countNonZero(cv2.bitwise_and(dark_mask, border_mask)) / float(
            cv2.countNonZero(border_mask) + 1e-6
        )
        if dark_border_ratio < 0.03:
            return False, (0, 0, 0, 0), 0.0, 0

        edges = cv2.Canny(gray, 60, 140)
        edge_ratio = cv2.countNonZero(edges) / float(rect_area)
        if not (0.01 <= edge_ratio <= 0.28):
            return False, (0, 0, 0, 0), 0.0, 0

        score = rect_area + 800 * white_ratio + 500 * dark_border_ratio
        return True, (x, y, x + w, y + h), score, rect_area

    def detect(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_img, w_img = frame.shape[:2]
        img_area = h_img * w_img

        detections: List[Detection] = []

        for cls_id in range(1, 5):
            mask = self.build_mask(hsv, cls_id)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for cnt in contours:
                ok, bbox, score, rect_area = self.is_good_candidate(frame, hsv, mask, cnt)
                if not ok:
                    continue

                x1, y1, x2, y2 = bbox

                if rect_area > img_area * 0.18:
                    continue

                if x1 <= 1 or y1 <= 1 or x2 >= w_img - 2 or y2 >= h_img - 2:
                    continue

                pad = 2
                x1 = max(0, x1 - pad)
                y1 = max(0, y1 - pad)
                x2 = min(w_img - 1, x2 + pad)
                y2 = min(h_img - 1, y2 + pad)

                detections.append(
                    Detection(
                        cls_id=cls_id,
                        bbox=(x1, y1, x2, y2),
                        area=rect_area,
                        score=float(score),
                    )
                )

        grouped: Dict[int, List[Detection]] = defaultdict(list)
        for det in detections:
            grouped[det.cls_id].append(det)

        final_dets: List[Detection] = []
        for cls_id, dets in grouped.items():
            final_dets.extend(self.nms(dets, iou_thr=0.20))

        final_dets.sort(key=lambda d: d.area, reverse=True)
        return final_dets

    def should_stop(self, det: Detection, frame_shape: Tuple[int, int, int], target_cls: int) -> bool:
        if det.cls_id != target_cls:
            return False

        h_img, w_img = frame_shape[:2]
        x1, y1, x2, y2 = det.bbox
        bw = x2 - x1
        bh = y2 - y1
        cx = (x1 + x2) / 2.0

        big_enough = (bh >= 0.12 * h_img) or (bw * bh >= 0.018 * h_img * w_img)
        near_center = abs(cx - w_img / 2) <= 0.38 * w_img

        return big_enough and near_center

    def draw_label(self, image: np.ndarray, x: int, y: int, text_ru: str, text_ascii: str, color):
        if PIL_AVAILABLE and FONT_PATH:
            return draw_text_pil(
                image,
                text_ru,
                (x, max(0, y - 28)),
                text_color=(255, 255, 255),
                bg_color=color,
                font_size=20,
            )
        else:
            cv2.rectangle(image, (x, max(0, y - 24)), (x + 180, y), color, -1)
            cv2.putText(
                image,
                text_ascii,
                (x + 4, max(16, y - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            return image

    def draw(self, frame: np.ndarray, detections: List[Detection], target_cls: int) -> np.ndarray:
        out = frame.copy()
        stop_now = False

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = BOX_COLORS[det.cls_id]

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

            ru_label = f"{det.cls_id}: {CLASS_NAMES_RU[det.cls_id]}"
            ascii_label = f"{det.cls_id}: {CLASS_NAMES_ASCII[det.cls_id]}"
            out = self.draw_label(out, x1, y1, ru_label, ascii_label, color)

            if self.should_stop(det, out.shape, target_cls):
                stop_now = True

        if stop_now:
            self.target_counter += 1
        else:
            self.target_counter = 0

        target_ru = f"Ищем склад: {target_cls} - {CLASS_NAMES_RU[target_cls]}"
        target_ascii = f"Target: {target_cls} - {CLASS_NAMES_ASCII[target_cls]}"

        if PIL_AVAILABLE and FONT_PATH:
            out = draw_text_pil(out, target_ru, (10, 10), text_color=(255, 255, 255), bg_color=(0, 0, 0), font_size=24)
        else:
            cv2.putText(out, target_ascii, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, target_ascii, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)

        if self.target_counter >= self.stop_frames:
            if PIL_AVAILABLE and FONT_PATH:
                out = draw_text_pil(out, "STOP", (20, 55), text_color=(255, 255, 255), bg_color=(0, 0, 255), font_size=38)
            else:
                cv2.putText(out, "STOP", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (0, 0, 255), 5, cv2.LINE_AA)
                cv2.putText(out, "STOP", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 2, cv2.LINE_AA)

        return out


def read_target_class() -> int:
    while True:
        try:
            value = int(input("Введите номер нужного склада (1-4): ").strip())
            if value in CLASS_NAMES_RU:
                return value
            print("Ошибка: нужно ввести 1, 2, 3 или 4.")
        except ValueError:
            print("Ошибка: введи целое число от 1 до 4.")


def main():
    if not os.path.exists(VIDEO_PATH):
        print("Ошибка: видеофайл не найден.")
        print("Проверь путь:")
        print(VIDEO_PATH)
        return

    target_cls = read_target_class()
    detector = WarehouseDetector(stop_frames=5)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Не удалось открыть видео:")
        print(VIDEO_PATH)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1e-6:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if SAVE_RESULT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (width, height))
        print("Результат будет сохранён сюда:")
        print(OUTPUT_VIDEO_PATH)

    print("Обрабатывается видео:")
    print(VIDEO_PATH)
    if not PIL_AVAILABLE:
        print("PIL не найден: русский текст заменён на английский без вопросительных знаков.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        result_frame = detector.draw(frame, detections, target_cls)

        if writer is not None:
            writer.write(result_frame)

        if SHOW_VIDEO:
            cv2.imshow("Warehouse detector", result_frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break

    cap.release()

    if writer is not None:
        writer.release()

    if SHOW_VIDEO:
        cv2.destroyAllWindows()

    print("Готово.")


if __name__ == "__main__":
    main()
