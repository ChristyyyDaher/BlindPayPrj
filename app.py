# Webcam application, money counter, offline TTS
from data_prep import LabelMap


WEBCAM_CONFIDENCE_THRESHOLD = 0.50


def crop_banknote(frame):
    """Crop a clearly outlined banknote and perspective-correct it when possible."""
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    x1, x2 = int(w * .20), int(w * .80)
    y1, y2 = int(h * .20), int(h * .80)
    roi = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = roi.shape[0] * roi.shape[1]
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < roi_area * .10:
            continue
        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, .02 * perimeter, True)
        if len(polygon) == 4 and cv2.isContourConvex(polygon):
            corners = polygon.reshape(4, 2)
            box = cv2.minAreaRect(corners.astype("float32"))
            box_w, box_h = box[1]
            if box_w and box_h:
                aspect = max(box_w, box_h) / min(box_w, box_h)
                # Lebanese banknotes are wide rectangles; reject room and face contours.
                if 1.35 <= aspect <= 2.8:
                    candidates.append((area, corners))
    if not candidates:
        return roi
    points = max(candidates, key=lambda item: item[0])[1].astype("float32")
    sums, diffs = points.sum(axis=1), np.diff(points, axis=1).ravel()
    ordered = np.array([points[np.argmin(sums)], points[np.argmin(diffs)],
                        points[np.argmax(sums)], points[np.argmax(diffs)]], dtype="float32")
    tl, tr, br, bl = ordered
    width = int(max(np.linalg.norm(br-bl), np.linalg.norm(tr-tl)))
    height = int(max(np.linalg.norm(tr-br), np.linalg.norm(tl-bl)))
    if width < 2 or height < 2:
        return roi
    target = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], dtype="float32")
    transform = cv2.getPerspectiveTransform(ordered, target)
    crop = cv2.warpPerspective(roi, transform, (width, height))
    # Add a small border so edge details remain visible without bringing the full scene back.
    margin_x, margin_y = max(1, int(width * .04)), max(1, int(height * .06))
    return cv2.copyMakeBorder(crop, margin_y, margin_y, margin_x, margin_x,
                              cv2.BORDER_REPLICATE)

class MoneyCounter:
    """Count stable banknote predictions, then require a clear empty view."""

    def __init__(self, stable_frames=4, clear_frames=4, require_confirmation=False):
        if stable_frames < 1 or clear_frames < 1:
            raise ValueError("Frame counts must be positive.")
        self.__stable_frames = stable_frames
        self.__clear_frames = clear_frames
        self.__require_confirmation = require_confirmation
        self.__labels = LabelMap()
        self.reset()

    def reset(self):
        """Reset totals but require a clear view before accepting another note."""
        self.__totals = {"USD": 0, "LBP": 0}
        self.__candidate = None
        self.__streak = 0
        self.__clear = 0
        self.__locked = True

    def totals(self):
        """Return a copy of the per-currency totals."""
        return dict(self.__totals)

    def is_locked(self):
        """Return whether the counter is waiting for the note to leave."""
        return self.__locked

    def observe(self, prediction):
        """Accept a confident class name or None for unsure; return newly counted note."""
        if prediction is None:
            self.__candidate = None
            self.__streak = 0
            self.__clear = 0
            return None
        if prediction == "NO_BANKNOTE":
            self.__clear += 1
            self.__candidate = None
            self.__streak = 0
            if self.__clear >= self.__clear_frames:
                self.__locked = False
            return None
        self.__clear = 0
        if self.__locked:
            return None
        if prediction == self.__candidate:
            self.__streak += 1
        else:
            self.__candidate = prediction
            self.__streak = 1
        if self.__streak >= self.__stable_frames:
            currency, value = self.__labels.info(prediction)
            if not self.__require_confirmation:
                self.__totals[currency] += value
            self.__locked = True
            self.__candidate = None
            self.__streak = 0
            return currency, value
        return None

    def confirm(self, note):
        """Add a recognized note after explicit user confirmation."""
        currency, value = note
        if currency not in self.__totals or not isinstance(value, int) or value <= 0:
            raise ValueError("Invalid banknote result.")
        self.__totals[currency] += value


class Announcer:
    """Announce through offline pyttsx3, with a text fallback."""

    def __init__(self, enabled=True):
        self.__engine = None
        if enabled:
            try:
                import pyttsx3
                self.__engine = pyttsx3.init()
                self.__engine.setProperty("rate", 165)
            except Exception as error:
                print("Voice unavailable:", error)

    def say(self, message):
        """Print the message, then speak it if speech is available."""
        print(message, flush=True)
        if self.__engine is not None:
            try:
                self.__engine.say(message)
                self.__engine.runAndWait()
            except Exception as error:
                print("Speech failed:", error)

    def announce_note(self, currency, value):
        """Announce a newly counted banknote."""
        unit = "US dollars" if currency == "USD" else "Lebanese pounds"
        self.say(f"Counted {value:,} {unit}.")

    def announce_totals(self, totals):
        """Speak the separate running totals."""
        self.say(f"Total {totals['USD']:,} US dollars and "
                 f"{totals['LBP']:,} Lebanese pounds.")

    def close(self):
        """Release the speech engine if started."""
        if self.__engine is not None:
            self.__engine.stop()


class BlindPayApp:
    """Load final model and classify new webcam or uploaded images."""

    def __init__(self, checkpoint, speech=True, stable_frames=4, clear_frames=4):
        import torch
        from models import NetworkModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.__model, self.__package = NetworkModel.load(checkpoint, device)
        self.__labels = LabelMap()
        self.__counter = MoneyCounter(stable_frames, clear_frames)
        self.__announcer = Announcer(speech)

    def __predict(self, image):
        """Return confident label (or None), plus softmax confidence."""
        from dataset import load_tensor
        x = load_tensor(image, self.__package["image_size"]).unsqueeze(0)
        scores = self.__model.predict_scores(x)
        confidence, idx = scores.softmax(dim=1).max(dim=1)
        value = float(confidence.item())
        name = self.__labels.name(int(idx.item()))
        return (name if value >= self.__package["threshold"] else None), value

    def photo(self, path):
        """One image classification, no automatic running total."""
        try:
            name, conf = self.__predict(path)
            if name is None:
                self.__announcer.say("Not sure, try again.")
            elif name == "NO_BANKNOTE":
                self.__announcer.say("No banknote detected.")
            else:
                currency, value = self.__labels.info(name)
                self.__announcer.say(f"Detected {value:,} {currency}.")
            print(f"Confidence {conf:.1%}; student prototype, verify results.")
        finally:
            self.__announcer.close()

    def webcam(self, camera=0):
        """Show live predictions and count only after stable frames."""
        import cv2
        from PIL import Image
        cap = cv2.VideoCapture(camera)
        if not cap.isOpened():
            cap.release()
            self.__announcer.close()
            raise RuntimeError("Camera cannot open. Try another index or the photo command.")
        self.__announcer.say("BlindPay started. Show an empty view first, then one banknote.")
        last_status = None
        seen_status = 0
        spoken_status = None
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                h, w = frame.shape[:2]
                x1, x2 = int(w * .10), int(w * .90)
                y1, y2 = int(h * .25), int(h * .75)
                roi = crop_banknote(frame)
                rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                name, confidence = self.__predict(Image.fromarray(rgb))
                newly_counted = self.__counter.observe(name)
                if newly_counted:
                    self.__announcer.announce_note(*newly_counted)
                # Speak uncertainty once per sustained uncertain episode.
                status = "unsure" if name is None else ("empty" if name=="NO_BANKNOTE" else "note")
                seen_status = seen_status + 1 if status == last_status else 1
                last_status = status
                if seen_status >= 4 and spoken_status != status:
                    if status == "unsure":
                        self.__announcer.say("Not sure, try again.")
                    elif status == "empty":
                        self.__announcer.say("No banknote detected.")
                    spoken_status = status
                totals = self.__counter.totals()
                lines = [f"Prediction: {name or 'NOT SURE'}  {confidence:.1%}",
                         f"USD {totals['USD']:,} | LBP {totals['LBP']:,}",
                         "Remove note / show clear view" if self.__counter.is_locked()
                         else "Ready for one note",
                         "T: speak total  R: reset  Q: quit | STUDENT PROTOTYPE"]
                for i, line in enumerate(lines):
                    y = 30 + 29*i
                    cv2.putText(frame, line, (10,y), cv2.FONT_HERSHEY_SIMPLEX, .57, (0,0,0), 4, cv2.LINE_AA)
                    cv2.putText(frame, line, (10,y), cv2.FONT_HERSHEY_SIMPLEX, .57, (255,255,255), 1, cv2.LINE_AA)
                cv2.imshow("BlindPay", frame)
                key = cv2.waitKey(1) & 0xFF
                # OpenCV receives keyboard input only while its window is focused.
                # Normalize letters so either uppercase or lowercase works.
                if 0 <= key <= 255:
                    key = ord(chr(key).lower())
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    self.__counter.reset()
                    self.__announcer.say("Totals reset. Show an empty view.")
                if key == ord("t"):
                    self.__announcer.announce_totals(self.__counter.totals())
        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.__announcer.close()
