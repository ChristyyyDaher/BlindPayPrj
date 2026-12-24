
import argparse
import tkinter as tk
import time
from pathlib import Path
from queue import Queue
from threading import Thread
from tkinter import filedialog, messagebox

from app import Announcer, MoneyCounter, WEBCAM_CONFIDENCE_THRESHOLD, crop_banknote
from data_prep import LabelMap


NAVY, PANEL, BUTTON = "#101C30", "#1C2C44", "#263851"
YELLOW, WHITE, MUTED = "#FFD84D", "#FFFFFF", "#C8D1DF"
UNITS = {"USD": "US dollars", "LBP": "Lebanese pounds"}
HELP = [
    "Press S to scan. Start with an empty view and wait for ready.",
    "The camera captures the current view and freezes after one second.",
    "Press C to confirm and count, or N to return to live video.",
    "P repeats the last result. T reads both totals. R asks to reset them.",
    "U checks a photo. Press C to add its result once. H repeats this help.",
    "Tab moves between buttons. Enter or space activates them. Q or Escape exits.",
]


class Predictor:
    """Use the same inputs and decision rule as BlindPayApp."""

    def __init__(self, checkpoint):
        import torch
        from models import NetworkModel
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, self.package = NetworkModel.load(checkpoint, device)
        self.labels = LabelMap()
        self.threshold = self.package["threshold"]

    def predict(self, image):
        from dataset import load_tensor
        x = load_tensor(image, self.package["image_size"]).unsqueeze(0)
        scores = self.model.predict_scores(x)
        confidence, index = scores.softmax(dim=1).max(dim=1)
        value = float(confidence.item())
        name = self.labels.name(int(index.item()))
        return (name if value >= self.threshold else None), value


class Voice:
    """Keep blocking speech and the Windows speech engine on one worker."""

    def __init__(self):
        self.jobs = Queue()
        self.status = "Starting voice…"
        self.guidance = ""
        self.closing = False
        self.cancel_help = False
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def unavailable(self, *args, **kwargs):
        self.status = "Voice unavailable • Accessibility limited"

    def run(self):
        # Announcer catches initialization errors, so check the shared engine
        # through pyttsx3's public API and listen for playback errors.
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.connect("error", self.unavailable)
            speaker = Announcer()
            self.status = "Voice ready"
        except Exception as error:
            print("Voice unavailable:", error)
            self.unavailable()
            speaker = Announcer(enabled=False)
        try:
            while True:
                action, args = self.jobs.get()
                if self.closing:
                    break
                if action == "guide" and args[0] != self.guidance:
                    continue
                if self.status == "Voice ready":
                    self.status = "Speaking…"
                if action == "note":
                    speaker.announce_note(*args)
                elif action == "totals":
                    speaker.announce_totals(*args)
                elif action == "help":
                    for line in HELP:
                        if self.closing or self.cancel_help:
                            break
                        speaker.say(line)
                else:
                    speaker.say(*args)
                if self.status == "Speaking…":
                    self.status = "Voice ready"
        finally:
            speaker.close()

    def send(self, action, *args):
        if action != "guide":
            self.cancel_help = action != "help"
        self.jobs.put((action, args))

    def say(self, text):
        self.send("say", text)

    def guide(self, text):
        if text != self.guidance:
            self.guidance = text
            if text:
                self.send("guide", text)

    def close(self):
        self.closing = True
        self.send("stop")


class Interface:
    def __init__(self, root, checkpoint=None, camera=0):
        self.root = root
        self.camera = camera
        self.capture = self.timer = self.last = self.pending_note = None
        self.previous_gray = None
        self.stable_frames = 0
        self.capture_deadline = None
        self.display_confidence = None
        self.display_name = None
        self.counter = MoneyCounter(require_confirmation=True)
        self.voice = Voice()
        self.predictor = None
        self.preview = "Preview mode • Recognition disabled"
        reason = "No checkpoint. Launch with --checkpoint and a deployment.pt file."
        if checkpoint and checkpoint.is_file():
            try:
                self.predictor = Predictor(checkpoint)
            except Exception as error:
                print("Model unavailable:", error)
                reason = "Cannot load model. Check deployment.pt and project dependencies."
        self.build()
        self.update_totals()
        self.update_audio()
        self.voice.say("Welcome to BlindPay. Select Voice Help for instructions.")
        if self.predictor:
            self.voice.say("Camera preview starting. Show an empty view, then one banknote.")
            self.root.after(250, self.start_preview)
        else:
            self.mode.config(text=self.preview)
            self.camera_state.config(text="Camera off")
            self.status.config(text=reason)
            self.voice.say("Preview mode. Recognition disabled. " + reason)

    def label(self, parent, text, size=17, color=WHITE, bold=False):
        font = ("Segoe UI", -size, "bold" if bold else "normal")
        return tk.Label(parent, text=text, bg=parent["bg"], fg=color,
                        font=font, anchor="w", justify="left", bd=0)

    def button(self, parent, text, key, command, primary=False):
        bg, fg = (YELLOW, NAVY) if primary else (BUTTON, WHITE)
        button = tk.Button(parent, text=f"{text}   [{key}]", command=command,
                           bg=bg, fg=fg, activebackground=WHITE, activeforeground=NAVY,
                           relief="flat", bd=0, cursor="hand2", takefocus=True,
                           font=("Segoe UI", -23 if primary else -17, "bold"))
        button.bind("<FocusIn>", lambda e: button.config(
            bg=YELLOW if primary else WHITE, fg=NAVY, relief="solid", bd=3))
        button.bind("<FocusOut>", lambda e: button.config(bg=bg, fg=fg, relief="flat", bd=0))
        def activate(event):
            button.invoke()
            return "break"

        button.bind("<Return>", activate)
        button.bind("<space>", activate)
        self.shortcuts[key.lower()] = button
        return button

    def build(self):
        root = self.root
        root.title("BlindPay")
        root.configure(bg=NAVY)
        root.minsize(840, 620)
        root.geometry(f"{min(1120, root.winfo_screenwidth()-40)}x"
                      f"{min(750, root.winfo_screenheight()-95)}")
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)
        self.shortcuts = {}
        header = tk.Frame(root, bg=NAVY)
        header.grid(row=0, sticky="ew", padx=24, pady=14)
        wallet = tk.Canvas(header, width=48, height=42, bg=NAVY, highlightthickness=0)
        wallet.pack(side="left", padx=(0, 10))
        wallet.create_polygon(4, 11, 34, 3, 34, 12, fill=YELLOW)
        wallet.create_rectangle(4, 12, 42, 37, fill=YELLOW, outline="")
        wallet.create_rectangle(29, 19, 45, 30, fill=NAVY, outline=YELLOW, width=2)
        wallet.create_oval(33, 23, 36, 26, fill=YELLOW, outline="")
        self.label(header, "BlindPay", 32, WHITE, True).pack(side="left")
        self.mode = self.label(header, "Recognition enabled", 16, YELLOW, True)
        self.mode.pack(side="right")
        self.label(header, "Making money accessible to everyone.", 16, MUTED).pack(
            side="left", padx=16)

        body = tk.Frame(root, bg=NAVY)
        body.grid(row=1, sticky="nsew", padx=24)
        body.columnconfigure(0, weight=11, uniform="column")
        body.columnconfigure(1, weight=10, uniform="column")
        body.rowconfigure(0, weight=1)
        left = tk.Frame(body, bg=NAVY)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        camera = tk.Frame(left, bg=PANEL, padx=16, pady=14)
        camera.pack(fill="both", expand=True)
        self.camera_state = self.label(camera, "Starting camera", 17, YELLOW, True)
        self.camera_state.pack(side="top", anchor="e")
        self.source = self.label(camera, "Camera", 20, WHITE, True)
        self.source.place(x=0, y=0)
        self.canvas = tk.Canvas(camera, bg=NAVY, highlightthickness=0, width=1, height=1)
        self.canvas.pack(fill="both", expand=True, pady=12)
        self.picture = None
        self.canvas.bind("<Configure>", self.draw)
        self.label(camera, "Start with an empty view. Then center one\nbanknote and hold it still.", 17).pack(anchor="w")
        scan = self.button(left, "Scan Banknote (1 second)", "S", self.scan, True)
        scan.pack(fill="x", ipady=15, pady=(14, 0))

        right = tk.Frame(body, bg=NAVY)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        result = tk.Frame(right, bg=PANEL, padx=16, pady=10)
        result.pack(fill="x")
        self.confidence = self.label(result, "Confidence  —", 16, MUTED)
        self.confidence.pack(anchor="e")
        self.label(result, "Last result", 18, WHITE, True).place(x=0, y=0)
        self.value = self.label(result, "—", 39, YELLOW, True)
        self.value.pack(anchor="w")
        self.status = self.label(result, "Camera preview and recognition start automatically.", 17)
        self.status.config(height=2)
        self.status.pack(fill="x")
        result.bind("<Configure>", lambda e: self.status.config(wraplength=e.width-34))
        self.audio = self.label(result, "", 16, MUTED)
        self.audio.pack(anchor="w", pady=(5, 0))

        self.label(right, "Running totals", 19, WHITE, True).pack(anchor="w", pady=(10, 5))
        totals = tk.Frame(right, bg=NAVY)
        totals.pack(fill="x")
        self.amounts = {}
        for i, (code, title) in enumerate([("USD", "US Dollars"), ("LBP", "Lebanese Pounds")]):
            totals.columnconfigure(i, weight=1, uniform="total")
            card = tk.Frame(totals, bg=PANEL, padx=9, pady=6)
            card.grid(row=0, column=i, sticky="ew", padx=(0, 5) if not i else (5, 0))
            self.label(card, title, 16, MUTED).pack(anchor="w")
            self.amounts[code] = self.label(card, "", 22, WHITE, True)
            self.amounts[code].pack(anchor="w")

        controls = tk.Frame(right, bg=NAVY)
        controls.pack(fill="both", expand=True, pady=(9, 0))
        actions = [("Confirm & Count", "C", self.confirm, True),
                   ("Retry Scan", "N", self.again, False),
                   ("Repeat Result", "P", self.repeat, False),
                   ("Read Totals", "T", self.read_totals, False),
                   ("Reset Totals", "R", self.reset, False),
                   ("Upload Photo", "U", self.upload, False),
                   ("Voice Help", "H", self.help, False)]
        for i, action in enumerate(actions):
            row, col = divmod(i, 2)
            controls.columnconfigure(col, weight=1, uniform="buttons")
            controls.rowconfigure(row, weight=1, uniform="rows")
            self.button(controls, *action[:3], primary=action[3]).grid(row=row, column=col, sticky="nsew",
                                               padx=(0, 5) if not col else (5, 0), pady=(6, 0))
        footer = tk.Frame(root, bg=NAVY)
        footer.grid(row=2, sticky="ew", padx=24, pady=12)
        self.label(footer, "BlindPay — Student Prototype.", 15, MUTED).pack(side="left")
        self.button(footer, "Exit", "Q", self.close).pack(side="right", ipadx=28, ipady=5)
        # Bind each shortcut directly through Tk's application-wide bind tag.
        for letter, button in self.shortcuts.items():
            def activate_shortcut(event, target=button):
                if event.state & 12:
                    return
                target.invoke()
                return "break"

            root.bind_all(f"<KeyPress-{letter}>", activate_shortcut, add="+")
            root.bind_all(f"<KeyPress-{letter.upper()}>", activate_shortcut, add="+")
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after_idle(scan.focus_set)

    def key(self, event):
        key = event.keysym.lower()
        if len(event.char) == 1 and event.char.isalpha():
            key = event.char.lower()
        if key == "escape":
            key = "q"
        if event.state & 12:
            return
        if key in self.shortcuts:
            self.shortcuts[key].invoke()
            return "break"

    def draw(self, event=None):
        canvas = self.canvas
        canvas.delete("all")
        w, h = canvas.winfo_width(), canvas.winfo_height()
        x, y = w // 2, h // 2
        if self.picture is not None:
            from PIL import ImageTk
            image = self.picture.copy()
            image.thumbnail((w, h))
            self.display = ImageTk.PhotoImage(image)
            canvas.create_image(x, y, image=self.display)
            return
        left, right = int(w * .12), int(w * .88)
        top, bottom = int(h * .20), int(h * .80)
        canvas.create_rectangle(left, top, right, bottom, outline=YELLOW, width=4,
                                dash=(10, 5))
        canvas.create_text(x, top - 14, text="Fit one whole banknote inside this guide",
                           fill=YELLOW, font=("Segoe UI", -16, "bold"))
        for px, py, sx, sy in ((left, top, 1, 1), (right, top, -1, 1),
                               (left, bottom, 1, -1), (right, bottom, -1, -1)):
            canvas.create_line(px, py + sy * 24, px, py, px + sx * 24, py,
                               fill=WHITE, width=5)

    def update_audio(self):
        self.audio.config(text=self.voice.status)
        self.audio_timer = self.root.after(150, self.update_audio)

    def update_totals(self):
        for code, total in self.counter.totals().items():
            self.amounts[code].config(text=f"{total:,} {code}")

    def message(self, text):
        self.status.config(text=text)
        self.voice.say(text)

    def available(self):
        if not self.predictor:
            self.message("Preview mode. Load deployment.pt to enable recognition.")
            return False
        return True

    def clear_display(self):
        self.value.config(text="—")
        self.confidence.config(text="Confidence  —")

    def scan(self):
        if not self.available():
            return
        if self.capture is None:
            self.source.config(text="Camera")
            self.clear_display()
            try:
                import cv2
                self.capture = cv2.VideoCapture(self.camera)
                if not self.capture.isOpened():
                    raise RuntimeError("Cannot open camera")
            except Exception as error:
                print(error)
                self.camera_error("Camera unavailable. Check OpenCV, permissions or camera index.")
                return
        self.prepare("")

    def start_preview(self):
        """Start a live camera preview without capturing a result."""
        if not self.available():
            return
        if self.capture is None:
            self.source.config(text="Camera")
            try:
                import cv2
                self.capture = cv2.VideoCapture(self.camera)
                if not self.capture.isOpened():
                    raise RuntimeError("Cannot open camera")
            except Exception as error:
                print(error)
                self.camera_error("Camera unavailable. Check OpenCV, permissions or camera index.")
                return
        self.camera_state.config(text="Live preview — press Scan Banknote")
        if self.timer is None:
            self.timer = self.root.after(40, self.frame)

    def again(self):
        if not self.available():
            return
        self.pending_note = None
        self.capture_deadline = None
        self.source.config(text="Camera")
        self.clear_display()
        self.start_preview()

    def prepare(self, instruction):
        # Break any partial streak without changing totals or the lock.
        self.counter.observe(None)
        self.waiting = True
        self.episode = ""
        self.frames = 0
        self.voice.guide("")
        self.camera_state.config(text="Scanning")
        self.pending_note = None
        self.camera_state.config(text="Scanning")
        self.clear_display()
        self.display_confidence = None
        self.display_name = None
        self.previous_gray = None
        self.stable_frames = 0
        self.capture_deadline = time.monotonic() + 1.0
        if instruction:
            self.message(instruction)
        if self.timer is None:
            self.timer = self.root.after(40, self.frame)

    def frame(self):
        import cv2
        self.timer = None
        try:
            ok, frame = self.capture.read()
            if not ok:
                raise RuntimeError("Camera read failed")
            h, w = frame.shape[:2]
            x1, x2 = int(w * .10), int(w * .90)
            y1, y2 = int(h * .25), int(h * .75)
            from PIL import Image
            cropped = crop_banknote(frame) if self.capture_deadline is not None else frame[y1:y2, x1:x2]
            self.picture = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            self.draw()
        except Exception as error:
            print(error)
            self.camera_error("Camera disconnected. Reconnect it and press S.")
            return
        if self.capture_deadline is None:
            self.camera_state.config(text="Live preview — press Scan Banknote")
            self.timer = self.root.after(40, self.frame)
            return
        remaining = self.capture_deadline - time.monotonic()
        if remaining > 0:
            self.timer = self.root.after(40, self.frame)
            return
        try:
            name, confidence = self.predictor.predict(self.picture)
        except Exception as error:
            print(error)
            self.camera_error("Recognition failed. Check the model and dependencies.")
            return
        self.timer = None
        self.capture_deadline = None
        self.pending_note = None
        self.confidence.config(text=f"Confidence  {confidence:.1%}")
        if name is None:
            self.value.config(text="Not sure", fg=YELLOW)
            self.status.config(text="No confident prediction. Press N to return to live video.")
            self.voice.say("Not sure. Try again.")
        elif name == "NO_BANKNOTE":
            self.value.config(text="No banknote", fg=YELLOW)
            self.status.config(text="No banknote detected. Press N to return to live video.")
            self.voice.say("No banknote detected.")
        else:
            note = self.predictor.labels.info(name)
            self.show_note(note, confidence, False)
            self.status.config(text=f"Capturing {note[1]:,} {UNITS[note[0]]}.")
            self.voice.say(f"Detected {self.pending_note[1]:,} {UNITS[self.pending_note[0]]}.")
        self.camera_state.config(text="Frozen result")

    def observe(self, name, confidence):
        # Debounce spoken guidance. Only MoneyCounter decides what counts.
        shown_confidence = self.smooth_confidence(name, confidence)
        self.confidence.config(text=f"Live confidence  {shown_confidence:.1%}")
        if name is None:
            self.value.config(text="Not sure", fg=YELLOW)
        elif name == "NO_BANKNOTE":
            self.value.config(text="No banknote", fg=YELLOW)
        else:
            currency, amount = self.predictor.labels.info(name)
            self.value.config(text=f"{amount:,} {currency}", fg=YELLOW)
        episode = "empty" if name == "NO_BANKNOTE" else "note" if name else "unsure"
        self.frames = self.frames + 1 if episode == self.episode else 1
        self.episode = episode
        # When restarting an already unlocked camera, still request an empty view.
        prediction = None if self.waiting and episode != "empty" else name
        counted = self.counter.observe(prediction)
        if counted:
            self.pending_note = counted
            self.camera_state.config(text="Live preview — result ready")
            self.status.config(text="Check the prediction. Press C to confirm and count, or N to retry.")
            self.voice.say(f"Detected {counted[1]:,} {UNITS[counted[0]]}. Press C to confirm or N to retry.")
            self.voice.guide("")
            return
        if self.frames < 4:
            return
        if episode == "unsure":
            text = "Not sure. Center the note, reduce glare, and improve lighting."
        elif episode == "empty" and not self.counter.is_locked():
            self.waiting = False
            text = "No banknote detected. Ready for one banknote."
        elif self.waiting or self.counter.is_locked():
            text = "Remove the banknote."
        else:
            text = "Hold the banknote still."
        self.camera_state.config(text="Live preview")
        self.status.config(text=text)
        self.voice.guide(text)

    def smooth_confidence(self, name, confidence):
        """Smooth the top-class confidence to reduce frame-to-frame flicker."""
        if self.display_confidence is None:
            self.display_name = name
            self.display_confidence = confidence
        else:
            self.display_confidence = 0.2 * confidence + 0.8 * self.display_confidence
        return self.display_confidence

    def show_note(self, note, confidence, counted):
        currency, amount = note
        self.last = note
        self.pending_note = None if counted else note
        self.value.config(text=f"{amount:,} {currency}")
        self.confidence.config(text=f"Confidence  {confidence:.1%}")
        if counted:
            self.status.config(text="Counted. Remove the banknote.")
            self.voice.send("note", *note)
        else:
            self.status.config(text=f"Detected {amount:,} {UNITS[currency]}. Press C to confirm and count.")

    def confirm(self):
        if self.pending_note is None:
            self.message("No stable banknote prediction yet. Hold one in view or press N to retry.")
            return
        note = self.pending_note
        self.counter.confirm(note)
        self.pending_note = None
        self.last = note
        self.update_totals()
        self.camera_state.config(text="Counted result")
        self.status.config(text="Added to totals. Scan the next banknote or upload another photo.")
        self.voice.send("note", *note)

    def repeat(self):
        if self.last is None:
            self.message("No banknote has been recognized yet.")
        else:
            currency, amount = self.last
            self.message(f"Last result: {amount:,} {UNITS[currency]}.")

    def read_totals(self):
        self.voice.send("totals", self.counter.totals())

    def help(self):
        if "unavailable" in self.voice.status:
            messagebox.showinfo("BlindPay help", "\n\n".join(HELP), parent=self.root)
        else:
            self.voice.send("help")

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
            self.counter.observe(None)
        self.voice.guide("")

    def reset(self):
        self.pause()
        self.voice.say("Reset both totals? Choose Yes to reset, or Escape to cancel.")
        if messagebox.askyesno("Reset totals", "Clear both totals and the last result?",
                               default="no", parent=self.root):
            self.counter.reset()
            self.pending_note = None
            self.last = None
            self.clear_display()
            self.update_totals()
            if self.capture is not None:
                self.prepare("Totals reset. Show an empty view and wait for ready.")
            else:
                self.message("Totals reset. Start with an empty camera view.")
        else:
            self.message("Reset canceled.")
            if self.capture is not None:
                self.timer = self.root.after(40, self.frame)

    def upload(self):
        if not self.available():
            return
        self.pause()
        path = filedialog.askopenfilename(parent=self.root, title="Choose a banknote photo",
                    filetypes=[("Images", "*.jpg *.jpeg *.png *.webp"), ("All files", "*.*")])
        if not path:
            if self.capture is not None:
                self.timer = self.root.after(40, self.frame)
            return
        self.stop_camera()
        self.pending_note = None
        self.source.config(text="Photo")
        self.camera_state.config(text="Camera off")
        self.clear_display()
        try:
            from PIL import Image, ImageOps
            with Image.open(path) as image:
                self.picture = ImageOps.exif_transpose(image).convert("RGB")
            self.draw()
        except Exception as error:
            print(error)
            self.message("Cannot read this image. Choose another photo.")
            return
        try:
            name, confidence = self.predictor.predict(path)
        except Exception as error:
            print(error)
            self.message("Photo recognition failed. Check the model and dependencies.")
            return
        self.confidence.config(text=f"Confidence  {confidence:.1%}")
        if name is None:
            self.message("Not sure. Try a clearer photo.")
            self.voice.say("Not sure. Try a clearer photo.")
        elif name == "NO_BANKNOTE":
            self.message("No banknote detected in the uploaded photo.")
        else:
            currency, amount = self.predictor.labels.info(name)
            self.show_note((currency, amount), confidence, False)
            self.voice.say(f"Detected {amount:,} {UNITS[currency]}. Select Confirm & Count to add it once.")

    def camera_error(self, text):
        self.stop_camera()
        self.camera_state.config(text="Unavailable")
        self.message(text)

    def stop_camera(self):
        self.pause()
        self.pending_note = None
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.picture = None
        self.draw()

    def close(self):
        self.stop_camera()
        self.root.after_cancel(self.audio_timer)
        self.voice.close()
        self.root.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BlindPay banknote recognition")
    parser.add_argument("--checkpoint", type=Path, help="Path to deployment.pt")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    window = tk.Tk()
    app = Interface(window, args.checkpoint, args.camera)
    window.mainloop()
    app.voice.worker.join(timeout=6)
