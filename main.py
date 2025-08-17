import json
import queue
import threading
import time
import tkinter as tk
import traceback
from tkinter import ttk

import numpy as np
import pyaudio
import whisper

DEFAULT_SETTINGS = {
    "audio_device_name": "Default",
    "model": "medium",  # was base
    "language": "en",  # was auto
    "chunk_size": 10,
    "dual_channel": False  # off by default
}


# ----------------- Helper Functions -----------------

def log_error(e):
    """Print error message and stack trace."""
    print("ERROR:", e)
    traceback.print_exc()


def load_settings():
    """Load settings from JSON file, return empty dict if missing."""
    try:
        with open("settings.json", "r") as f:
            return json.load(f)
    except Exception:
        return {}


def save_settings(settings):
    """Save settings dict to JSON file."""
    try:
        with open("settings.json", "w") as f:
            json.dump(settings, f, indent=4)
    except Exception as e:
        log_error(e)


class SettingsWindow(tk.Toplevel):
    def __init__(self, master, settings, device_names, apply_callback):
        super().__init__(master)
        self.title("Settings")
        self.configure(bg="white")
        self.geometry("400x350")  # slightly taller for new option
        self.settings = settings
        self.apply_callback = apply_callback

        # Device selection
        tk.Label(self, text="Audio Device:", bg="white").pack(anchor="w", padx=10, pady=5)
        self.device_var = tk.StringVar(value=settings.get("audio_device_name", "Default"))
        self.device_menu = ttk.Combobox(
            self, textvariable=self.device_var, values=device_names, state="readonly"
        )
        self.device_menu.pack(fill="x", padx=10)

        # Model selection
        tk.Label(self, text="Model:", bg="white").pack(anchor="w", padx=10, pady=5)
        self.model_var = tk.StringVar(value=settings.get("model", "medium"))
        self.model_menu = ttk.Combobox(
            self, textvariable=self.model_var,
            values=["tiny", "base", "small", "medium", "large"],
            state="readonly"
        )
        self.model_menu.pack(fill="x", padx=10)

        # Language selection
        tk.Label(self, text="Language:", bg="white").pack(anchor="w", padx=10, pady=5)
        self.language_var = tk.StringVar(value=settings.get("language", "en"))
        self.language_menu = ttk.Combobox(
            self,
            textvariable=self.language_var,
            values=["auto", "en", "fr", "de", "es", "it", "nl", "pt"],
            state="readonly"
        )
        self.language_menu.pack(fill="x", padx=10)

        # Chunk size (Spinbox)
        tk.Label(self, text="Chunk Size (seconds):", bg="white").pack(anchor="w", padx=10, pady=5)
        self.chunk_var = tk.StringVar(value=str(settings.get("chunk_size", 10)))
        self.chunk_spinbox = tk.Spinbox(
            self,
            from_=1,
            to=60,
            increment=1,
            textvariable=self.chunk_var,
            width=5,
            validate="focusout",
            validatecommand=(self.register(self.validate_chunk), "%P")
        )
        self.chunk_spinbox.pack(fill="x", padx=10)

        # Mono / Dual channel switch
        self.dual_channel_var = tk.BooleanVar(value=settings.get("dual_channel", False))
        self.dual_checkbox = tk.Checkbutton(
            self,
            text="Enable Dual Channel (Stereo)",
            variable=self.dual_channel_var,
            bg="white"
        )
        self.dual_checkbox.pack(anchor="w", padx=10, pady=5)

        # Apply button
        tk.Button(
            self,
            text="Apply",
            command=self.apply,
            bg="black",
            fg="white"
        ).pack(pady=20)

    def validate_chunk(self, value):
        """Ensure chunk size is a valid positive integer."""
        try:
            val = int(value)
            if val < 1 or val > 60:
                raise ValueError
            return True
        except Exception:
            self.chunk_var.set("10")
            return False

    def apply(self):
        new_settings = {
            "audio_device_name": self.device_var.get(),
            "model": self.model_var.get(),
            "language": self.language_var.get(),
            "chunk_size": int(self.chunk_var.get()),
            "dual_channel": self.dual_channel_var.get()
        }
        self.apply_callback(new_settings)


class SubtitleApp:
    def __init__(self, root, settings=None, audio_listener=None, transcriber=None):
        self.root = root
        self.settings = settings or {}
        self.audio_listener = audio_listener
        self.transcriber = transcriber

        # Window setup
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        self.root.geometry("800x100+100+100")
        self.root.configure(bg='#ff00ff')
        self.root.attributes("-transparentcolor", '#ff00ff')

        # Dragging support
        self.offset_x = 0
        self.offset_y = 0

        # Subtitle frame and canvas
        self.subtitle_frame = tk.Frame(root, bg='black')
        self.subtitle_frame.pack(fill='both', expand=True)
        self.canvas = tk.Canvas(self.subtitle_frame, bg='black', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)

        # Initial subtitle text
        self.text_id = self.canvas.create_text(
            10, 5, anchor='nw',
            text="Waiting for subtitles",
            fill='white',
            font=('Arial', 20, 'bold'),
            width=self.canvas.winfo_width() - 20
        )

        # Bind dragging
        for widget in (self.subtitle_frame, self.canvas):
            widget.bind("<ButtonPress-1>", self.start_move)
            widget.bind("<B1-Motion>", self.do_move)

        # Close button
        self.close_button = tk.Button(
            self.subtitle_frame,
            text="✕",
            command=root.destroy,
            fg='white',
            bg='black',
            activebackground='black',
            activeforeground='white',
            relief='flat',
            bd=0,
            highlightthickness=0,
            font=('Arial', 12, 'bold')
        )
        self.close_button.place(relx=1.0, y=5, anchor='ne', width=20, height=20)

        # Settings button
        self.settings_button = tk.Button(
            self.subtitle_frame,
            text="⚙",
            command=self.open_settings,
            fg='white',
            bg='black',
            activebackground='black',
            activeforeground='white',
            relief='flat',
            bd=0,
            highlightthickness=0,
            font=('Arial', 12, 'bold')
        )
        self.settings_button.place(relx=1.0, y=30, anchor='ne', width=20, height=20)

        # Scrolling text setup
        self.scroll_speed = 2
        self.scroll_text = ""
        self.update_loop()

        # Handle canvas resizing
        self.canvas.bind("<Configure>", self.on_canvas_resize)

    # Dragging
    def start_move(self, event):
        self.offset_x = event.x
        self.offset_y = event.y

    def do_move(self, event):
        x = self.root.winfo_pointerx() - self.offset_x
        y = self.root.winfo_pointery() - self.offset_y
        self.root.geometry(f"+{x}+{y}")

    # Settings
    def open_settings(self):
        try:
            p = pyaudio.PyAudio()
            device_names = []
            for i in range(p.get_device_count()):
                info = p.get_device_info_by_index(i)
                if info["maxInputChannels"] > 0:
                    device_names.append(info["name"])
            p.terminate()
            SettingsWindow(
                self.root,
                self.settings,
                device_names=device_names,
                apply_callback=self.apply_settings
            )
        except Exception as e:
            print("Error opening settings:", e)

    def apply_settings(self, new_settings):
        old_device = self.settings.get("audio_device_index")
        old_model = self.settings.get("model")
        self.settings.update(new_settings)

        if self.audio_listener and self.settings.get("audio_device_index") != old_device:
            print(f"Restarting AudioListener with device index {self.settings['audio_device_index']}")
            try:
                self.audio_listener.stop()
                self.audio_listener.start(self.settings["audio_device_index"])
            except Exception as e:
                print("Error restarting AudioListener:", e)

        if self.transcriber and self.settings.get("model") != old_model:
            print(f"Restarting Transcriber with model {self.settings['model']}")
            try:
                self.transcriber.load_model(self.settings["model"])
            except Exception as e:
                print("Error restarting Transcriber:", e)

    # Subtitle update
    def update_subtitles(self, new_text):
        import re

        # List of phrases to remove
        phrases_to_remove = ["thank you", "thanks for watching"]

        for phrase in phrases_to_remove:
            # Pattern matches the phrase with optional leading/trailing punctuation or spaces
            pattern = r'\b' + re.escape(phrase) + r'\b[.,!?\s]*'
            new_text = re.sub(pattern, '', new_text, flags=re.IGNORECASE)

        # Remove multiple consecutive spaces left after removal
        new_text = re.sub(r'\s{2,}', ' ', new_text).strip()

        self.scroll_text = new_text
        self.canvas.itemconfig(self.text_id, text=self.scroll_text)
        self.adjust_font_size()
        self.canvas.coords(self.text_id, 10, 5)

    # Auto-scale font
    def adjust_font_size(self):
        canvas_width = self.canvas.winfo_width() - 20
        canvas_height = self.canvas.winfo_height() - 10
        if canvas_width <= 0 or canvas_height <= 0:
            return
        font_size = 50
        font_name = "Arial"
        while font_size > 8:
            self.canvas.itemconfig(self.text_id, font=(font_name, font_size, 'bold'))
            bbox = self.canvas.bbox(self.text_id)
            if bbox and bbox[2] - bbox[0] <= canvas_width and bbox[3] - bbox[1] <= canvas_height:
                break
            font_size -= 1

    # Update canvas width for wrapping on resize
    def on_canvas_resize(self, event):
        self.canvas.itemconfig(self.text_id, width=event.width - 20)
        self.adjust_font_size()

    # Scrolling loop
    def update_loop(self):
        if self.scroll_text:
            bbox = self.canvas.bbox(self.text_id)
            if bbox and bbox[2] > self.canvas.winfo_width():
                self.canvas.move(self.text_id, -self.scroll_speed, 0)
            if bbox and bbox[2] < 0:
                self.canvas.coords(self.text_id, 10, 5)
        self.root.after(50, self.update_loop)


# ----------------- Audio Listener -----------------
class AudioListener:
    """Captures audio from selected input device and exposes it as NumPy chunks."""

    def __init__(self, device_index=None, chunk_size=1024, rate=16000):
        self.chunk_size = chunk_size
        self.rate = rate
        self.device_index = device_index
        self.audio_queue = queue.Queue()
        self.running = False
        self.p = pyaudio.PyAudio()
        self.stream = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.rate,
            input=True,
            frames_per_buffer=self.chunk_size,
            input_device_index=self.device_index,
            stream_callback=self.callback
        )
        self.stream.start_stream()

    def stop(self):
        self.running = False
        if self.stream:
            self.stream.stop_stream()
            self.stream.close()
            self.stream = None

    def callback(self, in_data, frame_count, time_info, status):
        audio_np = np.frombuffer(in_data, dtype=np.int16).astype(np.float32) / 32768.0
        self.audio_queue.put(audio_np)
        return (None, pyaudio.paContinue)

    def get_audio_chunk(self):
        try:
            return self.audio_queue.get_nowait()
        except queue.Empty:
            return None


# ----------------- Transcriber -----------------
class Transcriber:
    """Wraps Whisper model and continuously transcribes audio from AudioListener."""

    def __init__(self, model_name="large", language="en", chunk_size=2):
        self.pause = False
        self.model_name = model_name
        self.model = whisper.load_model(model_name)
        self.language = language
        self.chunk_size = chunk_size  # in seconds
        self.running = False
        self.callback = None

    def set_callback(self, callback_fn):
        """Function called with new text whenever available."""
        self.callback = callback_fn

    def start(self, audio_listener):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(
            target=self._transcribe_loop,
            args=(audio_listener,),
            daemon=True
        )
        self.thread.start()

    def stop(self):
        self.running = False
        if hasattr(self, "thread") and self.thread.is_alive():
            self.thread.join()

    def _transcribe_loop(self, audio_listener):
        buffer = np.zeros(0, dtype=np.float32)
        while self.running:
            if self.pause:
                time.sleep(0.1)
                continue

            chunk = audio_listener.get_audio_chunk()
            if chunk is not None:
                buffer = np.concatenate([buffer, chunk])

            if len(buffer) >= audio_listener.rate * self.chunk_size:
                try:
                    result = self.model.transcribe(buffer, language=self.language)
                    text = result.get("text", "").strip()
                    if text and self.callback:
                        self.callback(text)
                except Exception as e:
                    print("Error in transcription:", e)
                buffer = np.zeros(0, dtype=np.float32)

    def toggle_pause(self):
        self.pause = not self.pause
        return self.pause

    def set_chunk_size(self, new_chunk_size):
        """Update the transcription chunk size on the fly."""
        self.chunk_size = new_chunk_size
        print(f"Transcriber chunk size updated to {new_chunk_size} seconds")

    def load_model(self, model_name=None, language=None, chunk_size=None):
        """Reload model with optional new parameters."""
        if model_name:
            self.model_name = model_name
            self.model = whisper.load_model(model_name)
        if language:
            self.language = language
        if chunk_size:
            self.chunk_size = chunk_size


# ----------------- Live Subtitle App -----------------
class LiveSubtitleApp(SubtitleApp):
    def __init__(self, root, audio_listener, transcriber, settings=None):
        super().__init__(root, settings=settings)
        self.audio_listener = audio_listener
        self.transcriber = transcriber

        # Wire callback from transcriber to GUI
        self.transcriber.set_callback(
            lambda text: self.root.after(0, self.update_subtitles, text)
        )

        # Start audio listener and transcriber
        self.audio_listener.start()
        self.transcriber.start(self.audio_listener)

        # Pause/Resume button (below settings button)
        self.pause_button = tk.Button(
            self.subtitle_frame,  # same frame as the other buttons
            text="⏸",
            command=self.toggle_pause,
            fg='white',
            bg='black',
            activebackground='black',
            activeforeground='white',
            relief='flat',
            bd=0,
            highlightthickness=0,
            font=('Arial', 12, 'bold')
        )
        self.pause_button.place(relx=1.0, y=55, anchor='ne', width=20, height=20)

    def toggle_pause(self):
        paused = self.transcriber.toggle_pause()
        self.pause_button.config(text="▶" if paused else "⏸")

    def update_subtitles(self, new_text, max_length=300):
        import re

        # List of phrases to remove
        phrases_to_remove = ["thank you", "thanks for watching"]

        # Remove unwanted phrases from the new chunk
        for phrase in phrases_to_remove:
            pattern = r'(\s*\b' + re.escape(phrase) + r'\b\s*[,!.?]*)'
            new_text = re.sub(pattern, ' ', new_text, flags=re.IGNORECASE)

        # Clean up extra spaces
        new_text = re.sub(r'\s{2,}', ' ', new_text).strip()

        # Append new text to the last chunk
        if self.scroll_text:
            self.scroll_text += " " + new_text
        else:
            self.scroll_text = new_text

        # Trim scroll_text if it exceeds max_length
        if len(self.scroll_text) > max_length:
            self.scroll_text = self.scroll_text[-max_length:].lstrip()

        # Update canvas
        self.canvas.itemconfig(self.text_id, text=self.scroll_text)
        self.adjust_font_size()
        self.canvas.coords(self.text_id, 10, 5)


# ----------------- App Launcher -----------------
class AppLauncher:
    def __init__(self):
        self.settings = load_settings()
        self.audio_listener = None
        self.transcriber = None
        self.app = None
        self.root = tk.Tk()

    def initialize_audio_listener(self):
        device_index = self.settings.get("audio_device_index")
        self.audio_listener = AudioListener(device_index=device_index)

    def initialize_transcriber(self):
        model_name = self.settings.get("model", "large")
        language = self.settings.get("language", "en")
        chunk_size = self.settings.get("chunk_size", 2)
        self.transcriber = Transcriber(model_name=model_name, language=language, chunk_size=chunk_size)

    def initialize_app(self):
        self.app = LiveSubtitleApp(self.root, self.audio_listener, self.transcriber, settings=self.settings)

        # Live settings update callback
        def apply_settings(new_settings):
            old_device = self.settings.get("audio_device_name")
            old_model = self.settings.get("model")
            old_language = self.settings.get("language")
            old_chunk = self.settings.get("chunk_size")
            self.settings.update(new_settings)

            # Update AudioListener if device changed
            new_device_name = self.settings.get("audio_device_name")
            if self.audio_listener and new_device_name != old_device:
                print(f"Switching audio device to: {new_device_name}")
                try:
                    self.audio_listener.stop()
                    self.audio_listener.start(new_device_name)
                except Exception as e:
                    print("Error restarting AudioListener:", e)

            # Update Transcriber if model/language/chunk changed
            new_model = self.settings.get("model")
            new_language = self.settings.get("language")
            new_chunk = self.settings.get("chunk_size", 2)
            if self.transcriber and (new_model != old_model or new_language != old_language or new_chunk != old_chunk):
                print(f"Updating Transcriber with model={new_model}, language={new_language}, chunk={new_chunk}")
                try:
                    self.transcriber.stop()
                    self.transcriber = Transcriber(model_name=new_model, language=new_language, chunk_size=new_chunk)
                    self.transcriber.set_callback(
                        lambda text: self.root.after(0, self.app.update_subtitles, text)
                    )
                    self.transcriber.start(self.audio_listener)
                except Exception as e:
                    print("Error updating Transcriber:", e)

        self.app.apply_settings = apply_settings

    def run(self):
        # Ensure clean shutdown
        def on_close():
            try:
                if self.transcriber:
                    self.transcriber.stop()
                if self.audio_listener:
                    self.audio_listener.stop()
            except Exception as e:
                log_error(e)
            self.root.destroy()

        self.root.protocol("WM_DELETE_WINDOW", on_close)
        self.root.mainloop()


if __name__ == "__main__":
    try:
        launcher = AppLauncher()
        launcher.initialize_audio_listener()
        launcher.initialize_transcriber()
        launcher.initialize_app()
        launcher.run()
    except Exception as e:
        log_error(e)
