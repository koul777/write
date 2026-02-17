"""
Handwritten Digit Recognizer
- Draw a digit (0-9) on the canvas with your mouse
- Click "Recognize" to predict the digit
- Uses scikit-learn MLP trained on MNIST dataset
"""

import tkinter as tk
from tkinter import font as tkfont
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from sklearn.datasets import fetch_openml
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import joblib
import os
import threading

MODEL_PATH = os.path.join(os.path.dirname(__file__), "digit_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "digit_scaler.pkl")

CANVAS_SIZE = 280  # Drawing canvas size in pixels
IMG_SIZE = 28      # MNIST image size


def train_model():
    """Train an MLP classifier on the MNIST dataset and save it."""
    print("Downloading MNIST dataset (this may take a moment)...")
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False, parser="auto")

    # Use a subset for faster training
    train_size = 20000
    X_train = X[:train_size]
    y_train = y[:train_size]

    print(f"Training model on {train_size} samples...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        max_iter=20,
        random_state=42,
        verbose=True,
    )
    model.fit(X_train_scaled, y_train)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print("Model saved successfully.")
    return model, scaler


def load_or_train_model():
    """Load a saved model or train a new one."""
    if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
        print("Loading saved model...")
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        print("Model loaded.")
        return model, scaler
    return train_model()


class DigitRecognizerApp:
    """Tkinter app for drawing digits and recognizing them."""

    def __init__(self, root, model, scaler):
        self.root = root
        self.model = model
        self.scaler = scaler
        self.root.title("Handwritten Digit Recognizer")
        self.root.resizable(False, False)

        # Drawing state
        self.last_x = None
        self.last_y = None

        # PIL image for capturing the drawing (white background, black strokes)
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.pil_draw = ImageDraw.Draw(self.pil_image)

        self._build_ui()

    def _build_ui(self):
        """Build the user interface."""
        title_font = tkfont.Font(family="Helvetica", size=16, weight="bold")
        result_font = tkfont.Font(family="Helvetica", size=48, weight="bold")
        prob_font = tkfont.Font(family="Helvetica", size=11)

        # Title
        tk.Label(self.root, text="Draw a digit (0-9)", font=title_font, pady=10).pack()

        # Canvas
        self.canvas = tk.Canvas(
            self.root, width=CANVAS_SIZE, height=CANVAS_SIZE,
            bg="white", cursor="cross", bd=2, relief="sunken"
        )
        self.canvas.pack(padx=20, pady=5)

        # Bind mouse events
        self.canvas.bind("<Button-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        # Buttons
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=10)

        recognize_btn = tk.Button(
            btn_frame, text="Recognize", command=self._recognize,
            font=("Helvetica", 12), bg="#4CAF50", fg="white",
            padx=20, pady=5
        )
        recognize_btn.pack(side=tk.LEFT, padx=10)

        clear_btn = tk.Button(
            btn_frame, text="Clear", command=self._clear_canvas,
            font=("Helvetica", 12), bg="#f44336", fg="white",
            padx=20, pady=5
        )
        clear_btn.pack(side=tk.LEFT, padx=10)

        # Result display
        result_frame = tk.Frame(self.root, pady=10)
        result_frame.pack()

        tk.Label(result_frame, text="Prediction:", font=("Helvetica", 14)).pack()
        self.result_label = tk.Label(result_frame, text="-", font=result_font, fg="#1565C0")
        self.result_label.pack()

        # Probability bars
        self.prob_frame = tk.Frame(self.root, padx=20, pady=5)
        self.prob_frame.pack(fill=tk.X)

        self.prob_bars = []
        for i in range(10):
            row = tk.Frame(self.prob_frame)
            row.pack(fill=tk.X, pady=1)
            tk.Label(row, text=str(i), font=prob_font, width=2).pack(side=tk.LEFT)
            bar_canvas = tk.Canvas(row, height=14, bg="#e0e0e0", highlightthickness=0)
            bar_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(5, 5))
            pct_label = tk.Label(row, text="0%", font=prob_font, width=6)
            pct_label.pack(side=tk.LEFT)
            self.prob_bars.append((bar_canvas, pct_label))

    def _on_press(self, event):
        """Handle mouse press - start a new stroke."""
        self.last_x = event.x
        self.last_y = event.y

    def _on_drag(self, event):
        """Handle mouse drag - draw on canvas and PIL image."""
        if self.last_x is not None:
            line_width = 18
            # Draw on tkinter canvas
            self.canvas.create_line(
                self.last_x, self.last_y, event.x, event.y,
                fill="black", width=line_width, capstyle=tk.ROUND,
                joinstyle=tk.ROUND, smooth=True
            )
            # Draw on PIL image
            self.pil_draw.line(
                [self.last_x, self.last_y, event.x, event.y],
                fill=0, width=line_width
            )
            # Draw circles at endpoints for smooth joins
            r = line_width // 2
            self.pil_draw.ellipse(
                [event.x - r, event.y - r, event.x + r, event.y + r], fill=0
            )

        self.last_x = event.x
        self.last_y = event.y

    def _on_release(self, event):
        """Handle mouse release - end the stroke."""
        self.last_x = None
        self.last_y = None

    def _clear_canvas(self):
        """Clear the canvas and reset the result."""
        self.canvas.delete("all")
        self.pil_image = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), 255)
        self.pil_draw = ImageDraw.Draw(self.pil_image)
        self.result_label.config(text="-")
        for bar_canvas, pct_label in self.prob_bars:
            bar_canvas.delete("all")
            pct_label.config(text="0%")

    def _preprocess_image(self):
        """Convert the drawn image to a 28x28 array matching MNIST format."""
        img = self.pil_image.copy()

        # Find bounding box of the drawn content
        img_array = np.array(img)
        coords = np.argwhere(img_array < 200)  # find dark pixels

        if coords.size == 0:
            return None

        # Crop to bounding box with padding
        y_min, x_min = coords.min(axis=0)
        y_max, x_max = coords.max(axis=0)
        padding = 30
        y_min = max(0, y_min - padding)
        x_min = max(0, x_min - padding)
        y_max = min(CANVAS_SIZE, y_max + padding)
        x_max = min(CANVAS_SIZE, x_max + padding)

        img = img.crop((x_min, y_min, x_max, y_max))

        # Make the crop square
        w, h = img.size
        max_dim = max(w, h)
        square = Image.new("L", (max_dim, max_dim), 255)
        offset_x = (max_dim - w) // 2
        offset_y = (max_dim - h) // 2
        square.paste(img, (offset_x, offset_y))

        # Resize to 20x20 (MNIST digits are centered in 20x20 within 28x28)
        img_resized = square.resize((20, 20), Image.LANCZOS)

        # Place in center of 28x28 image
        final = Image.new("L", (IMG_SIZE, IMG_SIZE), 255)
        final.paste(img_resized, (4, 4))

        # Apply slight gaussian blur (similar to MNIST preprocessing)
        final = final.filter(ImageFilter.GaussianBlur(radius=1))

        # Convert to numpy array and invert (MNIST: 0=background, 255=foreground)
        arr = 255 - np.array(final, dtype=np.float64)

        return arr.reshape(1, -1)

    def _recognize(self):
        """Recognize the drawn digit."""
        pixel_data = self._preprocess_image()
        if pixel_data is None:
            self.result_label.config(text="?")
            return

        pixel_scaled = self.scaler.transform(pixel_data)
        prediction = self.model.predict(pixel_scaled)[0]
        probabilities = self.model.predict_proba(pixel_scaled)[0]

        self.result_label.config(text=str(prediction))

        # Update probability bars
        max_prob = max(probabilities)
        for i, (bar_canvas, pct_label) in enumerate(self.prob_bars):
            bar_canvas.delete("all")
            prob = probabilities[i]
            bar_canvas.update_idletasks()
            bar_width = bar_canvas.winfo_width()
            fill_width = int(bar_width * prob)

            color = "#4CAF50" if str(i) == str(prediction) else "#90CAF9"
            if fill_width > 0:
                bar_canvas.create_rectangle(0, 0, fill_width, 14, fill=color, outline="")
            pct_label.config(text=f"{prob * 100:.1f}%")


def main():
    """Entry point: load/train model, then launch the GUI."""
    print("=" * 50)
    print("  Handwritten Digit Recognizer")
    print("=" * 50)

    model, scaler = load_or_train_model()

    root = tk.Tk()
    app = DigitRecognizerApp(root, model, scaler)
    root.mainloop()


if __name__ == "__main__":
    main()
