
import webview
from pathlib import Path

# Find the folder containing this Python file
BASE_DIR = Path(__file__).resolve().parent

# Locate the HTML file
HTML_FILE = BASE_DIR / "index.html"

# Create the application window
window = webview.create_window(
    title="NBA Win Predictor",
    url=HTML_FILE.as_uri(),
    width=1200,
    height=800,
    min_size=(800, 600),
    resizable=True,
    background_color="#000000"
)

# Launch the application
webview.start()
