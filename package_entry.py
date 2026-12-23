import threading
import time
import webbrowser
from pathlib import Path
import sys

app_dir = Path(__file__).resolve().parent / "helmet_app"
if str(app_dir) not in sys.path:
    sys.path.insert(0, str(app_dir))

from helmet_app.app import app


if __name__ == "__main__":
    url = "http://127.0.0.1:5000"
    threading.Thread(
        target=lambda: (time.sleep(1.5), webbrowser.open(url)),
        daemon=True,
    ).start()
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
