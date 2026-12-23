import sys
import os
from pathlib import Path

root_dir = Path(__file__).resolve().parent
helmet_app_dir = root_dir / "helmet_app"
if str(helmet_app_dir) not in sys.path:
    sys.path.insert(0, str(helmet_app_dir))

from helmet_app.app import app

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False)
