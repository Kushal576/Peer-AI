"""Run one PeerAI node. Its role and peers come from environment variables
or a .env file next to this script (see .env.example)."""
import os
import threading

import dotenv

dotenv.load_dotenv()

from network.app import app, check_peer_availability  # noqa: E402

if __name__ == "__main__":
    threading.Thread(target=check_peer_availability, daemon=True).start()
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")), threaded=True)
