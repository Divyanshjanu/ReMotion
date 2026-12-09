import threading
import time
import urllib.request

import numpy as np

from vision.preview import PreviewServer


def test_preview_serves_page_and_jpeg_stream():
    server = PreviewServer(port=0)
    try:
        page = urllib.request.urlopen(f"http://127.0.0.1:{server.port}/", timeout=3).read()
        assert b"/stream" in page

        def feed():
            for _ in range(20):
                server.update(np.full((48, 64, 3), 128, np.uint8))
                time.sleep(0.05)
        threading.Thread(target=feed, daemon=True).start()
        stream = urllib.request.urlopen(f"http://127.0.0.1:{server.port}/stream", timeout=3)
        chunk = stream.read(400)
        assert b"--frame" in chunk and b"image/jpeg" in chunk and b"\xff\xd8" in chunk   # JPEG start
        stream.close()
    finally:
        server.close()
