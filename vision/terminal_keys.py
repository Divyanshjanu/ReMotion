"""
ReMotion - keys typed in the terminal (for the Pi over SSH, where there is no window).

Type a letter and press Enter; plain Enter counts as "s" (start).
"""
import queue
import sys
import threading


class TerminalKeys:
    def __init__(self, stream=None):
        self._q = queue.Queue()
        stream = stream or sys.stdin
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()

    def _read(self, stream):
        for line in stream:
            self._q.put(line.strip().lower()[:1] or "s")

    def get(self):
        """The next key typed, or None if nothing new."""
        try:
            return self._q.get_nowait()
        except queue.Empty:
            return None
