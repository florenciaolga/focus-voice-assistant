import time

FOCUS_MINUTES = 25
BREAK_MINUTES = 5

LABEL = {"stopped": "Berhenti", "focus": "Fokus", "paused": "Dijeda", "break": "Break"}


def fmt(seconds):
    seconds = max(0, int(round(seconds)))
    return "%02d:%02d" % (seconds // 60, seconds % 60)


class FocusTimer:
    def __init__(self, focus_minutes=FOCUS_MINUTES, break_minutes=BREAK_MINUTES):
        self.focus_minutes = focus_minutes
        self.break_minutes = break_minutes
        self.mode = "stopped"
        self.remaining = 0.0
        self.focus_seconds = 0.0
        self.breaks = 0
        self._last = time.time()

    def tick(self):
        now = time.time()
        dt, self._last = now - self._last, now
        if self.mode in ("focus", "break"):
            if self.mode == "focus":
                self.focus_seconds += dt
            self.remaining -= dt
            if self.remaining <= 0:
                done = self.mode
                self.mode, self.remaining = "stopped", 0.0
                return "Waktu %s habis" % ("fokus" if done == "focus" else "break")
        return None

    def apply(self, command):
        self.tick()
        if command == "start" and self.mode == "paused":
            self.mode = "focus"
            return "Timer dilanjutkan"
        if command == "start" and self.mode == "focus":
            return "Sesi fokus sudah berjalan"
        if command == "start":
            self.mode, self.remaining = "focus", self.focus_minutes * 60.0
            return "Sesi fokus %d menit dimulai" % self.focus_minutes
        if command == "pause":
            if self.mode == "focus":
                self.mode = "paused"
                return "Timer dijeda"
            return "Pause diabaikan (tidak sedang fokus)"
        if command == "continue":
            if self.mode == "paused":
                self.mode = "focus"
                return "Timer dilanjutkan"
            return "Continue diabaikan (tidak sedang dijeda)"
        if command in ("break", "take-a-break"):
            self.mode, self.remaining = "break", self.break_minutes * 60.0
            self.breaks += 1
            return "Break %d menit" % self.break_minutes
        if command in ("stop", "end-session"):
            self.mode, self.remaining = "stopped", 0.0
            return "Sesi selesai. Total fokus %s" % fmt(self.focus_seconds)
        if command == "add-five-minutes":
            if self.mode in ("focus", "paused", "break"):
                self.remaining += 300.0
                return "Ditambah 5 menit"
            return "Tidak ada timer yang berjalan"
        if command in ("status", "how-much-time"):
            return "Status: %s, sisa %s, total fokus %s, %d break" % (
                LABEL[self.mode], fmt(self.remaining), fmt(self.focus_seconds), self.breaks)
        return "Command tidak dikenal: %s" % command

    def snapshot(self):
        return {"mode": self.mode, "label": LABEL[self.mode], "remaining": fmt(self.remaining),
                "remaining_s": round(self.remaining, 1), "focus_total": fmt(self.focus_seconds),
                "breaks": self.breaks}
