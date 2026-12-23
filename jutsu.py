"""Stage 6: turn "which seal is shown right now" into confirmed seals and jutsu.

main.py calls update() once per frame. This file knows nothing about the
camera or the screen, it only watches the seal names go by.
"""

from collections import deque

# The jutsu and the seals needed, in order. Change these however you like!
# The names must match the seals YOLO knows (see seals.py).
# A seal used twice in a row (like "snake" twice) needs a short "let go"
# in between, otherwise holding it would count as only one.
JUTSUS = {
    "Fireball": ["tiger", "horse", "snake"],
    "Thunder": ["ram", "snake", "snake"],
    "Chakra Blast": ["horse", "ram", "tiger"],
    "Smoke Bomb": ["snake", "tiger"],
    "Shadow Clone": ["ram", "horse"],
}

# What each jutsu LOOKS like (see effects.py: "fire", "lightning", "chakra", "smoke" or "clone")
JUTSU_EFFECTS = {
    "Fireball": "fire",
    "Thunder": "lightning",
    "Chakra Blast": "chakra",
    "Smoke Bomb": "smoke",
    "Shadow Clone": "clone",
}

# What each jutsu SOUNDS like (files in the assets folder)
JUTSU_SOUNDS = {
    "Fireball": "jutsu.wav",
    "Thunder": "thunder.wav",
    "Chakra Blast": "chakra.wav",
    "Smoke Bomb": "smoke.wav",
    "Shadow Clone": "smoke.wav",
}

HOLD_TIME = 0.5          # seconds a seal must be held steadily to count
RELEASE_TIME = 0.15      # seconds of "no seal" that count as letting go
DROPOUT_GRACE = 0.3      # if the seal is missed for less than this in the middle of a hold,
                         # the hold carries on (cameras and YOLO miss a few frames sometimes)
SEQUENCE_TIMEOUT = 3.0   # forget the seals so far if you pause this long


class SealSequence:
    """Remembers the recently confirmed seals and spots when they spell a jutsu."""

    def __init__(self):
        longest = max(len(seals) for seals in JUTSUS.values())
        self.history = deque(maxlen=longest)  # confirmed seals, oldest first

        self.candidate = None        # the seal being shown right now (None = no seal)
        self.held_for = 0.0          # how many seconds it has really been seen (missed frames don't count)
        self.last_seen = None        # when a seal was last seen, if the hold is still going
        self.none_since = None       # when the current "no seal" stretch began (None = a seal is shown)
        self.counted = False         # did this hold already count as a confirmed seal?
        self.released = True         # have we let go since the last confirmed seal?
        self.last_confirmed = None   # the most recent confirmed seal
        self.last_confirm_time = 0.0

    def hold_progress(self, now):
        """How far along the 0.5 s hold is, from 0 to 1 (for a progress bar)."""
        if self.candidate is None:
            return 0.0
        if self.counted:
            return 1.0
        return min(1.0, self.held_for / HOLD_TIME)

    def update(self, seal, now):
        """Call once per frame with the current seal name (or None) and the time in seconds.
        Returns (confirmed seal or None, jutsu name or None)."""
        # Paused too long? Start over. (But not while the next seal is already being held.)
        # We keep last_confirmed, so a seal you are STILL holding can't count again.
        holding_next = self.candidate is not None and not self.counted
        if self.history and not holding_next and now - self.last_confirm_time > SEQUENCE_TIMEOUT:
            self.history.clear()

        # No seal this frame
        if seal is None:
            if self.none_since is None:
                self.none_since = now          # the "no seal" stretch just began
            none_for = now - self.none_since
            if none_for >= RELEASE_TIME:
                self.released = True           # long enough to count as "letting go"
            # A short dropout in the middle of a hold that hasn't counted yet is
            # forgiven: the hold timer pauses instead of starting over.
            self.last_seen = None
            if self.candidate is not None and not self.counted and none_for < DROPOUT_GRACE:
                return None, None
            self.candidate = None
            self.counted = False
            return None, None
        self.none_since = None

        # Did the shown seal change? Then the hold timer starts again.
        if seal != self.candidate:
            self.candidate = seal
            self.held_for = 0.0
            self.last_seen = None
            self.counted = False

        # Add the time since the last frame, but only if the seal was seen in that frame too
        if self.last_seen is not None:
            self.held_for += now - self.last_seen
        self.last_seen = now

        # A seal is shown. Has it been held long enough, and not counted yet?
        if self.held_for < HOLD_TIME or self.counted:
            return None, None
        self.counted = True  # whatever happens below, this hold is now dealt with

        # The same seal as last time only counts again if hands were let go in between
        if seal == self.last_confirmed and not self.released:
            return None, None

        # Confirmed!
        self.history.append(seal)
        self.last_confirmed = seal
        self.last_confirm_time = now
        self.released = False

        jutsu = self.find_match()
        if jutsu:
            self.history.clear()      # start fresh for the next jutsu
        return seal, jutsu

    def find_match(self):
        """Do the newest confirmed seals spell one of the jutsu?"""
        recent = list(self.history)
        for name, seals in JUTSUS.items():
            if recent[-len(seals):] == seals:
                return name
        return None
