"""Checks that jutsu.py counts seals correctly. No camera needed.

Each test plays a made-up list of (seal, seconds) at 30 frames per second.
Run it with:  .\\venv\\Scripts\\python.exe -m unittest test_jutsu
"""

import unittest

from jutsu import JUTSUS, SealSequence

FRAME = 1 / 30


def play(steps):
    """Feed the steps to a new SealSequence. Returns (confirmed seals, jutsu made)."""
    sequence = SealSequence()
    seals, jutsus = [], []
    frame = 0
    for seal, seconds in steps:
        for _ in range(round(seconds / FRAME)):
            confirmed, jutsu = sequence.update(seal, frame * FRAME)
            if confirmed:
                seals.append(confirmed)
            if jutsu:
                jutsus.append(jutsu)
            frame += 1
    return seals, jutsus


class TestSealSequence(unittest.TestCase):

    def test_every_jutsu_works(self):
        for name, seals in JUTSUS.items():
            steps = []
            for seal in seals:
                steps += [(seal, 0.7), (None, 0.3)]
            self.assertEqual(play(steps), (seals, [name]))

    def test_seal_still_held_after_a_jutsu_does_not_count_again(self):
        steps = [("snake", 0.7), ("tiger", 0.8), (None, FRAME), ("tiger", 0.8), ("horse", 0.7), ("snake", 0.7)]
        self.assertEqual(play(steps), (["snake", "tiger", "horse", "snake"], ["Smoke Bomb"]))

    def test_seal_still_held_after_the_timeout_does_not_count_again(self):
        self.assertEqual(play([("tiger", 4.0), (None, FRAME), ("tiger", 1.0)])[0], ["tiger"])

    def test_same_seal_counts_again_after_letting_go(self):
        steps = [("snake", 0.7), ("tiger", 0.8), (None, 0.3), ("tiger", 0.7), ("horse", 0.7), ("snake", 0.7)]
        self.assertEqual(play(steps)[1], ["Smoke Bomb", "Fireball"])

    def test_flicker_is_not_a_hold(self):
        self.assertEqual(play([("tiger", 2 * FRAME), (None, 8 * FRAME)] * 6)[0], [])

    def test_a_few_missed_frames_are_forgiven(self):
        self.assertEqual(play([("tiger", 0.3), (None, 0.1), ("tiger", 0.4)])[0], ["tiger"])

    def test_timeout_does_not_interrupt_a_hold(self):
        steps = [("tiger", 0.7), (None, 2.4), ("horse", 0.7), ("snake", 0.7)]
        self.assertEqual(play(steps)[1], ["Fireball"])

    def test_long_pause_starts_over(self):
        steps = [("tiger", 0.7), (None, 4.0), ("horse", 0.7), ("snake", 0.7)]
        self.assertEqual(play(steps)[1], [])

    def test_progress_bar_empties_when_the_seal_is_gone(self):
        sequence = SealSequence()
        for i in range(10):
            sequence.update("tiger", i * FRAME)
        self.assertGreater(sequence.hold_progress(10 * FRAME), 0.5)
        for i in range(10, 25):
            sequence.update(None, i * FRAME)
        self.assertEqual(sequence.hold_progress(25 * FRAME), 0.0)


if __name__ == "__main__":
    unittest.main()
