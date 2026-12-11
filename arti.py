"""Steadier arms and hands, and where the dumbbell is.

The pose model loses the ends of the arms first: a fast arm, an arm over the head, a hand that
holds a dumbbell or passes in front of the face. Then an elbow or a wrist jumps, left and right
swap, or a forearm comes out longer than the person's arm. LimbGuard fixes those frames before
anything else reads them:

- left and right swapped from one frame to the next are swapped back: the whole body when the
  shoulders swapped too, else only the arms. Arms almost on top of each other (side view) are left
  alone: there a swap cannot be told from noise, and it changes little;
- a bone can look shorter (it points at the webcam) but never longer than it is: an upper arm,
  forearm or hand longer than the person's own is brought back to its length. Lengths are learnt
  as a share of the torso, so they hold when the person comes closer or steps back;
- an elbow or wrist the model is unsure of that jumps further than an arm can move in one frame
  keeps its last position relative to the joint before it, for half a second at most; after that
  the model is believed until it is sure again. Unsure alone is not enough: the model often puts an
  unsure joint in the right place, and holding it would hold a moving arm still. Hand points the
  model cannot see stay on the hand where they were.

Dumbbell: the handle sits in the fist, along the line of the knuckles (index to little finger).
"""
from collections import deque

import numpy as np

# shoulder, elbow, wrist, then the hand points (little finger, index, thumb), per side
ARM_L = (11, 13, 15, 17, 19, 21)
ARM_R = (12, 14, 16, 18, 20, 22)
SWAP = list(range(33))                     # the arms swapped, shoulders kept
for _a, _b in zip(ARM_L[1:], ARM_R[1:]):
    SWAP[_a], SWAP[_b] = _b, _a
LR = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
      (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
FLIP = list(range(33))                     # the whole body swapped
for _a, _b in LR:
    FLIP[_a], FLIP[_b] = _b, _a
ENDS = [13, 14, 15, 16]                    # elbows and wrists: what tells a swap


class LimbGuard:
    SURE = 0.75        # visibility above which a bone is used to learn its length
    UNSURE = 0.45      # below this a joint is not trusted
    LONGER = 1.15      # how much longer than learnt a bone may look (noise, the model's own error)
    JUMP = 0.9         # a jump longer than this many bone lengths in one frame is a glitch, when unsure
    HOLD = 0.5         # seconds a joint is held before the model is believed again
    SWAP_MAX = 0.5     # a swap lasting longer than this is not the model's mistake: the labels are believed
    SAMPLES = 240      # bone lengths kept to learn from (about 8 s)

    def __init__(self):
        self.prev = None
        self.t = None
        self.lengths = {}          # bone -> deque of lengths, as a share of the torso
        self.torso = None          # shoulders to hips, smoothed, in pixels
        self.held = {}             # joint -> since when it is held
        self.spent = set()         # joints whose hold ran out: the model is believed until it sees them
        self.swap_t = None         # since when frames are being swapped back
        self.fixed = 0             # frames changed so far (for the tests and the log)
        self.grips = {}            # side -> smoothed handle axis

    # ---------------------------------------------------------------- lengths
    def _torso(self, p, vis):
        if min(vis[11], vis[12], vis[23], vis[24]) > 0.5:
            n = float(np.linalg.norm((p[11] + p[12]) / 2 - (p[23] + p[24]) / 2))
            if n > 10:
                self.torso = n if self.torso is None else 0.8 * self.torso + 0.2 * n

    def _learn(self, p, vis):
        if self.torso is None:
            return
        for arm in (ARM_L, ARM_R):
            sh, el, wr = arm[:3]
            for a, b in ((sh, el), (el, wr), (wr, None)):
                key = (arm[0], a)
                if b is None:
                    hand = (p[arm[3]] + p[arm[4]]) / 2
                    ok = min(vis[wr], vis[arm[3]], vis[arm[4]]) > self.SURE
                    n = float(np.linalg.norm(hand - p[wr]))
                else:
                    ok = min(vis[a], vis[b]) > self.SURE
                    n = float(np.linalg.norm(p[b] - p[a]))
                if not ok or n <= 1:
                    continue
                r = n / self.torso
                q = self.lengths.setdefault(key, deque(maxlen=self.SAMPLES))
                # a length far above the usual one is the model's mistake, even when it says it is sure:
                # it must not teach the guard a longer arm (the median ignores the few long ones)
                if len(q) >= 10 and r > 1.4 * float(np.median(q)):
                    continue
                q.append(r)

    def length(self, side, joint):
        """The length in pixels, now, of the bone that starts at `joint` (shoulder, elbow or wrist),
        or None while it is not learnt."""
        arm = ARM_L if side == "L" else ARM_R
        q = self.lengths.get((arm[0], joint))
        # a bone pointing at the webcam looks shorter: its real length is near the longest seen
        return float(np.percentile(q, 90)) * self.torso if q and len(q) >= 15 and self.torso else None

    # ---------------------------------------------------------------- swaps
    def _unswap(self, p, vis, prev, t):
        """Left and right put back when the model swapped them for a moment."""
        keep = np.linalg.norm(p[ENDS] - prev[ENDS], axis=1).sum()
        arms = np.linalg.norm(p[SWAP][ENDS] - prev[ENDS], axis=1).sum()
        upper = self.length("L", 11) or self.length("R", 12) or (0.35 * self.torso if self.torso else 40.0)
        # the arms must be apart, and the swap must explain a real jump, not noise
        apart = np.linalg.norm(prev[[13, 15]] - prev[[14, 16]], axis=1).mean() > 0.5 * upper
        if not apart or keep < 0.6 * upper or arms > 0.5 * keep:
            self.swap_t = None
            return p, vis, False
        if self.swap_t is None:
            self.swap_t = t
        elif t - self.swap_t > self.SWAP_MAX:
            return p, vis, False                    # it stays so: the model is right, the guard was wrong
        sh_keep = np.linalg.norm(p[[11, 12]] - prev[[11, 12]], axis=1).sum()
        sh_flip = np.linalg.norm(p[[12, 11]] - prev[[11, 12]], axis=1).sum()
        m = FLIP if sh_flip < 0.5 * sh_keep else SWAP
        return p[m], vis[m], True

    # ---------------------------------------------------------------- the fix
    def _hold(self, j, bad, prev, t):
        """True while joint j is to be kept where it was: the model is unsure of it, for HOLD seconds."""
        if not bad:
            self.held.pop(j, None)
            self.spent.discard(j)
            return False
        if prev is None or j in self.spent:
            return False
        since = self.held.setdefault(j, t)
        if t - since < self.HOLD:
            return True
        self.held.pop(j, None)
        self.spent.add(j)
        return False

    def __call__(self, pts, vis, t):
        p = np.array(pts, dtype=float)
        vis = np.asarray(vis, dtype=float)
        dt = None if self.t is None else t - self.t
        if self.prev is not None and (dt is None or dt > 1.0):
            self.prev, self.held, self.spent, self.swap_t = None, {}, set(), None   # a long gap: start again
        prev = self.prev
        changed = False
        self._torso(p, vis)
        if prev is not None:
            p, vis, changed = self._unswap(p, vis, prev, t)
        self._learn(p, vis)
        for side, arm in (("L", ARM_L), ("R", ARM_R)):
            sh, el, wr = arm[:3]
            for parent, child, rest in ((sh, el, arm[2:]), (el, wr, arm[3:])):
                L = self.length(side, parent)
                if L is None:
                    continue
                moved, carry = np.zeros(2), False
                jump = prev is not None and dt is not None and dt < 0.15 and vis[child] < 0.8 and \
                    np.linalg.norm(p[child] - prev[child]) > self.JUMP * L
                if self._hold(child, jump, prev, t):
                    moved = p[parent] + (prev[child] - prev[parent]) - p[child]
                else:
                    d = p[child] - p[parent]
                    n = float(np.linalg.norm(d))
                    if n > self.LONGER * L:
                        moved, carry = d * (self.LONGER * L / n - 1.0), True
                if np.any(moved):
                    p[child] += moved
                    if carry:                      # a bone too long: what hangs from it comes along
                        for j in rest:
                            p[j] += moved
                    changed = True
            # hand points the model cannot see stay where they were on the hand, for a while
            for j in arm[3:]:
                if self._hold(j, vis[j] < self.UNSURE, prev, t):
                    p[j] = p[wr] + (prev[j] - prev[wr])
                    changed = True
            # the hand: a hand longer than learnt is brought back to the wrist
            L = self.length(side, wr)
            if L is not None:
                hand = (p[arm[3]] + p[arm[4]]) / 2
                n = float(np.linalg.norm(hand - p[wr]))
                if n > 1.6 * L:
                    k = 1.6 * L / n
                    for j in arm[3:]:
                        p[j] = p[wr] + (p[j] - p[wr]) * k
                    changed = True
        if changed:
            self.fixed += 1
        self.prev, self.t = p.copy(), t
        return p, vis

    # ---------------------------------------------------------------- dumbbell
    def grip(self, p, vis, side):
        """(centre, unit axis, half length) of a dumbbell held in that hand, or None when the hand is
        not seen. The axis follows the knuckles; without them it is across the forearm."""
        arm = ARM_L if side == "L" else ARM_R
        el, wr, pinky, index = arm[1], arm[2], arm[3], arm[4]
        if vis[wr] < 0.3:
            return None
        fore = p[wr] - p[el]
        nf = float(np.linalg.norm(fore))
        if nf < 1:
            return None
        if min(vis[pinky], vis[index]) > 0.4:
            centre = 0.3 * p[wr] + 0.35 * (p[pinky] + p[index])
            axis = p[index] - p[pinky]
        else:
            centre = p[wr] + fore / nf * 0.25 * nf
            axis = np.array([-fore[1], fore[0]])
        na = float(np.linalg.norm(axis))
        axis = axis / na if na > 1e-6 else np.array([1.0, 0.0])
        old = self.grips.get(side)
        if old is not None:
            if np.dot(old, axis) < 0:
                axis = -axis
            axis = 0.6 * old + 0.4 * axis
            axis /= max(float(np.linalg.norm(axis)), 1e-6)
        self.grips[side] = axis
        fl = self.length(side, el) or nf
        return centre, axis, 0.6 * fl


def dumbbell(guard, p, vis, ex, side_a):
    """Where to draw the dumbbell for this exercise: one hand for one-arm exercises, between the two
    hands when both hold it. None when there is no dumbbell or the hands are not seen."""
    if not ex.get("gear") or ex.get("kind") != "reps":
        return None
    if ex.get("asym"):
        return guard.grip(p, vis, side_a)
    a, b = guard.grip(p, vis, "L"), guard.grip(p, vis, "R")
    if a is None or b is None:
        return a or b
    centre = (a[0] + b[0]) / 2
    gap = b[0] - a[0]
    n = float(np.linalg.norm(gap))
    if n > 2.2 * a[2]:                       # hands far apart: not one dumbbell between them
        return None
    if n < 0.8 * a[2]:                       # hands together (goblet): the dumbbell stands upright
        axis = np.array([0.0, 1.0])
    else:
        axis = gap / n
    return centre, axis, max(a[2], b[2])
