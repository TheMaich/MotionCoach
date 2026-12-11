"""Colours shared by the Qt interface and the OpenCV drawing on the video.

One hue per meaning, a little muted because the interface is dark, and greys tinted blue.
"""
import colorsys

ACCENT = "#5cc4e4"      # what is active, progress
OK = "#9bd36a"          # correct, completed
WARN = "#eda84e"        # to adjust
BAD = "#e86f6f"         # wrong
INFO = "#a9a2ea"        # what comes next

BG_DEEP = "#12151c"     # behind the video
BG_APP = "#1a1d26"      # window
BG = "#232733"          # panel
SURFACE = "#2c313d"     # charts, fields
RAISED = "#3a4050"      # buttons, inactive chips
LINE = "#4b5263"
FAINT = "#5c6477"
MUTED = "#9aa3b5"
SOFT = "#d3d8e3"        # long text
TEXT = "#f1f3f8"
INK = "#10131a"         # dark text and outlines


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def bgr(h):
    return rgb(h)[::-1]


def ink_on(h):
    """Text colour for a coloured background: a dark shade of the same hue instead of plain black."""
    r, g, b = (v / 255.0 for v in rgb(h))
    hue, sat, _ = colorsys.rgb_to_hsv(r, g, b)
    r, g, b = colorsys.hsv_to_rgb(hue, min(1.0, sat * 1.2 + 0.15), 0.19)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))
