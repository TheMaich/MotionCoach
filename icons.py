"""Small line icons for the routines, drawn in code so they stay sharp at any size.

Every glyph is drawn on a 24 x 24 grid with the same round stroke.
"""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

import theme


def _line(p, *pts):
    path = QPainterPath(QPointF(*pts[0]))
    for q in pts[1:]:
        path.lineTo(*q)
    p.drawPath(path)


def _head(p, x, y, r):
    p.drawEllipse(QPointF(x, y), r, r)


def _sun(p):
    """Sun coming up over the horizon: the morning wake-up."""
    _line(p, (3, 18), (21, 18))
    p.drawArc(QRectF(7, 13, 10, 10), 0, 180 * 16)
    for a, b in (((12, 9.6), (12, 7.2)), ((6.9, 12.2), (5.2, 10.5)), ((17.1, 12.2), (18.8, 10.5)),
                 ((4.6, 15.2), (2.6, 14.6)), ((19.4, 15.2), (21.4, 14.6))):
        _line(p, a, b)


def _neck(p):
    """Head tilted towards one shoulder."""
    path = QPainterPath(QPointF(3.5, 21))
    path.quadTo(3.5, 16.5, 12, 16.5)
    path.quadTo(20.5, 16.5, 20.5, 21)
    p.drawPath(path)
    _line(p, (12, 16.5), (13.2, 12.6))
    _head(p, 14.6, 8.2, 4.2)
    p.drawArc(QRectF(3.4, 3.2, 9, 9), 100 * 16, 80 * 16)      # the movement, on the open side


def _arms(p):
    """Bust with both arms bent upwards: shoulders and arms."""
    _head(p, 12, 6, 2.5)
    _line(p, (3.6, 4.6), (3.6, 11.6), (20.4, 11.6), (20.4, 4.6))
    _line(p, (8.2, 11.6), (9.2, 20.8))
    _line(p, (15.8, 11.6), (14.8, 20.8))


def _legs(p):
    """A lunge seen from the side: legs and hips."""
    _line(p, (8, 5), (14, 5))
    _line(p, (11, 5), (17, 12), (17, 20), (20.5, 20))
    _line(p, (11, 5), (7.5, 13), (3.5, 19.5))


def _body(p):
    """Whole figure with arms and legs open."""
    _head(p, 12, 4.8, 2.5)
    _line(p, (12, 7.6), (12, 14.5))
    _line(p, (5.2, 7.2), (12, 10), (18.8, 7.2))
    _line(p, (7.2, 21.2), (12, 14.5), (16.8, 21.2))


def _tree(p):
    """Tree pose: standing on one leg, hands joined over the head."""
    _head(p, 12, 6.6, 2.3)
    _line(p, (12, 9.2), (12, 15))
    _line(p, (12, 15), (12, 21.6))
    _line(p, (12, 15), (16.6, 16.6), (12.4, 18.6))
    _line(p, (12, 10.4), (7.4, 7.6), (12, 1.8), (16.6, 7.6), (12, 10.4))


def _barbell(p):
    _line(p, (2.2, 12), (21.8, 12))
    p.save()
    p.setBrush(p.pen().color())
    p.setPen(Qt.PenStyle.NoPen)
    for x, w, h in ((3.4, 2.0, 7.5), (6.2, 2.6, 13.5), (15.2, 2.6, 13.5), (18.6, 2.0, 7.5)):
        p.drawRoundedRect(QRectF(x, 12 - h / 2, w, h), 0.8, 0.8)
    p.restore()


def _bar(p, y, x0=3.0, x1=21.0, plate=2.6):
    """Barbell seen from the front, as a line with a plate at each end."""
    _line(p, (x0, y), (x1, y))
    _line(p, (x0 + 1.6, y - plate), (x0 + 1.6, y + plate))
    _line(p, (x1 - 1.6, y - plate), (x1 - 1.6, y + plate))


def _flame(p):
    """Warm-up."""
    path = QPainterPath(QPointF(12, 2.6))
    path.cubicTo(13.2, 7.2, 18.6, 9.4, 18.6, 15)
    path.cubicTo(18.6, 18.9, 15.7, 21.4, 12, 21.4)
    path.cubicTo(8.3, 21.4, 5.4, 18.9, 5.4, 15)
    path.cubicTo(5.4, 12.4, 6.8, 10.6, 8.4, 9.2)
    path.cubicTo(8.8, 11.2, 9.6, 12.2, 10.6, 12.6)
    path.cubicTo(10.2, 8.8, 10.6, 5.4, 12, 2.6)
    p.drawPath(path)


def _lifter(p):
    """Standing figure pressing a dumbbell overhead with one arm: the whole body."""
    _bar(p, 3.4, 13.4, 20.6, 1.9)
    _head(p, 10.6, 6.6, 2.1)
    _line(p, (10.6, 9.2), (10.6, 15.4))
    _line(p, (7.2, 21.6), (10.6, 15.4), (14, 21.6))
    _line(p, (10.6, 10.6), (6.6, 14))
    _line(p, (10.6, 10.6), (15.4, 9), (17, 3.4))


def _squat(p):
    """Figure sitting back into a squat with the barbell on the shoulders."""
    _head(p, 13.4, 4.4, 2.1)
    _line(p, (11.4, 8.2), (6.4, 15), (14.6, 14.6), (12.6, 21), (16.2, 21))
    _line(p, (11.4, 8.2), (12.6, 12.2), (16.2, 10.4))
    p.save()
    p.setBrush(p.pen().color())
    p.drawRoundedRect(QRectF(16, 7.2, 2.8, 5.4), 1.0, 1.0)      # the dumbbell held upright at the chest
    p.restore()


def _curl(p):
    """Bent arm holding a dumbbell: arms and shoulders."""
    _line(p, (5, 3.4), (5, 9.4), (8.4, 20.6))
    _line(p, (5, 9.4), (9.4, 15.6), (16.6, 9.4))
    _line(p, (15, 6.8), (18.4, 12))
    p.save()
    pen = QPen(p.pen())
    pen.setWidthF(4.4)
    p.setPen(pen)
    _line(p, (14.7, 6.3), (15.0, 6.8))
    _line(p, (18.4, 12.0), (18.7, 12.5))
    p.restore()


def _lotus(p):
    """Sitting cross-legged with the hands on the knees."""
    _head(p, 12, 5.2, 2.3)
    _line(p, (12, 7.8), (12, 14.6))
    _line(p, (6.4, 15.4), (12, 9.6), (17.6, 15.4))
    _line(p, (3.6, 19.6), (12, 15.2), (20.4, 19.6))
    _line(p, (7, 20.4), (17, 20.4))


def _warrior(p):
    """Warrior pose: arms open, front knee bent, back leg straight."""
    _head(p, 12, 4.6, 2.2)
    _line(p, (12, 7), (12, 13.4))
    _line(p, (3.4, 9.2), (20.6, 9.2))
    _line(p, (12, 13.4), (17.6, 15.4), (17.6, 21.2))
    _line(p, (12, 13.4), (5, 21.2))


def _salute(p):
    """Standing with the arms stretched up: the full standing sequence."""
    _head(p, 12, 7.6, 2.1)
    _line(p, (12, 10), (12, 15.8))
    _line(p, (9.6, 21.8), (12, 15.8), (14.4, 21.8))
    _line(p, (8.4, 2.4), (12, 11), (15.6, 2.4))


def _ball(p):
    """Football: a circle with the central patch and the seams going out."""
    _head(p, 12, 12, 9)
    patch = [(12, 8.2), (15.6, 10.8), (14.2, 15), (9.8, 15), (8.4, 10.8)]
    _line(p, *patch, patch[0])
    for (x, y), (ox, oy) in zip(patch, ((12, 3), (20.6, 9.4), (17.6, 19.6), (6.4, 19.6), (3.4, 9.4))):
        _line(p, (x, y), (ox, oy))


def _tee(p):
    """Standing with the arms open at shoulder height: shoulder strength."""
    _head(p, 12, 4.8, 2.3)
    _line(p, (12, 7.4), (12, 14.6))
    _line(p, (2.6, 9.4), (21.4, 9.4))
    _line(p, (8.8, 21.4), (12, 14.6), (15.2, 21.4))


def _kneel(p):
    """Bodyweight squat seen from the side, arms forward."""
    _head(p, 11.6, 4.6, 2.2)
    _line(p, (10.4, 7.6), (6.6, 14.2), (14.4, 14.6), (12.2, 20.8), (16, 20.8))
    _line(p, (9.6, 9.4), (19.6, 9.4))


def _lying(p):
    """Lying on the back with one leg raised: stretching on the floor."""
    _line(p, (2.4, 20.6), (21.6, 20.6))
    _head(p, 4.8, 15.8, 2.2)
    _line(p, (7.2, 16.6), (14.4, 16.6), (21, 16.6))
    _line(p, (14.4, 16.6), (17.4, 4.4))
    _line(p, (9.4, 16.6), (15.6, 9.6))


def _dog(p):
    """Downward dog: hands and feet on the floor, hips high."""
    _line(p, (2.4, 20.6), (21.6, 20.6))
    _line(p, (4.2, 20.4), (11.6, 6.2), (19.8, 20.4))
    _line(p, (17.4, 20.4), (19.8, 20.4))
    _head(p, 6.2, 13.4, 2.0)


def _raise(p):
    """Arm raised sideways holding a dumbbell: shoulders with a weight."""
    _head(p, 9, 4.8, 2.2)
    _line(p, (9, 7.4), (9, 14.6))
    _line(p, (9, 9.2), (6.2, 15.4))
    _line(p, (9, 9.2), (18, 9.2))
    _line(p, (6.6, 21.4), (9, 14.6), (11.4, 21.4))
    p.save()
    p.setBrush(p.pen().color())
    p.drawRoundedRect(QRectF(18.4, 6.4, 2.8, 5.6), 1.0, 1.0)
    p.restore()


def _plumb(p):
    """Standing figure next to a plumb line: the posture check."""
    _head(p, 10, 4.8, 2.2)
    _line(p, (10, 7.4), (10, 14.6))
    _line(p, (7.4, 9.4), (10, 8.4), (12.6, 9.4))
    _line(p, (7.6, 21.4), (10, 14.6), (12.4, 21.4))
    for y in (2.4, 6.6, 10.8, 15.0):
        _line(p, (18.4, y), (18.4, y + 2.4))
    p.drawEllipse(QPointF(18.4, 20.2), 1.4, 1.4)


GLYPHS = dict(plumb=_plumb, ball=_ball, tee=_tee, kneel=_kneel, lying=_lying, dog=_dog, lateral=_raise, lotus=_lotus, warrior=_warrior, salute=_salute,
              sun=_sun, neck=_neck, arms=_arms, legs=_legs, body=_body, tree=_tree, barbell=_barbell,
              flame=_flame, lifter=_lifter, squat=_squat, curl=_curl)


def pixmap(name, size=44, tile=True, color=None):
    """Icon as a picture. With tile=True it sits on a dark rounded square, for lists."""
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    if tile:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(theme.BG))
        p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.2, size * 0.2)
    inset = size * (0.2 if tile else 0.02)
    k = (size - 2 * inset) / 24.0
    p.translate(inset, inset)
    p.scale(k, k)
    pen = QPen(QColor(color or theme.ACCENT), 1.9)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    GLYPHS.get(name, _body)(p)
    p.end()
    return pm


def icon(name, size=22, color=None):
    return QIcon(pixmap(name, size, tile=False, color=color))
