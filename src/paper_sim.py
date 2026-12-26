"""Render lead II as a photographed paper strip: grid, ink, tilt, uneven light, blur, sensor noise, JPEG."""
import io, numpy as np
from PIL import Image, ImageDraw, ImageFilter
def render(mv, rs, mm=None):
    mm = mm or rs.uniform(5, 9); S = 2; W, H = int(260 * mm), int(44 * mm); im = Image.new('RGB', (W*S, H*S), tuple(int(v) for v in rs.randint(236, 254, 3))); d = ImageDraw.Draw(im)
    red = rs.rand() < .8; c1, c2 = ((248, 200, 196), (238, 150, 146)) if red else ((214, 214, 214), (176, 176, 176))
    for ax, n in ((0, W), (1, H)):
        for k in range(int(n / mm) + 1):
            p = k * mm * S; big = k % 5 == 0; d.line([(p, 0), (p, H*S)] if ax == 0 else [(0, p), (W*S, p)], fill=c2 if big else c1, width=S * (2 if big else 1))
    up = np.interp(np.arange(0, 1000, .25), np.arange(1000), mv); cy = H*S*.55; x = 5*mm*S + np.arange(len(up)) / 400 * 25 * mm * S; y = np.clip(cy - up * 10 * mm * S, 4, H*S - 4)
    d.line(list(zip(x.tolist(), y.tolist())), fill=tuple(int(v) for v in rs.randint(10, 60, 3)), width=max(2, int(mm * S * rs.uniform(.25, .4))), joint='curve')
    im = im.resize((W, H), Image.LANCZOS).rotate(rs.uniform(-.8, .8), Image.BICUBIC, fillcolor=(235, 230, 228)); a = np.asarray(im, np.float32)
    g = np.linspace(0, 1, W)[None, :, None] * rs.uniform(-.3, .3) + np.linspace(0, 1, H)[:, None, None] * rs.uniform(-.2, .2) + rs.uniform(.75, 1.0); a = np.clip(a * g + rs.randn(H, W, 1) * rs.uniform(1, 6), 0, 255).astype(np.uint8)
    b = io.BytesIO(); Image.fromarray(a).filter(ImageFilter.GaussianBlur(rs.uniform(.2, .9))).save(b, 'JPEG', quality=int(rs.randint(45, 90))); return Image.open(b).convert('RGBA'), mm
