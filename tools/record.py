"""Animated WebP for the README. python tools/record.py [banner journey scenes mobile og]   (server on 8797)"""
import sys, io; from PIL import Image; from playwright.sync_api import sync_playwright
J = sys.argv[1:] or ['banner', 'journey', 'scenes', 'og']; URL = 'http://localhost:8797/?capture'
def save(F, n, w, fps, q=70): S = [f.resize((w, f.height * w // f.width), Image.LANCZOS) for f in F]; S[0].save(f'assets/{n}.webp', save_all=True, append_images=S[1:], duration=round(1000/fps), loop=0, quality=q, method=4); import os; print(n, len(S), round(os.path.getsize(f'assets/{n}.webp')/1e6, 2), 'MB', flush=True)
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist'])
    def page(w, h): g = b.new_page(viewport=dict(width=w, height=h)); g.goto(URL, timeout=60000); g.wait_for_selector('body.ready', timeout=90000); return g
    shot = lambda g: Image.open(io.BytesIO(g.screenshot(type='jpeg', quality=93))).convert('RGB'); css = '.ch,#after,header,#rail{display:none!important}'
    if 'banner' in J or 'og' in J:
        g = page(1600, 600); g.add_style_tag(content=css + '#t{position:fixed;left:84px;top:0;bottom:0;z-index:9;display:flex;flex-direction:column;justify-content:center;font-family:Cormorant;color:#f6ece0}#t b{font-weight:500;font-size:150px;line-height:.88;letter-spacing:-.02em}#t i{color:#e2a27a}#t span{font:400 25px "Instrument Sans";color:#d9c6bd;margin-top:26px;max-width:600px;line-height:1.4}')
        g.evaluate("""() => { const d = document.createElement('div'); d.id = 't'; d.innerHTML = '<b>Fit <i>or</i><br>faint?</b><span>An offline AI that reads the ECG after a first seizure and finds the hearts that imitate one.</span>'; document.body.append(d); }""")
        if 'banner' in J: F = []; N = 64; [(g.evaluate(f'world.clip("balance", {.35 + .55 * (i / N if i < N/2 else 1 - i / N) * 2 * .5 + .1})'), F.append(shot(g))) for i in range(N)]; save(F, 'banner', 1400, 14)
        if 'og' in J: g.set_viewport_size(dict(width=1200, height=630)); g.wait_for_timeout(500); g.evaluate('world.clip("balance", .7)'); shot(g).save('docs/og.jpg', quality=88); print('og')
        g.close()
    if 'journey' in J or 'scenes' in J:
        g = page(1280, 720); g.add_style_tag(content=css); ids = g.evaluate('world.ids')
        if 'journey' in J: N = 240; F = []; [(g.evaluate(f'world.journey({i / (N - 1)})'), F.append(shot(g))) for i in range(N)]; save(F, 'journey', 1100, 14, 62)
        if 'scenes' in J:
            for s in ids: N = 44; F = []; [(g.evaluate(f'world.clip("{s}", {.15 + .75 * i / (N - 1)})'), F.append(shot(g))) for i in range(N)]; save(F + [F[-1]] * 14, s, 800, 14, 66)
