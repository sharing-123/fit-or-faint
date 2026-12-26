"""Contact sheet of the 3D scenes. python tools/shoot.py OUT.jpg [evidence] [w h] [ids] [u]"""
import sys, io; from PIL import Image; from playwright.sync_api import sync_playwright
out = sys.argv[1]; ev = sys.argv[2] if len(sys.argv) > 2 else 'evidence.json'; w, h = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1280, 720); ids = sys.argv[5].split(',') if len(sys.argv) > 5 and sys.argv[5] != '-' else None; us = [float(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 else [.8]
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--mute-audio']); g = b.new_page(viewport=dict(width=w, height=h)); log = []
    g.on('console', lambda m: log.append(m.type + ' ' + m.text[:300]) if m.type in ('error', 'warning') else None); g.on('pageerror', lambda e: log.append('PAGEERROR ' + str(e)[:400]))
    g.goto(f'http://localhost:8797/?capture&e={ev}', timeout=60000)
    try: g.wait_for_selector('body.ready', timeout=70000)
    except Exception as e: print('not ready'); print('\n'.join(log)); sys.exit(1)
    all_ids = g.evaluate('world.ids'); I = []
    for i in ids or all_ids:
        for u in us: g.evaluate(f'world.clip("{i}", {u})'); I.append(Image.open(io.BytesIO(g.screenshot(type='jpeg', quality=90))))
    c = 2 if w > h else 4; tw = 960 if c == 2 else 380; th = tw * h // w; S = Image.new('RGB', (tw * c, th * -(-len(I) // c)))
    for k, im in enumerate(I): S.paste(im.resize((tw, th), Image.LANCZOS), (k % c * tw, k // c * th))
    S.save(out, quality=85); print(len(I), 'frames', g.evaluate('world.scene.children.length')); print('\n'.join(dict.fromkeys(log)))
