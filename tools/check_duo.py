"""Run the two-organ reader in a real browser on every sample and compare with Python. python tools/check_duo.py OUTDIR [w h]"""
import sys, os, json, numpy as np; from playwright.sync_api import sync_playwright
o = sys.argv[1]; w, h = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (1440, 900); os.makedirs(o, exist_ok=True); D = json.load(open('docs/app/two-organ.json'))['items']; worst = 0
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist']); g = b.new_context(viewport=dict(width=w, height=h), has_touch=w < 800, is_mobile=w < 800).new_page(); log = []; big = []
    g.on('console', lambda m: log.append(m.text[:300]) if m.type in ('error', 'warning') else None); g.on('pageerror', lambda e: log.append('PAGEERROR ' + str(e)[:300])); g.on('request', lambda r: big.append(r.url) if 'trees-' in r.url or 'eeg.bin' in r.url else None)
    g.goto(os.environ.get('BASE', 'http://localhost:8797/'), timeout=60000); g.wait_for_selector('#twin', state='attached', timeout=150000); g.wait_for_timeout(3000); print('EEG files fetched before scrolling:', len(big))
    g.evaluate("document.querySelector('#twin').scrollIntoView()"); g.wait_for_function('window.duo', timeout=90000)
    for i, d in enumerate(D):
        g.evaluate(f"document.querySelector('#twin').scrollIntoView(); duo.load({i})"); 
        try: g.wait_for_function(f"duo.state().done && duo.state().why && duo.state().mid === {d['mid']}", timeout=60000)
        except Exception: sys.exit(f"{d['title']} stuck " + str(g.evaluate("(s => [s.mid, s.done, s.z && s.z.filter(v => v !== undefined).length, !!s.why, document.querySelector('.duo-say').innerText, document.querySelector('#twin').getBoundingClientRect().top])(duo.state())")) + str(log))
        z = np.array(g.evaluate('duo.state().z')); gap = np.abs(z - np.array(d['check'])).max(); off = int((np.abs(z - np.array(d['check'])) > .02).sum()); worst = max(worst, gap); assert off < 5, off; print(d['title'], len(z), f'largest gap {gap:.4f}, {off} windows above 0.02', '|', g.inner_text('.duo-say').replace('\n', ' ')[:330]); g.wait_for_timeout(400); g.locator('#twin').screenshot(path=f'{o}/duo{i}.jpg', type='jpeg', quality=85)
    print('sideways', g.evaluate('document.documentElement.scrollWidth - innerWidth'), log or 'no errors'); assert worst < .1, worst     # a feature that rounds to the other side of one tree split moves the score by a few hundredths
