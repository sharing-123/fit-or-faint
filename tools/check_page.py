"""Walk the real page: errors, sideways scroll, reader, stills. python tools/check_page.py OUTDIR [evidence] [w h]"""
import sys, os; from playwright.sync_api import sync_playwright
o = sys.argv[1]; ev = sys.argv[2] if len(sys.argv) > 2 else 'evidence.json'; w, h = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (1440, 900); os.makedirs(o, exist_ok=True); base = os.environ.get('BASE', 'http://localhost:8797/')
with sync_playwright() as p:
    b = p.chromium.launch(channel='chrome', args=['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist']); c = b.new_context(viewport=dict(width=w, height=h), has_touch=w < 800, is_mobile=w < 800, reduced_motion=os.environ.get('RM', 'no-preference')); g = c.new_page(); log = []
    g.on('console', lambda m: log.append(m.type + ' ' + m.text[:300]) if m.type in ('error', 'warning') else None); g.on('pageerror', lambda e: log.append('PAGEERROR ' + str(e)[:400])); g.on('requestfailed', lambda r: log.append('FAILED ' + r.url)); g.on('response', lambda r: log.append(f'{r.status} {r.url}') if r.status >= 400 else None)
    g.goto(base + ('?e=' + ev if ev != 'evidence.json' else ''), timeout=60000); g.wait_for_selector('.rd-say h3', state='attached', timeout=150000)
    for i, id in enumerate(g.evaluate("[...document.querySelectorAll('.ch')].map(x => x.id)")):
        g.evaluate(f"scrollTo(0, document.getElementById('{id}').offsetTop + document.getElementById('{id}').offsetHeight * .3)"); g.wait_for_timeout(1500); g.screenshot(path=f'{o}/{i}_{id}.jpg', type='jpeg', quality=80)
    g.evaluate("document.getElementById('read').scrollIntoView()"); g.wait_for_timeout(3000); g.screenshot(path=f'{o}/a_read.jpg', type='jpeg', quality=85)
    g.evaluate("document.querySelector('.rd-bar')?.click()"); T = g.evaluate("document.querySelector('.rd-say').innerText"); H = g.evaluate('document.body.scrollHeight'); y0 = g.evaluate("document.getElementById('after').offsetTop"); k = 0; y = y0
    while y < H and k < 14: g.evaluate(f'scrollTo(0,{y})'); g.wait_for_timeout(350); g.screenshot(path=f'{o}/z{k:02d}.jpg', type='jpeg', quality=80); y += h - 40; k += 1
    print('sideways', g.evaluate('document.documentElement.scrollWidth - innerWidth'), 'height', H, 'reader:', T[:160].replace('\n', ' | ')); print('small targets', g.evaluate("[...document.querySelectorAll('button,a.btn,select,label.file')].filter(e=>{const r=e.getBoundingClientRect();return r.width&&r.height<(innerWidth<800?38:26)}).map(e=>e.textContent.slice(0,20)).slice(0,8)")); print('\n'.join(dict.fromkeys(log)) or 'no errors')
