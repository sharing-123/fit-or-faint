"""python tools/map.py   Coastlines and Indonesian regencies for the page. Needs data/geo (geoBoundaries IDN ADM2, Natural Earth 110m, the 62 regencies of Perpres 63/2020)."""
import json; from shapely.geometry import shape
W = json.load(open('data/geo/world.geojson', encoding='utf8'))['features']; I = json.load(open('data/geo/idn2.geojson', encoding='utf8'))['features']; L = json.load(open('data/geo/t62.json')); norm = lambda s: s.lower().replace('-', '').replace(' ', ''); T = {norm(x) for x in L}
def rings(g, tol, least, k):
    P = sorted(g.geoms if g.geom_type == 'MultiPolygon' else [g], key=lambda p: -p.area); o = []
    for i, p in enumerate(P):
        if i and p.area < least: continue
        c = [(round(x * k), round(y * k)) for x, y in p.exterior.simplify(tol).coords]; c = [a for j, a in enumerate(c) if not j or a != c[j - 1]]
        if len(c) < 4: x, y = p.representative_point().coords[0]; c = [(round((x + a) * k), round((y + b) * k)) for a, b in ((-.03, 0), (0, .03), (.03, 0), (0, -.03))]
        f = [c[0][0], c[0][1]]
        for a, b in zip(c[1:], c): f += [a[0] - b[0], a[1] - b[1]]     # steps, not places: smaller file
        o.append(f)
    return o
world = [r for f in W if f['properties']['ADM0_A3'] not in ('ATA', 'IDN') for r in rings(shape(f['geometry']), .25, .6, 10)]; reg = []
for f in I:
    g = shape(f['geometry']).buffer(0); n = f['properties']['shapeName']; hot = norm(n) in T; p = g.representative_point(); q = dict(r=rings(g, .02, .004, 100)); q.update(n=n, c=[round(p.x, 2), round(p.y, 2)]) if hot else None; reg.append(q)
assert sum('n' in q for q in reg) == 62; s = json.dumps(dict(world=world, reg=reg), separators=(',', ':'), ensure_ascii=False); open('docs/map.json', 'w', encoding='utf8', newline='\n').write(s); print(len(s) // 1000, 'kB', len(world), len(reg))
