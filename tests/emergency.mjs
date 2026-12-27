// node tests/emergency.mjs   Doses and phases of the attack clock against the printed AES 2016 algorithm.
import assert from 'node:assert'; import { doses, phase } from '../docs/emergency.js'; const g = (l, i) => l.find(d => d.id === i), a = (d, lo, hi = lo) => assert.deepEqual([d.lo, d.hi], [lo, hi]);
assert.deepEqual([0, 4.99, 5, 19.9, 20, 39.9, 40, 90].map(phase), [0, 0, 1, 1, 2, 2, 3, 3]);
for (const [w, m] of [[13, 5], [40, 5], [40.1, 10], [70, 10]]) a(g(doses(w).first, 'midazolam'), m); assert(g(doses(12.9).first, 'midazolam').none);
let d = doses(20); a(g(d.first, 'lorazepam'), 2); a(g(d.first, 'diazepam'), 3, 4); a(g(d.firstElse, 'phenobarbital'), 300); a(g(d.firstElse, 'diazepam_pr'), 4, 10); a(g(d.second, 'levetiracetam'), 1200); a(g(d.second, 'valproate'), 800); a(g(d.second, 'fosphenytoin'), 400);
d = doses(100); a(g(d.first, 'lorazepam'), 4); a(g(d.first, 'diazepam'), 10); a(g(d.firstElse, 'diazepam_pr'), 20); a(g(d.second, 'levetiracetam'), 4500); a(g(d.second, 'valproate'), 3000); a(g(d.second, 'fosphenytoin'), 1500); console.log('attack clock ok');
