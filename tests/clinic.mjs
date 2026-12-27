// node tests/clinic.mjs   The story score and the decision table, against the published points.
import assert from 'node:assert'; import { ITEMS, total, decide } from '../docs/clinic.js';
assert.deepEqual(ITEMS.map(x => x[0]), [2, 1, 1, 1, 1, 1, -2, -2, -2]); assert.equal(total(Array(9).fill(1)), 1); assert.equal(total(Array(9).fill(-1)), 0); assert.equal(total([0, 0, 0, 0, 1, 0, 1, 1, 1]), -5);
for (const s of [null, -4, 0, 1, 6]) for (const g of [null, 'quiet', 'alarm']) assert.equal(decide(s, 'alarm', g), 'heart');   // the heart always wins
assert.equal(decide(0, 'quiet', 'quiet'), 'faint'); assert.equal(decide(1, 'quiet', null), 'brain'); assert.equal(decide(1, null, null), 'brain_noecg'); assert.equal(decide(null, 'quiet', 'quiet'), 'open'); console.log('clinic ok');
