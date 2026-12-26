// Sealed ECG links. The browser encrypts the trace (AES-GCM) and keeps the key in the link after '#', which browsers never send.
// This function only ever sees ciphertext, and forgets it after 72 hours.
import { put, get, list, del } from '@vercel/blob';
import { randomBytes } from 'node:crypto';
const LIFE = 72 * 3600e3, MAX = 60000, FULL = 1000, ID = /^[A-Za-z0-9_-]{12}$/;
const head = { 'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': 'Content-Type', 'Access-Control-Allow-Methods': 'GET, POST, OPTIONS', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff' };
const say = (code, o) => Response.json(o, { status: code, headers: head });
const old = b => Date.now() - new Date(b.uploadedAt).getTime() > LIFE;
export const OPTIONS = () => new Response(null, { status: 204, headers: head });
export async function POST(req) {
  const b = new Uint8Array(await req.arrayBuffer());
  if (b.length < 40 || b.length > MAX || b[0] !== 70 || b[1] !== 70 || b[2] !== 49) return say(400, { error: 'Not a sealed ECG.' });
  const { blobs } = await list({ prefix: 's/', limit: FULL }), gone = blobs.filter(old); if (gone.length) await del(gone.map(x => x.url));
  if (blobs.length - gone.length >= FULL) return say(503, { error: 'The mailbox is full. Try again tomorrow.' });
  const id = randomBytes(9).toString('base64url'); await put('s/' + id, Buffer.from(b), { access: 'private', addRandomSuffix: false, contentType: 'application/octet-stream' });
  return say(200, { id, hours: 72 });
}
export async function GET(req) {
  const id = new URL(req.url).searchParams.get('id') || ''; if (!ID.test(id)) return say(400, { error: 'Bad link.' });
  const r = await get('s/' + id, { access: 'private' }).catch(() => null); if (!r || !r.stream) return say(404, { error: 'This link has expired.' });
  if (old(r.blob)) { await del(r.blob.url); return say(404, { error: 'This link has expired.' }); }
  return new Response(r.stream, { headers: { ...head, 'Content-Type': 'application/octet-stream' } });
}
