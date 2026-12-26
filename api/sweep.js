// Daily: remove sealed links older than 72 hours.
import { list, del } from '@vercel/blob';
export async function GET() {
  let cursor, n = 0; do { const r = await list({ prefix: 's/', cursor }); const g = r.blobs.filter(b => Date.now() - new Date(b.uploadedAt).getTime() > 72 * 3600e3); if (g.length) await del(g.map(b => b.url)); n += g.length; cursor = r.hasMore ? r.cursor : null; } while (cursor);
  return Response.json({ removed: n });
}
