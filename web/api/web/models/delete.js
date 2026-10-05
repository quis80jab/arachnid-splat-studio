// POST|DELETE /api/web/models/delete?id=u-…: remove an uploaded model (registry entry + weights). Built-ins refuse.
import {route, json, registry} from '../../../server/context.js';

const remove = route(async request => { const entry = await registry.remove(new URL(request.url).searchParams.get('id') || ''); return json(200, {deleted: entry.id}); });
export const POST = remove, DELETE = remove;
