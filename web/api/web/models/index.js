// GET /api/web/models -> {models: [...uploaded registry entries, models.json shape]}; the page merges them with
// the built-in glass/webgpu/models.json (built-ins win on collisions).
import {route, json, registry} from '../../../server/context.js';
import {publicEntry, MAX_UPLOAD_BYTES} from '../../../server/registry.js';

export const GET = route(async () => json(200, {models: (await registry.list()).map(publicEntry), maxUploadBytes: MAX_UPLOAD_BYTES}));
