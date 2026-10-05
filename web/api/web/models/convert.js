// POST /api/web/models/convert {staging, name, meta}: start a .pth/.pt -> ONNX conversion job (Vercel Sandbox).
// Answers at once with the job; the sandbox boot, install and converter start continue under waitUntil.
import {waitUntil} from '@vercel/functions';
import {route, json, body, converter} from '../../../server/context.js';
import {normalizeMeta} from '../../../server/registry.js';
import {publicJob} from '../../../server/convert.js';

export const POST = route(async request => {
  const {staging, name, meta} = await body(request);
  const job = await converter.create({staging, name, meta: normalizeMeta(meta || {})});
  waitUntil(converter.boot(job));
  return json(202, {job: publicJob(job)});
});
