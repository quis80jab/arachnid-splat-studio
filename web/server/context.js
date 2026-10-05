// Wiring for the /api/web/models/* functions: auth gate, JSON errors, the Blob-backed registry and the converter.
import * as blob from '@vercel/blob';
import {Sandbox} from '@vercel/sandbox';
import {authorized, unauthorized} from './auth.js';
import {createRegistry, HttpError} from './registry.js';
import {createConverter} from './convert.js';

export const registry = createRegistry(blob);
export const converter = createConverter({blob, registry, Sandbox});
export {blob};

export const json = (status, value) => new Response(JSON.stringify(value), {status, headers: {'content-type': 'application/json', 'cache-control': 'no-store'}});

/** Every model-upload route: Basic auth (same as middleware.js), same-origin writes, JSON errors without stack traces. */
export function route(handler) {
  return async request => {
    if (!authorized(request)) return unauthorized();
    if (request.method !== 'GET') {
      const origin = request.headers.get('origin');
      if (origin && origin !== new URL(request.url).origin) return json(403, {error: 'Upload models from this Studio window'});
    }
    if (!process.env.BLOB_READ_WRITE_TOKEN) return json(503, {error: 'Model store is not configured for this deployment'});
    try { return await handler(request); }
    catch (error) {
      const status = error instanceof HttpError ? error.status : 500;
      if (status >= 500) console.error(error);
      return json(status, {error: status >= 500 ? `Model upload failed: ${error.message}` : error.message, ...(error.problems ? {problems: error.problems} : {}), ...(error.onnx ? {onnx: error.onnx} : {})});
    }
  };
}
export const body = async (request, limit = 64 * 1024) => {
  const text = await request.text();
  if (text.length > limit) throw new HttpError(413, 'Request too large');
  try { return JSON.parse(text || '{}'); } catch { throw new HttpError(400, 'Invalid JSON'); }
};
