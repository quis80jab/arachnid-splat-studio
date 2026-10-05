// POST /api/web/models/token: Vercel Blob client-upload handshake. The browser uploads the file straight to the
// PRIVATE store (multipart, any size up to 1 GB) with a token that only allows staging/<uuid>.<onnx|pt|pth>,
// expires in 30 minutes and cannot overwrite. No upload-completed callback: the page calls /publish or /convert.
import {handleUpload} from '@vercel/blob/client';
import {route, json, body} from '../../../server/context.js';
import {HttpError, STAGING, MAX_UPLOAD_BYTES} from '../../../server/registry.js';

export const POST = route(async request => {
  const payload = await body(request);
  if (payload?.type !== 'blob.generate-client-token') throw new HttpError(400, 'Only client-token requests are accepted here');
  const result = await handleUpload({request, body: payload, onBeforeGenerateToken: async pathname => {
    if (!STAGING.test(pathname)) throw new HttpError(400, 'Uploads go to staging/<uuid>.onnx|.pt|.pth only');
    return {maximumSizeInBytes: MAX_UPLOAD_BYTES, addRandomSuffix: false, allowOverwrite: false, validUntil: Date.now() + 30 * 60 * 1000,
      allowedContentTypes: ['application/octet-stream']};
  }});
  return json(200, result);
});
