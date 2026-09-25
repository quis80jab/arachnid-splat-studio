import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {APP} from './weave.mjs';
import {createBagReview} from './bag-review-core.mjs';

const rosbag = await import(pathToFileURL(path.join(APP, 'lib/rosbag.mjs')));

// The review logic lives in bag-review-core.mjs so the web build can run it
// over HTTP Range reads. Here it resolves file paths: the stat signature
// invalidates a cached index when the file changes, and the descriptor is
// closed after every request.
function resolveFile(file) {
  const key = path.resolve(file);
  const stat = fs.statSync(key, {bigint: true});
  if (!stat.isFile()) throw Object.assign(new Error('Bag source must be a regular file'), {code: 'BAG_INVALID', statusCode: 422});
  const source = rosbag.fileSource(key);
  return {key, source, signature: [stat.dev, stat.ino, stat.size, stat.mtimeNs, stat.ctimeNs].join(':'), close: () => source.close()};
}

const review = createBagReview({rosbag, resolveFile});
export const BAG_REVIEW_LIMITS = review.BAG_REVIEW_LIMITS;

/** JSON-safe exact message indexes. `chunk` is zero-based; `off` is within
 * its inflated record stream. `ordinal` is per connection in physical order. */
export const readBagIndex = review.readBagIndex;

/** One decoded ROS1 message; image `data` stays base64 across the HTTP seam. */
export const readBagMessage = review.readBagMessage;
