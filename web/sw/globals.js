// Evaluated before every other module in the service-worker bundle: the
// shared Node-flavoured modules (APP rosbag reader, bag review core, S3
// listing) expect a Node Buffer and a minimal `process`.
import {Buffer} from 'buffer';
globalThis.Buffer ??= Buffer;
globalThis.process ??= {env: {}, cwd: () => '/', platform: 'browser'};
