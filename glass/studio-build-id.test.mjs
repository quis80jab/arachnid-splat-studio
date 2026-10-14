import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {frontendBuildId, createBuildIdRoute} from './studio-build-id.mjs';

test('the front-end build id changes when a served browser file changes, not for tests / server modules', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'build-id-'));
  try {
    fs.mkdirSync(path.join(dir, 'reader'));
    fs.writeFileSync(path.join(dir, 'a.js'), 'x'); fs.writeFileSync(path.join(dir, 'reader', 'r.js'), 'y');
    const id = frontendBuildId(dir);
    assert.match(id, /^[0-9a-f]{16}$/);
    fs.writeFileSync(path.join(dir, 'server.mjs'), 'z'); fs.writeFileSync(path.join(dir, 'a.test.js'), 'z');
    assert.equal(frontendBuildId(dir), id);
    fs.writeFileSync(path.join(dir, 'reader', 'r.js'), 'yy');
    assert.notEqual(frontendBuildId(dir), id);
    let t = 0; const route = createBuildIdRoute(dir, {now: () => t});
    const first = route().buildId; fs.writeFileSync(path.join(dir, 'b.css'), 'q');
    assert.equal(route().buildId, first, 'cached within the ttl'); t = 5000;
    assert.notEqual(route().buildId, first);
  } finally { fs.rmSync(dir, {recursive: true, force: true}); }
});
