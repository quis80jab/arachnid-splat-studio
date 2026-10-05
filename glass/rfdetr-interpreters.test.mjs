import test from 'node:test';
import assert from 'node:assert/strict';
import {rfdetrLine, rfdetrInterpreterLine, rfdetrPython, rfdetrPythonEnvName, rfdetrRemoteVenv} from './rfdetr-interpreters.mjs';

test('rfdetr line parsing ignores patch, suffix and garbage', () => {
  assert.equal(rfdetrLine('1.11.2'), '1.11'); assert.equal(rfdetrLine('1.10.1-double'), '1.10'); assert.equal(rfdetrLine(' 2.0'), '2.0');
  for (const bad of [null, undefined, '', 'v1.11', '1', 11]) assert.equal(rfdetrLine(bad), null, String(bad));
});

test('the checkpoint rfdetr_version picks the interpreter: base line keeps the original venvs, newer lines get their own', () => {
  const home = '/Users/x', env = {};
  for (const v of ['1.10.1', '1.6.0', null, 'garbage']) {
    assert.equal(rfdetrInterpreterLine(v), null);
    assert.equal(rfdetrPython(v, env, home), '/Users/x/.venvs/rfdetr/bin/python');
    assert.equal(rfdetrRemoteVenv(v), 'venv'); assert.equal(rfdetrPythonEnvName(v), 'SPLAT_STUDIO_RFDETR_PYTHON');
  }
  assert.equal(rfdetrPython('1.11.2', env, home), '/Users/x/.venvs/rfdetr-1.11/bin/python');
  assert.equal(rfdetrRemoteVenv('1.11.2'), 'venv-rfdetr-1.11'); assert.equal(rfdetrRemoteVenv('2.0.0'), 'venv-rfdetr-2.0');
  assert.equal(rfdetrPythonEnvName('1.11.0'), 'SPLAT_STUDIO_RFDETR_PYTHON_1_11');
  const overrides = {SPLAT_STUDIO_RFDETR_PYTHON: '/base', SPLAT_STUDIO_RFDETR_PYTHON_1_11: '/eleven'};
  assert.equal(rfdetrPython('1.10.1', overrides, home), '/base');
  assert.equal(rfdetrPython('1.11.2', overrides, home), '/eleven', 'the base override never captures a newer line');
  assert.equal(rfdetrPython('1.12.0', overrides, home), '/Users/x/.venvs/rfdetr-1.12/bin/python');
});
