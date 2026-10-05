// RF-DETR checkpoints record the rfdetr release that wrote them (`rfdetr_version`).
// Each minor line runs in its own isolated interpreter, so a checkpoint is decoded by
// the release that trained it and the original 1.10 environments (fastener 2XL) are
// never upgraded in place:
//   1.10 and older / unknown -> ~/.venvs/rfdetr            (SPLAT_STUDIO_RFDETR_PYTHON)
//                               Q:\lfs-ref\nn\venv          (scanstation2)
//   1.11 (and any newer line) -> ~/.venvs/rfdetr-<line>      (SPLAT_STUDIO_RFDETR_PYTHON_1_11)
//                               Q:\lfs-ref\nn\venv-rfdetr-<line>
// The runtime itself refuses a checkpoint newer than its installed rfdetr line.
import os from 'node:os';
import path from 'node:path';

export const RFDETR_BASE_LINE = '1.10';
const parse = line => line.split('.').map(Number);
/** "major.minor" of an rfdetr version string, or null. */
export function rfdetrLine(version) {
  const m = /^\s*(\d+)\.(\d+)(?:\D|$)/.exec(typeof version === 'string' ? version : '');
  return m ? `${Number(m[1])}.${Number(m[2])}` : null;
}
/** The dedicated line for this checkpoint, or null when the base interpreter runs it. */
export function rfdetrInterpreterLine(version) {
  const line = rfdetrLine(version);
  if (!line) return null;
  const [a, b] = parse(line), [c, d] = parse(RFDETR_BASE_LINE);
  return a > c || (a === c && b > d) ? line : null;
}
export const rfdetrPythonEnvName = version => {
  const line = rfdetrInterpreterLine(version);
  return line ? `SPLAT_STUDIO_RFDETR_PYTHON_${line.replace('.', '_')}` : 'SPLAT_STUDIO_RFDETR_PYTHON';
};
/** Mac interpreter for a checkpoint's recorded rfdetr_version. */
export function rfdetrPython(version, env = process.env, home = os.homedir()) {
  const line = rfdetrInterpreterLine(version);
  return env[rfdetrPythonEnvName(version)] || path.join(home, line ? `.venvs/rfdetr-${line}/bin/python` : '.venvs/rfdetr/bin/python');
}
/** scanstation2 venv directory name (under the NN root) for a checkpoint's rfdetr_version. */
export function rfdetrRemoteVenv(version) {
  const line = rfdetrInterpreterLine(version);
  return line ? `venv-rfdetr-${line}` : 'venv';
}
