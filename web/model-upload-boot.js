// Entry bundled into public/model-upload.js (see model-upload.js).
import {install} from './model-upload.js';
install(globalThis, {reload: () => globalThis.studioWebModelsReload?.(), hasRunner: id => !!globalThis.studioModelHost?.runners().includes(`webgpu:${id}`)});
