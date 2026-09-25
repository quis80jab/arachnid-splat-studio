// Web build: there is no filesystem. Probes answer "absent"; anything that
// would read or write throws a clear error instead of pretending.
const absent = () => false;
const refuse = name => () => { throw new Error(`${name} is not available in the web build`); };
export const existsSync = absent;
export const statSync = refuse('fs.statSync');
export const lstatSync = refuse('fs.lstatSync');
export const readdirSync = () => [];
export const readFileSync = refuse('fs.readFileSync');
export const writeFileSync = refuse('fs.writeFileSync');
export const mkdirSync = refuse('fs.mkdirSync');
export const openSync = refuse('fs.openSync');
export const readSync = refuse('fs.readSync');
export const closeSync = () => {};
export const createReadStream = refuse('fs.createReadStream');
export const createWriteStream = refuse('fs.createWriteStream');
export const realpathSync = refuse('fs.realpathSync');
export const unlinkSync = refuse('fs.unlinkSync');
export const renameSync = refuse('fs.renameSync');
export const promises = {};
export const constants = {};
export default {existsSync, statSync, lstatSync, readdirSync, readFileSync, writeFileSync, mkdirSync, openSync, readSync, closeSync,
  createReadStream, createWriteStream, realpathSync, unlinkSync, renameSync, promises, constants};
