export const randomUUID = () => globalThis.crypto.randomUUID();
export function createHash() { throw new Error('Synchronous hashing is not available in the web build'); }
export default {randomUUID, createHash};
