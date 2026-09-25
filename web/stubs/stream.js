export class Readable { static fromWeb() { throw new Error('Node streams are not available in the web build'); } }
export class Transform {}
export default {Readable, Transform};
