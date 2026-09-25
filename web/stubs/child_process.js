export function spawn(command) { throw new Error(`${command} cannot run in the web build`); }
export default {spawn};
