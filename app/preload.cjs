const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("splatStudio", {
  pickSources: () => ipcRenderer.invoke("sources:pick"),
  isElectron: true,
});
