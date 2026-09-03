const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("splatStudio", {
  pickSources: () => ipcRenderer.invoke("sources:pick"),
  pickModels: () => ipcRenderer.invoke("models:pick"),
  isElectron: true,
});
