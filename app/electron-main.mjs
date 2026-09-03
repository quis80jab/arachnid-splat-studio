import fs from "node:fs";
import path from "node:path";
import { app, BrowserWindow, dialog, ipcMain } from "electron";

let mainWindow = null;
let backend = null;
let studioOrigin = null;
let authorizeLocalSource = null;
let authorizeModelFile = null;

const hasSingleInstanceLock = app.requestSingleInstanceLock();

async function startBackend() {
  const appData = app.getPath("userData");
  process.env.SPLAT_STUDIO_PORT ||= "0";
  process.env.SPLAT_STUDIO_JOB_DIR ||= path.join(appData, "jobs");
  process.env.SPLAT_STUDIO_SITE ||= path.join(appData, "samples");

  fs.mkdirSync(process.env.SPLAT_STUDIO_JOB_DIR, { recursive: true });
  fs.mkdirSync(process.env.SPLAT_STUDIO_SITE, { recursive: true });

  const serverModule = await import("./server.mjs");
  backend = serverModule.server;
  authorizeLocalSource = serverModule.authorizeLocalSource;
  authorizeModelFile = serverModule.authorizeModelFile;
  return serverModule.ready;
}

async function createWindow() {
  const studio = await startBackend();
  studioOrigin = new URL(studio.url).origin;

  mainWindow = new BrowserWindow({
    width: 1500,
    height: 940,
    minWidth: 1080,
    minHeight: 700,
    show: false,
    backgroundColor: "#0a0c0e",
    title: "ARACHNID Splat Studio",
    titleBarStyle: "hiddenInset",
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
      preload: path.join(import.meta.dirname, "preload.cjs"),
    },
  });

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  mainWindow.webContents.on("will-navigate", (event, destination) => {
    if (new URL(destination).origin !== studioOrigin) event.preventDefault();
  });
  mainWindow.once("ready-to-show", () => mainWindow?.show());
  mainWindow.on("closed", () => {
    mainWindow = null;
  });

  await mainWindow.loadURL(studio.url);

  mainWindow.webContents.on("render-process-gone", (_event, details) => {
    console.error("Splat Studio renderer gone", details);
  });
}

function assertTrustedSender(event) {
  const senderOrigin = event.senderFrame?.url ? new URL(event.senderFrame.url).origin : null;
  if (!studioOrigin || senderOrigin !== studioOrigin) {
    throw new Error("untrusted picker request");
  }
}

ipcMain.handle("models:pick", async (event) => {
  assertTrustedSender(event);
  const result = await dialog.showOpenDialog(mainWindow, {
    title: "Choose model weights",
    properties: ["openFile", "multiSelections"],
    filters: [
      { name: "Model weights", extensions: ["pt", "onnx"] },
      { name: "All files", extensions: ["*"] },
    ],
  });
  if (result.canceled) return [];
  return result.filePaths.map((selected) => authorizeModelFile(selected));
});

ipcMain.handle("sources:pick", async (event) => {
  assertTrustedSender(event);
  const result = await dialog.showOpenDialog(mainWindow, {
    title: "Choose capture sources",
    properties: ["openFile", "multiSelections"],
    filters: [
      { name: "Capture sources", extensions: ["mcap", "bag", "bin", "mov", "mp4", "m4v", "webm", "srt"] },
      { name: "All files", extensions: ["*"] },
    ],
  });
  if (result.canceled) return [];
  return result.filePaths.map((selected) => authorizeLocalSource(selected));
});

if (!hasSingleInstanceLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (!mainWindow) return;
    if (mainWindow.isMinimized()) mainWindow.restore();
    mainWindow.focus();
  });

  app.whenReady()
    .then(createWindow)
    .catch((error) => {
      console.error("Splat Studio could not start", error);
      dialog.showErrorBox("Splat Studio could not start", String(error?.stack || error));
      app.quit();
    });

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow().catch((error) => {
        console.error("Splat Studio could not reopen", error);
        dialog.showErrorBox("Splat Studio could not start", String(error?.stack || error));
      });
    }
  });

  app.on("window-all-closed", () => {
    if (process.platform !== "darwin") app.quit();
  });

  app.on("before-quit", () => {
    backend?.close();
  });
}
