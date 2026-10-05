// Service-worker entry for the web build: answers same-origin /api/* with
// the in-browser router (router.js). Everything else goes to the network.
import './globals.js';
import {handle, setModelDispatch, onModelMessage, SERVER_API} from './router.js';

// Model runs execute in the window client that submitted them (WebGPU lives
// there, in web/model-host.js); fall back to any open Studio tab.
setModelDispatch(async (message, {clientId} = {}) => {
  const client = (clientId && await self.clients.get(clientId)) || (await self.clients.matchAll({type: 'window'}))[0];
  if (!client) throw new Error('no open Studio tab');
  client.postMessage(message);
});

self.addEventListener('install', () => self.skipWaiting());
self.addEventListener('activate', event => event.waitUntil(self.clients.claim()));
self.addEventListener('message', event => {
  if (event.data === 'claim') return event.waitUntil(self.clients.claim());
  event.waitUntil(Promise.resolve(onModelMessage(event.data)));
});
self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin || !url.pathname.startsWith('/api/') || SERVER_API.test(url.pathname)) return;
  event.respondWith(handle(event.request, url, {clientId: event.clientId, waitUntil: promise => event.waitUntil(promise)}));
});
