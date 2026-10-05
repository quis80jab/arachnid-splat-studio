// Fallback for browsers or embedded webviews without service workers: the
// same router answers /api/* in the page by wrapping window.fetch. Requests
// that bypass fetch (e.g. <img src="/api/...">) are not intercepted, so the
// service worker stays the primary path.
import './globals.js';
import {handle, setModelDispatch, onModelMessage, SERVER_API} from './router.js';

const original = window.fetch.bind(window);
window.fetch = (input, init) => {
  const request = input instanceof Request && init === undefined ? input : new Request(input, init);
  const url = new URL(request.url);
  if (url.origin === location.origin && url.pathname.startsWith('/api/') && !SERVER_API.test(url.pathname)) return handle(request, url);
  return original(input, init);
};
// Same hand-off as the service worker, without postMessage.
setModelDispatch(async message => { window.dispatchEvent(new MessageEvent('studio-model', {data: message})); });
window.addEventListener('studio-model-reply', event => onModelMessage(event.detail));
window.__studioWebBackend = 'page-shim';
