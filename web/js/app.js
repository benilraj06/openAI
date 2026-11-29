// App shell: engine loading, tab routing, PWA install/offline/update handling.
import { loadEngine } from './nn.js';
import { createPlayground } from './playground.js';

const $ = (id) => document.getElementById(id);
const views = {};
let engine;

function toast(msg, action) {
  const el = $('toast');
  el.innerHTML = '';
  el.append(Object.assign(document.createElement('span'), { textContent: msg }));
  if (action) {
    const b = Object.assign(document.createElement('button'), { className: 'btn small accent', textContent: action.label });
    b.onclick = action.run;
    el.append(b);
  }
  el.hidden = false;
  clearTimeout(toast.t);
  if (!action) toast.t = setTimeout(() => (el.hidden = true), 3500);
}

async function getView(name) {
  if (views[name]) return views[name];
  if (name === 'playground') views[name] = createPlayground(engine);
  else if (name === 'digits') views[name] = (await import('./digits.js')).createDigits({ toast });
  else if (name === 'bench') views[name] = (await import('./bench.js')).createBench(engine);
  else views[name] = { onShow() {}, onHide() {} };
  return views[name];
}

let current = null;
async function show(name) {
  if (!document.getElementById(`tab-${name}`)) name = 'playground';
  document.querySelectorAll('.tabs button').forEach((b) => b.setAttribute('aria-selected', b.dataset.tab === name));
  document.querySelectorAll('.tab-panel').forEach((p) => (p.hidden = p.id !== `tab-${name}`));
  if (current && current !== name) views[current]?.onHide();
  current = name;
  (await getView(name)).onShow();
}

function setupTabs() {
  document.querySelectorAll('.tabs button').forEach((b) =>
    b.addEventListener('click', () => {
      history.replaceState(null, '', `#${b.dataset.tab}`);
      show(b.dataset.tab);
    }),
  );
  window.addEventListener('hashchange', () => show(location.hash.slice(1)));
}

function setupPWA() {
  // Install prompt
  let deferred;
  window.addEventListener('beforeinstallprompt', (e) => {
    e.preventDefault();
    deferred = e;
    $('install-btn').hidden = false;
  });
  $('install-btn').onclick = async () => {
    if (!deferred) return;
    deferred.prompt();
    await deferred.userChoice;
    deferred = null;
    $('install-btn').hidden = true;
  };
  window.addEventListener('appinstalled', () => {
    $('install-btn').hidden = true;
    toast('Installed! NeuroWasm now works offline from your home screen.');
  });

  // Online / offline indicator
  const net = () => {
    $('net-status').hidden = navigator.onLine;
    $('net-status').className = 'pill warn';
    $('net-status').textContent = 'Offline mode';
  };
  window.addEventListener('online', net);
  window.addEventListener('offline', net);
  net();

  // Service worker
  if ('serviceWorker' in navigator && location.protocol !== 'file:') {
    navigator.serviceWorker.register('sw.js').then((reg) => {
      reg.addEventListener('updatefound', () => {
        const sw = reg.installing;
        sw?.addEventListener('statechange', () => {
          if (sw.state === 'installed' && navigator.serviceWorker.controller) {
            toast('A new version is available.', { label: 'Reload', run: () => sw.postMessage('skipWaiting') });
          }
        });
      });
    });
    let reloading = false;
    navigator.serviceWorker.addEventListener('controllerchange', () => {
      if (!reloading) {
        reloading = true;
        location.reload();
      }
    });
  }
}

async function main() {
  setupPWA();
  setupTabs();
  const status = $('engine-status');
  try {
    if (!('WebAssembly' in window)) throw new Error('WebAssembly not supported');
    const t0 = performance.now();
    engine = await loadEngine();
    status.textContent = `WASM engine · ${(engine.size / 1024).toFixed(0)} KB · ${Math.round(performance.now() - t0)} ms`;
    status.className = 'pill ok';
    $('ab-size').textContent = `${(engine.size / 1024).toFixed(0)} KB`;
  } catch (err) {
    status.textContent = 'Engine failed to load';
    status.className = 'pill warn';
    toast(`Could not start the WASM engine: ${err.message}`);
    throw err;
  }
  await show(location.hash.slice(1) || 'playground');
}

main();
