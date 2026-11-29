/**
 * Map of the places an agent search found: the search centre and numbered
 * places, with OpenStreetMap tiles. Leaflet is loaded only when a map is shown.
 */
import { ROUTE_MODES, formatDistance, readRoute, routeErrorMessage, routeSummary, shouldReroute } from './map-data.js';
import './places-map.css';

const TILE_URL = 'https://tile.openstreetmap.org/{z}/{x}/{y}.png';
const ATTRIBUTION = '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

let leafletPromise;
function loadLeaflet() {
  leafletPromise ||= Promise.all([import('leaflet'), import('leaflet/dist/leaflet.css')]).then(([module]) => module.default || module);
  return leafletPromise;
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

/**
 * Build the map block for one search and return a handle.
 * @param {{near: {latitude:number, longitude:number, label:string}, places: Array}} search
 * @param {{onSelect?: (place, index) => void}} options
 */
export function placesMapBlock(search, { onSelect, fetchRoute } = {}) {
  const block = element('section', null, 'places-map-block');
  block.setAttribute('aria-label', `Map of ${search.places.length} places near ${search.near.label}`);
  const canvas = element('div', null, 'places-map');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `Map around ${search.near.label}. The list below has the same places.`);
  const status = element('p', 'Loading the map…', 'places-map-status');
  const list = element('ol', null, 'places-map-list');

  // Route controls: travel mode and the selected place's trip.
  const routeBar = element('div', null, 'places-map-route');
  const modes = element('div', null, 'places-map-modes');
  modes.setAttribute('role', 'group'); modes.setAttribute('aria-label', 'Travel mode');
  let mode = 'foot';
  let selected = null;
  ROUTE_MODES.forEach(([value, label]) => {
    const button = element('button', label); button.type = 'button';
    button.setAttribute('aria-pressed', String(value === mode));
    button.addEventListener('click', () => {
      mode = value;
      modes.querySelectorAll('button').forEach((item) => item.setAttribute('aria-pressed', String(item === button)));
      if (selected) drawRoute(selected);
    });
    modes.append(button);
  });
  const routeStatus = element('p', fetchRoute ? 'Choose a place to see the route.' : '', 'places-map-route-status');
  routeStatus.setAttribute('role', 'status');
  // Live position: the browser's watchPosition, shown on the map only, never stored.
  const follow = element('button', 'Follow my position', 'places-map-follow');
  follow.type = 'button';
  follow.setAttribute('aria-pressed', 'false');
  follow.hidden = !navigator.geolocation;
  const followStatus = element('p', '', 'places-map-follow-status');
  followStatus.setAttribute('role', 'status');
  routeBar.append(modes, follow, routeStatus, followStatus);
  routeBar.hidden = !fetchRoute || !search.places.length;
  block.append(canvas, status, routeBar, list);

  const handle = { block, map: null, leaflet: null, markers: [], removed: false, routeLayer: null, origin: { latitude: search.near.latitude, longitude: search.near.longitude } };
  let routeRequest = 0;

  async function drawRoute(place) {
    if (!fetchRoute) return;
    const current = ++routeRequest;
    routeStatus.textContent = 'Finding the route…';
    try {
      const route = readRoute(await fetchRoute(mode, handle.origin, place));
      if (current !== routeRequest || handle.removed) return;
      routeStatus.textContent = `To ${place.name}: ${routeSummary(route)}`;
      if (handle.map && handle.leaflet) {
        handle.routeLayer?.remove();
        handle.routeLayer = handle.leaflet.polyline(route.coordinates, { color: '#ff6b2c', weight: 6, opacity: 0.9, className: 'route-line' }).addTo(handle.map);
        // pathLength=1 lets CSS draw the line from start to end, whatever its length.
        handle.routeLayer.getElement?.()?.setAttribute('pathLength', '1');
        handle.map.fitBounds(handle.routeLayer.getBounds(), { padding: [28, 28], maxZoom: 17 });
      }
    } catch (failure) {
      if (current !== routeRequest || handle.removed) return;
      handle.routeLayer?.remove(); handle.routeLayer = null;
      routeStatus.textContent = failure?.name === 'ApiError' ? routeErrorMessage(failure.status) : 'The route couldn’t be read.';
    }
  }
  handle.reroute = () => { if (selected) drawRoute(selected); };

  let watchId = null;
  let liveMarker = null;
  let lastRoutedPoint = null;
  let lastRoutedAt = 0;
  function stopFollowing(message = '') {
    if (watchId !== null) navigator.geolocation.clearWatch(watchId);
    watchId = null;
    liveMarker?.remove(); liveMarker = null;
    follow.textContent = 'Follow my position'; follow.setAttribute('aria-pressed', 'false');
    followStatus.textContent = message;
  }
  function onPosition(position) {
    if (handle.removed) return;
    const point = { latitude: position.coords.latitude, longitude: position.coords.longitude };
    if (handle.map && handle.leaflet) {
      const at = [point.latitude, point.longitude];
      if (!liveMarker) {
        liveMarker = handle.leaflet.circleMarker(at, { radius: 9, color: '#ffffff', weight: 3, fillColor: '#2f80ff', fillOpacity: 1 }).addTo(handle.map).bindPopup('You are here');
        handle.map.panTo(at);
      } else liveMarker.setLatLng(at);
    }
    const accuracy = Math.round(position.coords.accuracy || 0);
    followStatus.textContent = `Following your position${accuracy ? ` (±${accuracy} m)` : ''}. Shown on this map only, never saved.`;
    // Routes now start from where the student is (rounded to ~10 m before it leaves the browser).
    handle.origin = { latitude: Math.round(point.latitude * 1e4) / 1e4, longitude: Math.round(point.longitude * 1e4) / 1e4 };
    const now = Date.now();
    if (selected && shouldReroute(lastRoutedPoint, lastRoutedAt, point, now)) {
      lastRoutedPoint = point; lastRoutedAt = now;
      drawRoute(selected);
    }
  }
  function onPositionError(error) {
    stopFollowing(error?.code === 1
      ? 'Location access was refused in your browser, so your position can’t be followed.'
      : 'Your position couldn’t be found. Following stopped.');
  }
  follow.addEventListener('click', () => {
    if (watchId !== null) { stopFollowing('Following stopped.'); return; }
    followStatus.textContent = 'Asking your browser for your position…';
    follow.textContent = 'Stop following'; follow.setAttribute('aria-pressed', 'true');
    lastRoutedPoint = null; lastRoutedAt = 0;
    watchId = navigator.geolocation.watchPosition(onPosition, onPositionError, { enableHighAccuracy: true, maximumAge: 5000, timeout: 20000 });
  });
  handle.stopFollowing = stopFollowing;
  search.places.forEach((place, index) => {
    const item = element('li');
    const choose = element('button', null, 'places-map-place');
    choose.type = 'button';
    choose.append(element('strong', place.name), element('span', [formatDistance(place.distanceKm), place.address].filter(Boolean).join(' · ')));
    choose.addEventListener('click', () => {
      list.querySelectorAll('.places-map-place').forEach((button) => button.removeAttribute('aria-current'));
      choose.setAttribute('aria-current', 'true');
      selected = place;
      if (handle.map && !fetchRoute) { handle.map.setView([place.latitude, place.longitude], Math.max(handle.map.getZoom(), 15)); }
      handle.markers[index]?.openPopup();
      drawRoute(place);
      onSelect?.(place, index);
    });
    item.append(choose);
    if (place.mapUrl) {
      const link = element('a', 'Open in OpenStreetMap ↗', 'places-map-link');
      link.href = place.mapUrl; link.target = '_blank'; link.rel = 'noopener noreferrer';
      item.append(link);
    }
    list.append(item);
  });
  if (!search.places.length) status.textContent = 'No places were found around this point.';

  loadLeaflet().then((L) => {
    if (handle.removed) return;
    handle.leaflet = L;
    const map = L.map(canvas, { scrollWheelZoom: false, attributionControl: true });
    handle.map = map;
    L.tileLayer(TILE_URL, { maxZoom: 19, attribution: ATTRIBUTION }).addTo(map);
    const centre = [search.near.latitude, search.near.longitude];
    L.circleMarker(centre, { radius: 8, color: '#1b1d17', weight: 2, fillColor: '#7fb3ff', fillOpacity: 1 })
      .addTo(map).bindPopup(search.near.label);
    handle.markers = search.places.map((place, index) => L.marker([place.latitude, place.longitude], {
      icon: L.divIcon({ className: 'places-map-pin', html: `<span>${index + 1}</span>`, iconSize: [26, 26], iconAnchor: [13, 13] }),
      title: place.name, keyboard: false,
    }).addTo(map).bindPopup(element('span', place.name)));
    handle.markers.forEach((marker, index) => marker.on('click', () => list.querySelectorAll('.places-map-place')[index]?.click()));
    const points = [centre, ...search.places.map((place) => [place.latitude, place.longitude])];
    if (points.length > 1) map.fitBounds(points, { padding: [24, 24], maxZoom: 16 });
    else map.setView(centre, 15);
    status.textContent = search.places.length
      ? `Your search point is the blue dot. ${fetchRoute ? 'Choose a place to draw the route.' : 'Choose a place to centre the map on it.'}`
      : status.textContent;
    // The block may be laid out after this runs; recompute the size once.
    requestAnimationFrame(() => map.invalidateSize());
  }).catch(() => {
    if (!handle.removed) status.textContent = 'The map couldn’t load. The list below still has every place.';
  });

  // Removing the map (new conversation, sign-out) always stops following.
  handle.remove = () => { stopFollowing(); handle.removed = true; handle.map?.remove(); handle.map = null; };
  return handle;
}
