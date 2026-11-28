/**
 * Map of the places an agent search found: the search centre and numbered
 * places, with OpenStreetMap tiles. Leaflet is loaded only when a map is shown.
 */
import { formatDistance } from './map-data.js';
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
export function placesMapBlock(search, { onSelect } = {}) {
  const block = element('section', null, 'places-map-block');
  block.setAttribute('aria-label', `Map of ${search.places.length} places near ${search.near.label}`);
  const canvas = element('div', null, 'places-map');
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', `Map around ${search.near.label}. The list below has the same places.`);
  const status = element('p', 'Loading the map…', 'places-map-status');
  const list = element('ol', null, 'places-map-list');
  block.append(canvas, status, list);

  const handle = { block, map: null, leaflet: null, markers: [], removed: false };
  search.places.forEach((place, index) => {
    const item = element('li');
    const choose = element('button', null, 'places-map-place');
    choose.type = 'button';
    choose.append(element('strong', place.name), element('span', [formatDistance(place.distanceKm), place.address].filter(Boolean).join(' · ')));
    choose.addEventListener('click', () => {
      list.querySelectorAll('.places-map-place').forEach((button) => button.removeAttribute('aria-current'));
      choose.setAttribute('aria-current', 'true');
      if (handle.map) { handle.map.setView([place.latitude, place.longitude], Math.max(handle.map.getZoom(), 15)); handle.markers[index]?.openPopup(); }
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
    status.textContent = search.places.length ? 'Your search point is the blue dot. Choose a place to centre the map on it.' : status.textContent;
    // The block may be laid out after this runs; recompute the size once.
    requestAnimationFrame(() => map.invalidateSize());
  }).catch(() => {
    if (!handle.removed) status.textContent = 'The map couldn’t load. The list below still has every place.';
  });

  handle.remove = () => { handle.removed = true; handle.map?.remove(); handle.map = null; };
  return handle;
}
