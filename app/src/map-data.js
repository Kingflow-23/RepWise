/** Pure helpers for maps (no DOM, no Leaflet), so they can be unit-tested. */

export const ROUTE_MODES = [['foot', 'Walk'], ['bike', 'Bike'], ['car', 'Car']];
const MODE_WORDS = { foot: 'on foot', bike: 'by bike', car: 'by car' };

/** Path of GET /route for two points. */
export function routePath(userId, from, to, mode) {
  const params = new URLSearchParams({
    from_lat: String(from.latitude), from_lon: String(from.longitude),
    to_lat: String(to.latitude), to_lon: String(to.longitude), mode,
  });
  return `/students/${encodeURIComponent(userId)}/route?${params}`;
}

/** "8 min" or "1 h 05". */
export function formatDuration(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return '';
  const minutes = Math.max(1, Math.round(seconds / 60));
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')}`;
}

/** Keep a usable route from GET /route, or throw. */
export function readRoute(payload) {
  const coordinates = Array.isArray(payload?.coordinates)
    ? payload.coordinates.filter((pair) => Array.isArray(pair) && pair.length === 2 && pair.every(Number.isFinite))
    : [];
  if (coordinates.length < 2 || !Number.isFinite(payload.distance_m) || !Number.isFinite(payload.duration_s)) {
    throw new Error('The route couldn’t be read.');
  }
  return { mode: payload.mode, coordinates, distanceKm: payload.distance_m / 1000, durationS: payload.duration_s };
}

/** "1.5 km · 19 min on foot". */
export function routeSummary(route) {
  return `${formatDistance(route.distanceKm)} · ${formatDuration(route.durationS)} ${MODE_WORDS[route.mode] || ''}`.trim();
}

/** Explain a failed route request. */
export function routeErrorMessage(status) {
  if (status === 404) return 'No route was found to this place.';
  if (status === 422) return 'This trip is too long for this mode, or outside metropolitan France.';
  if (status === 503) return 'The route service is unavailable right now. The place is still on the map.';
  if (status === 401) return 'Your session has expired. Please sign in again.';
  return 'The route couldn’t be loaded. Please try again.';
}

/** Great-circle distance in metres between two {latitude, longitude} points. */
export function metresBetween(a, b) {
  const rad = Math.PI / 180;
  const dLat = (b.latitude - a.latitude) * rad;
  const dLon = (b.longitude - a.longitude) * rad;
  const h = Math.sin(dLat / 2) ** 2 + Math.cos(a.latitude * rad) * Math.cos(b.latitude * rad) * Math.sin(dLon / 2) ** 2;
  return 2 * 6371000 * Math.asin(Math.sqrt(h));
}

/** While following the student, recompute the route at most every 30 s, and only after moving 100 m. */
export const REROUTE_SECONDS = 30;
export const REROUTE_METRES = 100;
export function shouldReroute(lastPoint, lastTime, point, now) {
  if (!lastPoint) return true;
  return (now - lastTime) / 1000 >= REROUTE_SECONDS && metresBetween(lastPoint, point) >= REROUTE_METRES;
}

/** "350 m" or "2.4 km". */
export function formatDistance(km) {
  if (!Number.isFinite(km) || km < 0) return '';
  return km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(1)} km`;
}
