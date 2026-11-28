/** Pure helpers for maps (no DOM, no Leaflet), so they can be unit-tested. */

/** "350 m" or "2.4 km". */
export function formatDistance(km) {
  if (!Number.isFinite(km) || km < 0) return '';
  return km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(1)} km`;
}
