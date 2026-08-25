export function srtTime(value) {
  const match = /(\d+):(\d+):(\d+)[,.](\d+)/.exec(value || "");
  if (!match) return 0;
  return Number(match[1]) * 3600 + Number(match[2]) * 60 + Number(match[3]) + Number(match[4]) / 1000;
}

export function parseSrtMetadata(text) {
  const cues = [];
  for (const block of String(text).replace(/\r/g, "").split(/\n{2,}/)) {
    const lines = block.split("\n").filter(Boolean);
    const timingIndex = lines.findIndex((line) => line.includes("-->"));
    if (timingIndex < 0) continue;
    const [start, end] = lines[timingIndex].split("-->").map((part) => srtTime(part.trim()));
    const payload = lines.slice(timingIndex + 1).join(" ");
    const fields = {};
    for (const match of payload.matchAll(/\[([A-Za-z0-9_ -]+)\s*:\s*([^\]]+)\]/g)) {
      fields[match[1].trim().toLowerCase().replace(/\s+/g, "_")] = match[2].trim();
    }
    const dji = /GPS\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)M\)\s+BAROMETER:([-\d.]+)M/i.exec(payload);
    const lat = dji ? Number(dji[1]) : Number(fields.latitude ?? fields.lat);
    const lon = dji ? Number(dji[2]) : Number(fields.longitude ?? fields.lon ?? fields.lng);
    const altitude = dji ? Number(dji[3]) : Number(fields.absolute_altitude ?? fields.altitude);
    const barometer = dji ? Number(dji[4]) : Number(fields.relative_altitude ?? fields.rel_alt ?? fields.barometer);
    const recorded = /(\d{4})[.\-/](\d{2})[.\-/](\d{2})[ T](\d{2}):(\d{2}):(\d{2})/.exec(payload);
    cues.push({
      start,
      end,
      text: payload,
      fields,
      recordedAt: recorded
        ? `${recorded[1]}-${recorded[2]}-${recorded[3]}T${recorded[4]}:${recorded[5]}:${recorded[6]}`
        : null,
      latitude: Number.isFinite(lat) ? lat : null,
      longitude: Number.isFinite(lon) ? lon : null,
      altitude: Number.isFinite(altitude) ? altitude : null,
      barometer: Number.isFinite(barometer) ? barometer : null,
    });
  }

  const origin = cues.find((cue) => cue.latitude != null && cue.longitude != null);
  if (origin) {
    const metresLat = 111_320;
    const metresLon = metresLat * Math.cos(origin.latitude * Math.PI / 180);
    for (const cue of cues) {
      if (cue.latitude == null || cue.longitude == null) continue;
      cue.pose = {
        east: (cue.longitude - origin.longitude) * metresLon,
        north: (cue.latitude - origin.latitude) * metresLat,
        up: (cue.barometer ?? cue.altitude ?? 0) - (origin.barometer ?? origin.altitude ?? 0),
      };
    }
  }
  return cues;
}
