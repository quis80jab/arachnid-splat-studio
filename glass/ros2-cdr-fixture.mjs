// Test fixture: a minimal XCDR1 (plain CDR) writer for ROS 2 message bodies.
// Every primitive is aligned to its size relative to byte 4 (after the encapsulation header).
export class CdrWriter {
  constructor({littleEndian = true} = {}) { this.le = littleEndian; this.buf = new DataView(new ArrayBuffer(1 << 16)); this.pos = 4; this.buf.setUint8(0, 0); this.buf.setUint8(1, littleEndian ? 1 : 0); }
  align(n) { const r = (this.pos - 4) % n; if (r) this.pos += n - r; }
  u8(v) { this.buf.setUint8(this.pos++, v); return this; }
  i8(v) { this.buf.setInt8(this.pos++, v); return this; }
  u16(v) { this.align(2); this.buf.setUint16(this.pos, v, this.le); this.pos += 2; return this; }
  i32(v) { this.align(4); this.buf.setInt32(this.pos, v, this.le); this.pos += 4; return this; }
  u32(v) { this.align(4); this.buf.setUint32(this.pos, v, this.le); this.pos += 4; return this; }
  f32(v) { this.align(4); this.buf.setFloat32(this.pos, v, this.le); this.pos += 4; return this; }
  f64(v) { this.align(8); this.buf.setFloat64(this.pos, v, this.le); this.pos += 8; return this; }
  str(s) { const b = new TextEncoder().encode(s); this.u32(b.length + 1); for (const x of b) this.u8(x); this.u8(0); return this; }
  bytes(b) { this.u32(b.length); for (const x of b) this.u8(x); return this; }
  header(sec, nsec, frame) { return this.i32(sec).u32(nsec).str(frame); }
  vec(x, y, z) { return this.f64(x).f64(y).f64(z); }
  quat(x, y, z, w) { return this.f64(x).f64(y).f64(z).f64(w); }
  out() { return new Uint8Array(this.buf.buffer, 0, this.pos); }
}
