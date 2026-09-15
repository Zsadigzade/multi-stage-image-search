export function decodeFloat16(buffer) {
  if (buffer.byteLength % 2) throw new Error(`${buffer.byteLength} bytes is odd for float16 data`)
  const words = new DataView(buffer)
  const out = new Float32Array(buffer.byteLength / 2)
  for (let i = 0; i < out.length; i += 1) {
    const word = words.getUint16(i * 2, true)
    const sign = word & 0x8000 ? -1 : 1
    const exponent = (word >> 10) & 0x1f
    const fraction = word & 0x3ff
    if (exponent === 0) out[i] = sign * 2 ** -14 * (fraction / 1024)
    else if (exponent === 0x1f) out[i] = fraction ? NaN : sign * Infinity
    else out[i] = sign * 2 ** (exponent - 15) * (1 + fraction / 1024)
  }
  return out
}
