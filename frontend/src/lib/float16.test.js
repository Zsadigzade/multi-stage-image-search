import { describe, expect, it } from 'vitest'
import { decodeFloat16 } from './float16'

// Little-endian IEEE 754 half-precision bytes, as numpy's '<f2' writes them.
const bytes = (...words) => new Uint8Array(words.flatMap((w) => [w & 0xff, w >> 8])).buffer

describe('decodeFloat16', () => {
  it('decodes ordinary values', () => {
    expect(Array.from(decodeFloat16(bytes(0x3c00, 0xc000, 0x3555)))).toEqual([
      1, -2, Math.fround(0.333251953125),
    ])
  })

  it('decodes zeros, subnormals, infinities and NaN', () => {
    const [zero, negZero, tiny, inf, negInf, nan] = decodeFloat16(
      bytes(0x0000, 0x8000, 0x0001, 0x7c00, 0xfc00, 0x7e00),
    )
    expect(Object.is(zero, 0)).toBe(true)
    expect(Object.is(negZero, -0)).toBe(true)
    expect(tiny).toBeCloseTo(2 ** -14 / 1024, 12)
    expect(inf).toBe(Infinity)
    expect(negInf).toBe(-Infinity)
    expect(Number.isNaN(nan)).toBe(true)
  })

  it('refuses a buffer that is not a whole number of values', () => {
    expect(() => decodeFloat16(new Uint8Array(3).buffer)).toThrow(/odd/)
  })
})
