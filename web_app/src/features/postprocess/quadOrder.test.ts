import { describe, expect, it } from 'vitest'
import {
  isConvexQuad,
  orderQuadClockwise,
  rotateQuadStart,
  type Point2D,
} from './quadOrder'

function permutations<T>(arr: T[]): T[][] {
  if (arr.length <= 1) return [arr]
  const result: T[][] = []
  for (let i = 0; i < arr.length; i++) {
    const current = arr[i]
    const remaining = [...arr.slice(0, i), ...arr.slice(i + 1)]
    for (const p of permutations(remaining)) {
      result.push([current, ...p])
    }
  }
  return result
}

describe('quadOrder', () => {
  describe('orderQuadClockwise', () => {
    it('orders axis-aligned rectangle into exact [TL, TR, BR, BL]', () => {
      const tl: Point2D = [100, 100]
      const tr: Point2D = [400, 100]
      const br: Point2D = [400, 300]
      const bl: Point2D = [100, 300]

      const expected = [tl, tr, br, bl]
      const result = orderQuadClockwise([tl, tr, br, bl])
      expect(result).toEqual(expected)
    })

    it('produces identical output for all 24 permutations of an axis-aligned rectangle', () => {
      const tl: Point2D = [100, 100]
      const tr: Point2D = [400, 100]
      const br: Point2D = [400, 300]
      const bl: Point2D = [100, 300]

      const expected: [Point2D, Point2D, Point2D, Point2D] = [tl, tr, br, bl]
      const allPerms = permutations([tl, tr, br, bl])
      expect(allPerms).toHaveLength(24)

      for (const perm of allPerms) {
        expect(orderQuadClockwise(perm)).toEqual(expected)
      }
    })

    it('produces identical output for all 24 permutations of a slightly tilted quad', () => {
      // Quad rotated by ~15 degrees
      const tl: Point2D = [120, 80]
      const tr: Point2D = [390, 110]
      const br: Point2D = [370, 320]
      const bl: Point2D = [90, 280]

      const expected: [Point2D, Point2D, Point2D, Point2D] = [tl, tr, br, bl]
      const allPerms = permutations([tl, tr, br, bl])
      expect(allPerms).toHaveLength(24)

      for (const perm of allPerms) {
        expect(orderQuadClockwise(perm)).toEqual(expected)
      }
    })

    it('fixes counter-clockwise (CCW) input order', () => {
      const tl: Point2D = [100, 100]
      const tr: Point2D = [400, 100]
      const br: Point2D = [400, 300]
      const bl: Point2D = [100, 300]

      // CCW input: TL -> BL -> BR -> TR
      const ccwInput: Point2D[] = [tl, bl, br, tr]
      const result = orderQuadClockwise(ccwInput)
      expect(result).toEqual([tl, tr, br, bl])
    })

    it('throws error for invalid point counts or non-finite coordinates', () => {
      expect(() => orderQuadClockwise([[0, 0], [1, 1], [2, 2]])).toThrow(/Expected exactly 4 points/)
      expect(() => orderQuadClockwise([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]])).toThrow(
        /Expected exactly 4 points/,
      )
      expect(() =>
        orderQuadClockwise([[0, 0], [1, NaN], [2, 2], [3, 3]]),
      ).toThrow(/not finite/)
      expect(() =>
        orderQuadClockwise([[0, 0], [1, Infinity], [2, 2], [3, 3]]),
      ).toThrow(/not finite/)
    })
  })

  describe('rotateQuadStart', () => {
    it('shifts the starting TL corner cyclically', () => {
      const quad: Point2D[] = [
        [100, 100],
        [400, 100],
        [400, 300],
        [100, 300],
      ]

      const rot1 = rotateQuadStart(quad, 1)
      expect(rot1).toEqual([
        [400, 100],
        [400, 300],
        [100, 300],
        [100, 100],
      ])

      const rot2 = rotateQuadStart(quad, 2)
      expect(rot2).toEqual([
        [400, 300],
        [100, 300],
        [100, 100],
        [400, 100],
      ])
    })

    it('rotating 4 times is the exact identity', () => {
      const quad: Point2D[] = [
        [100, 100],
        [400, 100],
        [400, 300],
        [100, 300],
      ]

      let current = quad
      for (let i = 0; i < 4; i++) {
        current = rotateQuadStart(current, 1)
      }
      expect(current).toEqual(quad)

      // Direct shift of 4
      expect(rotateQuadStart(quad, 4)).toEqual(quad)
    })

    it('keeps clockwise order when rotated', () => {
      const quad: Point2D[] = [
        [100, 100],
        [400, 100],
        [400, 300],
        [100, 300],
      ]

      for (let k = 1; k <= 4; k++) {
        const rotated = rotateQuadStart(quad, k)
        expect(isConvexQuad(rotated)).toBe(true)
      }
    })

    it('handles empty input gracefully', () => {
      expect(rotateQuadStart([], 1)).toEqual([])
    })
  })

  describe('isConvexQuad', () => {
    it('returns true for strictly convex clockwise quad', () => {
      const quad: Point2D[] = [
        [100, 100],
        [400, 100],
        [400, 300],
        [100, 300],
      ]
      expect(isConvexQuad(quad)).toBe(true)
    })

    it('returns false for counter-clockwise quad', () => {
      const ccw: Point2D[] = [
        [100, 100],
        [100, 300],
        [400, 300],
        [400, 100],
      ]
      expect(isConvexQuad(ccw)).toBe(false)
    })

    it('returns false for self-intersecting (hourglass / bowtie) quad', () => {
      // TL, TR, BL, BR
      const bowtie: Point2D[] = [
        [100, 100],
        [400, 100],
        [100, 300],
        [400, 300],
      ]
      expect(isConvexQuad(bowtie)).toBe(false)
    })

    it('returns false for concave quad (dart / arrowhead)', () => {
      // Point 2 is pushed inwards past the diagonal
      const concave: Point2D[] = [
        [100, 100],
        [400, 100],
        [150, 150], // reflex vertex
        [100, 300],
      ]
      expect(isConvexQuad(concave)).toBe(false)
    })

    it('returns false for collinear points', () => {
      const collinear: Point2D[] = [
        [100, 100],
        [200, 100],
        [300, 100],
        [100, 300],
      ]
      expect(isConvexQuad(collinear)).toBe(false)
    })

    it('returns false for zero or negative area', () => {
      const zeroArea: Point2D[] = [
        [100, 100],
        [100, 100],
        [100, 100],
        [100, 100],
      ]
      expect(isConvexQuad(zeroArea)).toBe(false)
    })

    it('returns false for non-4 points or non-finite coordinates', () => {
      expect(isConvexQuad([])).toBe(false)
      expect(isConvexQuad([[0, 0], [1, 1], [2, 2]])).toBe(false)
      expect(isConvexQuad([[0, 0], [1, 1], [2, 2], [3, 3], [4, 4]])).toBe(false)
      expect(isConvexQuad([[0, 0], [1, NaN], [2, 2], [3, 3]])).toBe(false)
      expect(isConvexQuad([[0, 0], [1, Infinity], [2, 2], [3, 3]])).toBe(false)
    })
  })
})
