/**
 * Shared quadrilateral ordering and convexity validation for perspective flatten.
 * Front-end implementation of shared algorithm in task W5-B.
 */

export type Point2D = [number, number]

/**
 * Validates that points array has exactly 4 finite 2D points.
 */
function validatePoints(points: Point2D[]): void {
  if (!points || points.length !== 4) {
    throw new Error(`Expected exactly 4 points, got ${points?.length ?? 0}`)
  }
  for (let i = 0; i < 4; i++) {
    const pt = points[i]
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      throw new Error(`Point at index ${i} is not finite: [${pt?.[0]}, ${pt?.[1]}]`)
    }
  }
}

/**
 * Order 4 points into clockwise [TL, TR, BR, BL] order upright within ±45°.
 *
 * 1. Centroid c = mean of the 4 points.
 * 2. Sort points by angle atan2(y - cy, x - cx) ascending (clockwise in image coords).
 * 3. Among 4 cyclic rotations, pick rotation minimising abs(atan2(P1.y - P0.y, P1.x - P0.x)).
 *    Tie-break (difference < 1e-9): pick rotation whose P0 has smallest x + y.
 * 4. Return [P0, P1, P2, P3] = [TL, TR, BR, BL].
 */
export function orderQuadClockwise(points: Point2D[]): [Point2D, Point2D, Point2D, Point2D] {
  validatePoints(points)

  // 1. Centroid c = mean of the 4 points.
  let cx = 0
  let cy = 0
  for (let i = 0; i < 4; i++) {
    cx += points[i][0]
    cy += points[i][1]
  }
  cx /= 4
  cy /= 4

  // 2. Sort points by angle atan2(y - cy, x - cx) ascending.
  // Because y points down, ascending angle = clockwise on screen.
  const sorted = [...points].sort((a, b) => {
    const angleA = Math.atan2(a[1] - cy, a[0] - cx)
    const angleB = Math.atan2(b[1] - cy, b[0] - cx)
    return angleA - angleB
  })

  // 3. Among the 4 cyclic rotations, pick rotation minimising abs(atan2(P1.y - P0.y, P1.x - P0.x)).
  // Tie-break (difference < 1e-9): pick rotation whose P0 has smallest x + y.
  let bestRot = 0
  let bestScore = Infinity
  let bestP0Sum = Infinity

  for (let rot = 0; rot < 4; rot++) {
    const p0 = sorted[rot]
    const p1 = sorted[(rot + 1) % 4]
    const angle = Math.abs(Math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
    const p0Sum = p0[0] + p0[1]

    if (Math.abs(angle - bestScore) < 1e-9) {
      if (p0Sum < bestP0Sum) {
        bestRot = rot
        bestScore = angle
        bestP0Sum = p0Sum
      }
    } else if (angle < bestScore) {
      bestRot = rot
      bestScore = angle
      bestP0Sum = p0Sum
    }
  }

  // 4. Return [P0, P1, P2, P3] = [TL, TR, BR, BL].
  return [
    sorted[bestRot],
    sorted[(bestRot + 1) % 4],
    sorted[(bestRot + 2) % 4],
    sorted[(bestRot + 3) % 4],
  ]
}

/**
 * Cyclic shift so the new TL is the old point at index k (i.e. points[k:] + points[:k]).
 * Applying it 4 times returns the original. Order stays clockwise.
 */
export function rotateQuadStart(points: Point2D[], k = 1): Point2D[] {
  if (!points || points.length === 0) return []
  const n = points.length
  const shift = ((k % n) + n) % n
  return [...points.slice(shift), ...points.slice(0, shift)]
}

/**
 * True iff all 4 consecutive cross products (p1-p0) x (p2-p1) are > 1e-4
 * (strictly convex, clockwise in image coords) and polygon area > 1e-4.
 */
export function isConvexQuad(points: Point2D[]): boolean {
  if (!points || points.length !== 4) {
    return false
  }

  for (let i = 0; i < 4; i++) {
    const pt = points[i]
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) {
      return false
    }
  }

  // 4 consecutive cross products (p1 - p0) x (p2 - p1)
  for (let i = 0; i < 4; i++) {
    const p0 = points[i]
    const p1 = points[(i + 1) % 4]
    const p2 = points[(i + 2) % 4]
    const v1x = p1[0] - p0[0]
    const v1y = p1[1] - p0[1]
    const v2x = p2[0] - p1[0]
    const v2y = p2[1] - p1[1]
    const cp = v1x * v2y - v1y * v2x
    if (cp <= 1e-4) {
      return false
    }
  }

  // Signed area (must be clockwise in image coordinates where y points down)
  const x0 = points[0][0]
  const y0 = points[0][1]
  const x1 = points[1][0]
  const y1 = points[1][1]
  const x2 = points[2][0]
  const y2 = points[2][1]
  const x3 = points[3][0]
  const y3 = points[3][1]

  const signedArea =
    0.5 *
    ((x0 * y1 - x1 * y0) +
      (x1 * y2 - x2 * y1) +
      (x2 * y3 - x3 * y2) +
      (x3 * y0 - x0 * y3))

  if (signedArea <= 1e-4) {
    return false
  }

  return true
}
