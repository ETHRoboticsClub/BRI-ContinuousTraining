#import "style.typ": *
#import "values.typ": baseline, baseline-actions, placements, scores
#show: setup

// The calibration baseline (src/process/calibration.py, scripts/calibration_baseline.py). The templates, the
// placements and the scores are the real ones (values.typ); the session of a and c is synthetic: the baseline turned
// by 110 deg and mirrored, plus noise.

#let note(position, body, anchor: "north") = cetz.draw.content(position, anchor: anchor, align(center, text(
  size: 6.5pt,
  fill: muted,
  body,
)))
#let small(body, fill: muted) = text(size: 5.5pt, fill: fill, body)
#let names = baseline-actions.slice(1).map(a => a.replace("_", " "))
#let templates = baseline.slice(1) // (9, 16): log power - rest, centred, unit sd

// Patterns around the 16-angle ring: turned by any angle (linear interpolation), mirrored (angle -> -angle)
#let turn(row, degrees) = {
  let n = row.len()
  range(n).map(i => {
    let at = calc.rem-euclid(i - degrees / (360 / n), n)
    let (k, f) = (calc.floor(at), at - calc.floor(at))
    (1 - f) * row.at(calc.rem(k, n)) + f * row.at(calc.rem(k + 1, n))
  })
}
#let mirror(row) = range(row.len()).map(i => row.at(calc.rem(row.len() - i, row.len())))
#let corr(a, b) = {
  let (x, y) = (a.flatten(), b.flatten())
  let (mx, my) = (x.sum() / x.len(), y.sum() / y.len())
  let sxy = x.zip(y).map(((u, v)) => (u - mx) * (v - my)).sum()
  sxy / calc.sqrt(x.map(u => calc.pow(u - mx, 2)).sum() * y.map(v => calc.pow(v - my, 2)).sum())
}
#let true-turn = 110
#let session = templates.enumerate().map(((i, row)) => turn(mirror(row), true-turn)
  .zip(noise(16, 60 + i))
  .map(((v, z)) => v + 0.6 * z))
#let rotations = range(72).map(i => i * 5)
#let score-curve(m) = rotations.map(r => corr(session.map(row => {
  let back = turn(row, -r)
  if m { mirror(back) } else { back }
}), templates))
#let curves = (false, true).map(score-curve)

#cetz.canvas({
  import cetz.draw: *
  let (fw, fh) = (18.4, 9.4)
  frame(fw, fh)

  // a: a session's calibration
  row-label((0.3, fh - 0.3), [a], [A session's calibration: its EMG during each movement], color: blue)
  let (tx0, tx1, ty0, ty1) = (0.6, 4.6, 5.55, 8.3)
  let steps = (("rest", 0.0), ("fist", 0.12), ("rest", 0.27), ("wrist flex", 0.37), ("rest", 0.52), ("wrist ext", 0.62), ("rest", 0.77), ("", 1.0))
  let px(t) = tx0 + (tx1 - tx0) * t
  for i in range(steps.len() - 1) {
    let ((name, a), (_, b)) = (steps.at(i), steps.at(i + 1))
    if name != "rest" {
      rect((px(a), ty0), (px(b), ty1 - 0.25), fill: rgb("#f7f6f3"), stroke: none)
      rect((px(a + 0.03), ty0), (px(b - 0.03), ty1 - 0.25), fill: orange.transparentize(85%), stroke: none)
    }
    if name != "rest" { content(((px(a) + px(b)) / 2, ty1 - 0.05), anchor: "north", small(fill: ink, name)) }
  }
  let n = 200
  let active(t, centers) = centers.map(c => bump(t, c, width: 0.05)).sum()
  let chans = ((0.2, 0.45), (0.2, 0.45), (0.45,), (0.7,), (0.7,), (0.2, 0.7))
  let rows = chans.enumerate().map(((i, centers)) => samples(n).zip(noise(n, 80 + i)).map(((t, z)) => (
    active(t, centers.map(c => if c == 0.45 { 0.45 } else { c })) + 0.08
  ) * z))
  sparkline(((tx0, ty0 + 0.05), (tx1, ty1 - 0.35)), rows.enumerate().map(((i, r)) => trace(r.map(v => v - 2.2 * i))))
  note(((tx0 + tx1) / 2, ty0 - 0.06))[held part of each movement \ (0.5 s off both ends)]

  // covariances
  let cov(weights) = weights.map(a => weights.map(b => a * b))
  let covs = ((1, 1, 0.3, 0, 0, 0.6), (0.4, 0.4, 1, 0.1, 0, 0.2), (0, 0, 0.1, 1, 1, 0.5))
  for (i, wts) in covs.enumerate() {
    let (x, y) = (5.15 + i * 0.32, 7.4 - i * 0.32)
    heatmap(((x, y - 1.0), (x + 1.0, y)), cov(wts), top: 1)
  }
  arrow((4.68, 6.9), (5.08, 6.9))
  note((5.8, 5.6))[$Sigma_k$ per movement \ channels / active level]

  // log power for any placement
  arrow((6.95, 6.9), (7.45, 6.9))
  content((7.55, 7.35), anchor: "west", text(size: 7pt)[$P_k = log thin "diag"(W Sigma_k W^top)$])
  content((7.55, 6.85), anchor: "west", small[for any ring height, rotation, mirror: \ exact, the virtual EMG is linear in $e$])
  content((7.55, 6.25), anchor: "west", small[pattern: $P_k - P_"rest"$, centred over \ movements and angles, unit sd])

  // b: the baseline
  row-label((10.6, fh - 0.3), [b], [The baseline: each movement around the forearm], color: blue)
  let (hx0, hx1, hy0, hy1) = (12.0, 17.4, 5.55, 8.55)
  heatmap(((hx0, hy0), (hx1, hy1)), templates, top: 1.5)
  let dy = (hy1 - hy0) / templates.len()
  for (i, name) in names.enumerate() {
    content((hx0 - 0.06, hy1 - (i + 0.5) * dy), anchor: "east", small(fill: ink, name))
  }
  for (a, label) in ((0, [palmar]), (90, [radial]), (180, [dorsal]), (270, [ulnar])) {
    content((hx0 + (hx1 - hx0) * (a + 11.25) / 360, hy0 - 0.03), anchor: "north", small(label))
  }
  note(((hx0 + hx1) / 2 - 0.3, hy0 - 0.3))[16 angles · #text(fill: blue)[more] / #text(fill: orange)[less] power than at rest \ the mean over the aligned intact train sessions, every dataset alike \ turned: wrist flexion − extension palmar (0°), radial − ulnar deviation radial (90°)]

  // c: the rotation search of one session
  row-label((0.3, 4.3), [c], [Placing a session: its patterns against the baseline], color: blue)
  let (cx0, cx1, cy0, cy1) = (0.9, 5.9, 1.2, 3.6)
  line((cx0, cy1), (cx0, cy0), (cx1, cy0), stroke: 0.5pt + muted)
  let pxc(r) = cx0 + (cx1 - cx0) * r / 360
  let pyc(s) = cy0 + (cy1 - cy0) * (s + 1) / 2
  line((cx0, pyc(0.6)), (cx1, pyc(0.6)), stroke: (paint: muted, thickness: 0.4pt, dash: "dashed"))
  content((cx1 + 0.05, pyc(0.6)), anchor: "west", small[min score])
  for (m, color) in ((0, muted), (1, blue)) {
    line(..rotations.zip(curves.at(m)).map(((r, s)) => (pxc(r), pyc(s))), stroke: 0.7pt + color)
  }
  let best = curves.at(1).enumerate().sorted(key: ((_, s)) => -s).first()
  let (bi, bs) = best
  circle((pxc(rotations.at(bi)), pyc(bs)), radius: 0.06, fill: orange, stroke: none)
  content((pxc(rotations.at(bi)) + 0.1, pyc(bs) + 0.02), anchor: "south-west", small(fill: ink)[#rotations.at(bi)°, mirrored: #calc.round(bs, digits: 2)])
  content((cx1 - 0.05, cy0 + 0.08), anchor: "south-east", small[#text(fill: blue)[mirrored] #h(4pt) not mirrored])
  for (r, label) in ((0, [0°]), (180, [180°]), (355, [355°])) {
    content((pxc(r), cy0 - 0.03), anchor: "north", small(label))
  }
  for s in (-1, 0, 1) { content((cx0 - 0.05, pyc(s)), anchor: "east", small[#s]) }
  note(((cx0 + cx1) / 2, cy0 - 0.3))[correlation over all placements (5° steps) · its own when confident: \ score ≥ 0.6, 0.05 ahead of any placement ≥ 45° away; else its dataset's]

  // d: every dataset's placement
  row-label((6.9, 4.3), [d], [Every dataset's band], color: blue)
  let groups = placements.pairs().sorted(key: ((_, v)) => v.rotation)
  let (dx0, dx1, dy1) = (8.35, 10.75, 3.75)
  let row-h = 0.205
  let pxd(r) = dx0 + (dx1 - dx0) * r / 360
  for a in (0, 90, 180, 270, 360) { line((pxd(a), dy1), (pxd(a), dy1 - groups.len() * row-h), stroke: (paint: rgb("#dddcd7"), thickness: 0.3pt)) }
  content((dx0 + 2.95, dy1 + 0.03), anchor: "south", small[z])
  content((dx0 + 3.55, dy1 + 0.03), anchor: "south", small[score])
  for (i, (name, g)) in groups.enumerate() {
    let y = dy1 - (i + 0.5) * row-h
    content((dx0 - 0.06, y), anchor: "east", small(fill: ink, name.replace("ninapro_", "").replace("capgmyo_dba", "capgmyo")))
    circle((pxd(g.rotation), y), radius: 0.055, fill: if g.mirror { white } else { blue }, stroke: 0.6pt + blue)
    rect((dx0 + 2.65, y - 0.06), (dx0 + 2.65 + 1.5 * g.z, y + 0.06), fill: muted, stroke: none)
    rect((dx0 + 3.3, y - 0.06), (dx0 + 3.3 + 0.8 * g.score, y + 0.06), fill: if g.score >= 0.5 { green } else { orange }, stroke: none)
  }
  let yb = dy1 - groups.len() * row-h
  for (a, label) in ((0, [0°]), (180, [180°]), (360, [360°])) { content((pxd(a), yb - 0.03), anchor: "north", small(label)) }
  note((dx0 + 1.6, yb - 0.3))[rotation of channel 1 (#text(fill: blue)[●] as recorded, ○ mirrored) \ ring height z (elbow 0, wrist 1), mean score]

  // e: how well the sessions fit
  row-label((13.0, 4.3), [e], [Every session at its placement], color: green)
  let (ex0, ex1, ey0, ey1) = (13.4, 17.8, 1.2, 3.6)
  let bins = range(20).map(i => -1 + i * 0.1)
  let counts = bins.map(b => scores.filter(s => s >= b and s < b + 0.1 or (b > 0.85 and s == 1)).len())
  let top = calc.max(..counts)
  let bw = (ex1 - ex0) / bins.len()
  for (i, (b, c)) in bins.zip(counts).enumerate() {
    let fill = if b >= 0.6 - 1e-9 { green } else { rgb("#b5b4b0") }
    rect((ex0 + i * bw + 0.01, ey0), (ex0 + (i + 1) * bw - 0.01, ey0 + (ey1 - ey0 - 0.2) * c / top), fill: fill, stroke: none)
  }
  line((ex0, ey0), (ex1, ey0), stroke: 0.5pt + muted)
  for (s, label) in ((-1, [−1]), (0, [0]), (0.6, [0.6]), (1, [1])) {
    content((ex0 + (ex1 - ex0) * (s + 1) / 2, ey0 - 0.03), anchor: "north", small(label))
  }
  let confident = scores.filter(s => s >= 0.6).len()
  content((ex0 + 0.1, ey1), anchor: "north-west", small(fill: ink)[#scores.len() sessions · #calc.round(100 * confident / scores.len()) % score ≥ 0.6])
  note(((ex0 + ex1) / 2, ey0 - 0.3))[correlation with the baseline where the band is built \ a run can require a minimum: #raw("min_placement_score")]
})
