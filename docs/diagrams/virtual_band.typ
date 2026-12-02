#import "style.typ": *
#import "values.typ": array, layouts
#show: setup

// The virtual band (src/process/virtual_array.py): every dataset's EMG resampled onto 8 virtual electrodes around the
// forearm, at the ring height and rotation its calibration found. Electrode positions, placements and the matrix are
// the real ones (values.typ); the forearm is unrolled: angle around it (x), elbow to wrist (y).

#let note(position, body, anchor: "north") = cetz.draw.content(position, anchor: anchor, align(center, text(
  size: 6.5pt,
  fill: muted,
  body,
)))
#let small(body, fill: muted) = text(size: 5.5pt, fill: fill, body)
#let circumference = 24.0 // cm, src/data/electrodes.py
#let length = 26.0

// One unrolled forearm: real electrodes (dots), the virtual ring (squares, 1 sd of its kernel around each)
#let forearm(x0, y1, w, ht, name) = {
  import cetz.draw: *
  let d = layouts.at(name)
  let px(angle) = x0 + w * calc.rem-euclid(angle, 360) / 360
  let py(z) = y1 - ht * z
  rect((x0, y1 - ht), (x0 + w, y1), fill: rgb("#f7f6f3"), stroke: 0.4pt + muted)
  for a in (90, 180, 270) { line((px(a), y1), (px(a), y1 - ht), stroke: (paint: rgb("#dddcd7"), thickness: 0.3pt)) }
  // kernel: 1 sd around and along
  let (rx, ry) = (w * array.width_around_cm / circumference, ht * array.width_along_cm / length)
  for (k, covered) in d.covered.enumerate() {
    let center = (px(k * 360 / array.n_angles), py(d.z))
    if covered { circle(center, radius: (rx, ry), fill: green.transparentize(85%), stroke: none) }
  }
  line((x0, py(d.z)), (x0 + w, py(d.z)), stroke: (paint: green, thickness: 0.4pt, dash: "dashed"))
  for (angle, z) in d.points {
    let fill = if d.bipolar { white } else { blue }
    circle((px(angle), py(z)), radius: 0.045, fill: fill, stroke: 0.5pt + blue)
  }
  for (k, covered) in d.covered.enumerate() {
    let (cx, cy) = (px(k * 360 / array.n_angles), py(d.z))
    rect((cx - 0.05, cy - 0.05), (cx + 0.05, cy + 0.05), fill: if covered { green } else { white }, stroke: 0.5pt + green)
  }
  let turn = str(calc.round(d.rotation)) + "°" + if d.mirror { ", mirrored" } else { "" }
  content((x0 + w / 2, y1 + 0.05), anchor: "south", text(size: 6.5pt)[#raw(name) #h(3pt) #small[rotation #turn]])
}

#cetz.canvas({
  import cetz.draw: *
  let (fw, fh) = (18.4, 8.6)
  frame(fw, fh)

  // a: the real bands on the forearm, each at its calibrated placement, and the virtual ring
  row-label((0.3, fh - 0.3), [a], [Every band at its calibrated placement, and the virtual ring at its height], color: blue)
  let (y1, ht, w, gap) = (7.55, 2.5, 3.1, 0.42)
  let names = ("emg_fk", "ninapro_db5", "ninapro_db8", "putemg", "grabmyo")
  for (i, name) in names.enumerate() { forearm(0.75 + i * (w + gap), y1, w, ht, name) }
  let x0 = 0.75
  for (z, label) in ((0, [elbow]), (1, [wrist])) {
    content((x0 - 0.07, y1 - ht * z), anchor: "east", small(label))
  }
  for (a, label) in ((0, [palmar]), (90, [radial]), (180, [dorsal]), (270, [ulnar])) {
    content((x0 + w * a / 360, y1 - ht - 0.05), anchor: "north", small(label))
  }
  let legend-y = y1 - ht - 0.5
  circle((5.2, legend-y), radius: 0.045, fill: blue, stroke: 0.5pt + blue)
  content((5.3, legend-y), anchor: "west", small[monopolar electrode])
  circle((7.3, legend-y), radius: 0.045, fill: white, stroke: 0.5pt + blue)
  content((7.4, legend-y), anchor: "west", small[bipolar electrode])
  rect((9.25, legend-y - 0.05), (9.35, legend-y + 0.05), fill: green, stroke: 0.5pt + green)
  content((9.45, legend-y), anchor: "west", small[virtual electrode, every 45° (shade: 1 sd of its kernel)])
  rect((14.35, legend-y - 0.05), (14.45, legend-y + 0.05), fill: white, stroke: 0.5pt + green)
  content((14.55, legend-y), anchor: "west", small[not covered: 0])

  // b: the matrix of one dataset
  let m = layouts.ninapro_db8.matrix
  row-label((0.3, 3.95), [b], [One linear map per session: NinaPro DB8], color: blue)
  let (bx0, by0, bx1, by1) = (1.0, 0.75, 5.2, 2.85)
  heatmap(((bx0, by0), (bx1, by1)), m, top: calc.max(..m.flatten()))
  for (k, label) in ((0, [0°]), (7, [315°])) {
    content((bx0 - 0.07, by1 - (k + 0.5) * (by1 - by0) / 8), anchor: "east", small(label))
  }
  content(((bx0 + bx1) / 4 + bx0 / 2, by1 + 0.03), anchor: "south", small[proximal ring · 1–8])
  content((bx0 + 3 * (bx1 - bx0) / 4, by1 + 0.03), anchor: "south", small[distal ring · 9–16])
  line(((bx0 + bx1) / 2, by0), ((bx0 + bx1) / 2, by1), stroke: 0.4pt + muted)
  note(((bx0 + bx1) / 2, by0 - 0.06))[W: 8 virtual × 16 real channels · each row sums to 1]

  // c: the kernel over the skin
  row-label((6.3, 3.95), [c], [Weight of a real electrode], color: blue)
  let (cx0, cy0, cx1, cy1) = (6.7, 0.95, 10.2, 2.85)
  let sd = array.width_around_cm
  let reach = array.reach_cm
  let ds = range(61).map(i => i / 10)
  line((cx0, cy1), (cx0, cy0), (cx1, cy0), stroke: 0.5pt + muted)
  let pxc(d) = cx0 + (cx1 - cx0) * d / 6
  let pyc(v) = cy0 + (cy1 - cy0 - 0.1) * v
  line(..ds.map(d => (pxc(d), pyc(calc.exp(-0.5 * calc.pow(d / sd, 2))))), stroke: 0.7pt + green)
  line((pxc(reach), cy0), (pxc(reach), cy1 - 0.2), stroke: (paint: orange, thickness: 0.5pt, dash: "dashed"))
  content((pxc(reach) + 0.05, cy1 - 0.25), anchor: "south-west", small(fill: orange)[reach #reach cm])
  line((pxc(sd), cy0), (pxc(sd), pyc(calc.exp(-0.5))), stroke: (paint: muted, thickness: 0.4pt, dash: "dotted"))
  content((pxc(sd), cy0 - 0.03), anchor: "north", small[#sd cm])
  content((cx1, cy0 - 0.03), anchor: "north-east", small[6 cm])
  content((cx0 - 0.05, pyc(1)), anchor: "east", small[1])
  content((cx0 - 0.05, cy0), anchor: "east", small[0])
  note(((cx0 + cx1) / 2, cy0 - 0.3))[Gaussian of the distance over the skin \ (around: 24 cm, along: 26 cm forearm)]

  // d: the whole map
  row-label((11.0, 3.95), [d], [Virtual EMG, one sample at a time], color: green)
  content((14.5, 3.0), text(size: 9pt)[$v = G thin W(z, theta, m) thin R thin A^(-1) e$])
  let lines = (
    [$e$: the real channels · $A$: their active levels (p95 of the moving RMS)],
    [$R = I - 1/C thin bb(1) bb(1)^top$ on the monopolar channels: common average out],
    [$W$: the kernel, rows normalised, 0 beyond reach],
    [$z, theta, m$: ring height, rotation, mirror of the calibration],
    [$G$: each virtual channel / its own active level],
    [one 8 × C matrix per session: a single product, on any device],
  )
  for (i, body) in lines.enumerate() {
    content((11.3, 2.5 - i * 0.33), anchor: "west", text(size: 6.5pt, fill: if i == 5 { ink } else { muted }, body))
  }
})
