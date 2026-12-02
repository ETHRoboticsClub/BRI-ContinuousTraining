#import "style.typ": *
#show: setup

// One window through the model (src/network/), computed here on a small synthetic forearm:
// 8 virtual electrodes; flexors (under electrode 1) fire at t = 0.3, extensors (under electrode 5) at t = 0.65.
// The hand closes after the flexor burst and opens after the extensor burst.
#let n = 160 // EMG samples, 200 Hz (0.8 s)
#let L = 80 // frames, 100 Hz (r = 2)
#let W = 10 // envelope window: 50 ms
#let ts = samples(n)
#let ring-distance(i, c) = calc.min(calc.rem-euclid(i - c, 8), calc.rem-euclid(c - i, 8))
#let pickup(i, c) = calc.exp(-0.5 * calc.pow(ring-distance(i, c), 2))
#let flexors(t) = bump(t, 0.3, width: 0.08)
#let extensors(t) = bump(t, 0.65, width: 0.08)
#let emg-rows = range(8).map(i => ts
  .zip(noise(n, 20 + i))
  .map(((t, z)) => (pickup(i, 1) * flexors(t) + pickup(i, 5) * extensors(t) + 0.05) * z))

// SpatialConv: causal Conv1d(8 -> 128, 3 taps) at 200 Hz, |x|, mean over the last W samples every r = 2, log1p.
// 12 of the 128 filters are drawn; each is a spatial pattern over the ring (a cosine centred on a different
// electrode) times 3 equal taps in time.
#let taps = 3
#let d-show = 12
#let filters = range(d-show).map(r => range(8).map(i => calc.cos(2 * calc.pi * (i - r * 8 / d-show) / 8)))
#let conv(w) = range(n).map(t => range(taps) // sample t: EMG samples t - 2 .. t, zeros before the start
  .map(j => if t - j < 0 { 0 } else { w.zip(emg-rows).map(((wi, row)) => wi * row.at(t - j)).sum() / taps })
  .sum())
#let envelope(x) = range(L).map(k => { // frame k ends at sample 2k + 1 and averages the W samples before
  let part = range(2 * k + 2 - W, 2 * k + 2).map(t => if t < 0 { 0 } else { calc.abs(x.at(t)) })
  calc.ln(1 + 4 * part.sum() / W) // x4: the synthetic EMG is small, so log1p is visible
})
#let pre = filters.map(conv)
#let features = pre.map(envelope)
#let features-top = calc.max(..features.flatten())

// S5 on the features: one shared state. Four modes drawn, each a decaying oscillation exp(dt (-1/2 + i w) l) with its
// own dt; B mixes the features into every mode, C reads every mode back into every feature.
#let u-flex = envelope(conv(range(8).map(i => pickup(i, 1))))
#let u-ext = envelope(conv(range(8).map(i => pickup(i, 5))))
#let u-other = envelope(conv(range(8).map(i => pickup(i, 3))))
#let modes = ((dt: 0.02, w: 0.0), (dt: 0.05, w: 6.0), (dt: 0.1, w: 12.0), (dt: 0.04, w: 25.0))
#let kernel(m) = range(L).map(l => calc.exp(-0.5 * m.dt * l * 2) * calc.cos(m.w * m.dt * l * 0.25))
#let kernels = modes.map(kernel)
#let causal-conv(k, v) = range(L).map(i => range(i + 1).map(l => k.at(l) * v.at(i - l)).sum())
#let B = ((1, -1, 0), (0.7, -0.4, 0), (0.5, -1, 0.3), (0.2, 0.2, 1)) // mode x feature
#let v = B.map(row => range(L).map(i => row.at(0) * u-flex.at(i) + row.at(1) * u-ext.at(i) + row.at(2) * u-other.at(i)))
#let x = kernels.zip(v).map(((k, vi)) => causal-conv(k, vi))
#let C = ((1, 0.15, 0.1, 0), (-0.6, -0.3, -1, 0.1), (0.1, 0, 0.3, 1)) // feature x mode
#let y = C.map(row => range(L).map(i => row.zip(x).map(((c, xm)) => c * xm.at(i)).sum()))
#let drive = y.at(0) // the head reads the flexion off feature 0
#let (low, high) = (calc.min(..drive), calc.max(..drive))
#let prediction = drive.map(v => (v - low) / (high - low))
#let sigmoid(t) = 1 / (1 + calc.exp(-t))
#let joint = samples(L).map(t => sigmoid((t - 0.34) / 0.03) - sigmoid((t - 0.69) / 0.03))

#let note(position, body, anchor: "north") = cetz.draw.content(position, anchor: anchor, align(center, text(
  size: 6.5pt,
  fill: muted,
  body,
)))

#cetz.canvas({
  import cetz.draw: *
  let (fw, fh) = (18.4, 9.6)
  frame(fw, fh)

  // a: SpatialConv, 8 electrodes at 200 Hz -> d_model log-envelope features at 100 Hz
  row-label((0.3, fh - 0.3), [a], [SpatialConv: causal Conv1d (spatial filters × 3 taps), |x|, 50 ms mean every 10 ms, log1p],
    color: blue)
  let (top, bottom) = (8.55, 6.35)
  let mid = (top + bottom) / 2
  let w = 2.9
  let xs = (0.55, 5.05, 9.55, 14.05) // left edge of each panel

  // the input: 8 channels
  let x0 = xs.at(0)
  let traces = emg-rows.enumerate().map(((i, r)) => trace(r.map(v => v * 2.2 - 1.6 * i)))
  rect((x0, bottom), (x0 + w, top), radius: 0.06, fill: kinds.data.fill, stroke: 0.6pt + blue)
  sparkline(((x0 + 0.1, bottom + 0.1), (x0 + w - 0.1, top - 0.1)), traces)
  note((x0 + w / 2, bottom - 0.08))[virtual EMG / active level \ 8 × 2L · 200 Hz]
  content((x0 - 0.12, top - 0.12), anchor: "east", text(size: 5.5pt, fill: muted)[0°])
  content((x0 - 0.12, bottom + 0.12), anchor: "east", text(size: 5.5pt, fill: muted)[315°])

  // the filters: one row per output feature, one column per electrode
  let x1 = xs.at(1)
  let fw-cell = (top - bottom) / d-show
  let (f0, f1) = (x1 + (w - 8 * fw-cell) / 2, x1 + (w + 8 * fw-cell) / 2)
  heatmap(((f0, bottom), (f1, top)), filters, top: 1)
  for (i, label) in ((0, [0]), (7, [7])) {
    content((f0 + (i + 0.5) * fw-cell, top + 0.02), anchor: "south", text(size: 5.5pt, fill: muted, label))
  }
  note((x1 + w / 2, bottom - 0.08))[spatial filters (12 of 128) \ 128 × 8 electrodes × 3 taps]

  // the convolution output, then the log envelope
  let x2 = xs.at(2)
  heatmap(((x2, bottom), (x2 + w, top)), pre, top: 0.6)
  note((x2 + w / 2, bottom - 0.08))[filtered: oscillates around 0 \ 128 × 2L · 200 Hz]
  let x3 = xs.at(3)
  heatmap(((x3, bottom), (x3 + w, top)), features, top: features-top)
  note((x3 + w / 2, bottom - 0.08))[log envelope, smooth and ≥ 0 \ L × 128 · 100 Hz → the S5 blocks]

  content(((x0 + w + x1) / 2, mid), text(size: 12pt)[$*$])
  content(((x1 + w + x2) / 2, mid), text(size: 12pt)[$=$])
  content(((x1 + w + x2) / 2, mid - 0.4), text(size: 6pt, fill: muted)[causal])
  arrow((x2 + w + 0.08, mid), (x3 - 0.08, mid), label: [|x|, log1p])
  note(((x2 + w + x3) / 2, mid - 0.12))[mean over 50 ms \ every 10 ms]

  // b: S5Block x 2
  let (by, bh) = (3.05, 0.62)
  row-label((0.3, 5.0), [b], [S5Block × 2: time, then features], color: blue)
  let boxes = ([LayerNorm], [S5], [GELU], [Linear · GLU])
  let (bx, bw, bg) = (1.2, 1.15, 0.25)
  let box-x = range(boxes.len()).map(i => bx + i * (bw + bg))
  for (i, body) in boxes.enumerate() {
    let kind = if i == 1 { "data" } else { "step" }
    rect((box-x.at(i), by - bh / 2), (box-x.at(i) + bw, by + bh / 2), radius: 0.06, fill: kinds.at(kind).fill, stroke: 0.6pt + blue)
    content((box-x.at(i) + bw / 2, by), text(size: 6.5pt, body))
  }
  for i in range(boxes.len() - 1) { arrow((box-x.at(i) + bw + 0.03, by), (box-x.at(i + 1) - 0.03, by)) }
  let plus-x = box-x.at(-1) + bw + 0.45
  circle((plus-x, by), radius: 0.16, stroke: 0.7pt + ink, fill: white)
  content((plus-x, by), text(size: 8pt)[+])
  arrow((box-x.at(-1) + bw + 0.03, by), (plus-x - 0.17, by))
  arrow((bx - 0.55, by), (bx - 0.03, by))
  content((bx - 0.6, by), anchor: "east", $x$)
  line((bx - 0.3, by), (bx - 0.3, by + 0.75), (plus-x, by + 0.75), stroke: 0.6pt + muted)
  arrow((plus-x, by + 0.75), (plus-x, by + 0.17))
  note(((bx + plus-x) / 2, by + 0.8), anchor: "south")[residual]
  arrow((plus-x + 0.17, by), (plus-x + 0.6, by))
  content((plus-x + 0.65, by), anchor: "west", $x'$)
  note(((bx + plus-x) / 2, by - bh / 2 - 0.12))[(L, 128) → (L, 128) · dropout after GELU and GLU]
  note(((bx + plus-x) / 2, by - bh / 2 - 0.45))[S5: all features over time, through one shared state \ GLU: the features at each step]

  // c: S5, three of the 128 features through four of the 64 modes
  row-label((8.0, 5.0), [c], [S5: one state of 64 complex modes shared by the 128 features], color: blue)
  let (cy0, cy1) = (2.45, 3.95)
  let (cw, cg) = (1.8, 0.5)
  let cx = (8.2, 8.2 + cw + cg, 8.2 + 2 * (cw + cg))
  let panel(x, traces, top-label) = {
    line((x, cy1), (x, cy0), (x + cw, cy0), stroke: 0.5pt + muted)
    sparkline(((x + 0.05, cy0 + 0.08), (x + cw, cy1 - 0.05)), traces)
    math-label((x + cw / 2, cy0 - 0.02), top-label)
  }
  let three = (blue, orange, muted)
  panel(cx.at(0), (u-flex, u-ext, u-other).zip(three).map(((ys, c)) => trace(ys, color: c)), $u$)
  let shades = (ink, rgb("#5b5a57"), rgb("#8f8e8a"), rgb("#b5b4b0"))
  panel(cx.at(1), kernels.zip(shades).map(((ys, c)) => trace(ys, color: c)), $overline(A)_n^l$)
  panel(cx.at(2), y.zip(three).map(((ys, c)) => trace(ys, color: c)), $y$)
  content((cx.at(1) - cg / 2, (cy0 + cy1) / 2 + 0.15), text(size: 9pt)[$overline(B)$])
  content((cx.at(1) - cg / 2, (cy0 + cy1) / 2 - 0.2), text(size: 6pt, fill: muted)[mix])
  content((cx.at(2) - cg / 2, (cy0 + cy1) / 2 + 0.15), text(size: 9pt)[$C$])
  content((cx.at(2) - cg / 2, (cy0 + cy1) / 2 - 0.2), text(size: 6pt, fill: muted)[read])
  note((cx.at(1) + cw / 2, cy0 - 0.5))[3 of 128 features · 4 of 64 modes, each its own Δ \ every mode driven by every feature and read by every one]
  content((cx.at(1) + cw / 2, 1.05), text(size: 7pt)[
    streaming, one step at a time: #h(4pt)
    $x_k = overline(A) x_(k-1) + overline(B) u_k, quad y_k = 2 "Re"(C x_k) + D u_k$
  ])
  note((cx.at(1) + cw / 2, 0.62))[$overline(A) = e^(Delta Lambda)$, $overline(B) = (overline(A) - 1) \/ Lambda dot B$ · $Lambda$ diagonal, HiPPO-N in 4 blocks · $Delta$ per mode, 5–100 ms at init · training: FFT convolution, same output]

  // d: the head
  row-label((15.0, 5.0), [d], [LayerNorm, Linear 128 → 22], color: green)
  let (dx0, dx1) = (15.2, 17.9)
  line((dx0, cy1), (dx0, cy0), (dx1, cy0), stroke: 0.5pt + muted)
  sparkline(((dx0 + 0.05, cy0 + 0.08), (dx1, cy1 - 0.05)), (trace(joint, color: ink), trace(prediction, color: orange)))
  content((dx0 + 0.1, cy1 + 0.02), anchor: "south-west", text(size: 6.5pt)[
    #text(fill: ink)[label] #h(4pt) #text(fill: orange)[prediction]
  ])
  note(((dx0 + dx1) / 2, cy0 - 0.08))[22 joints · (L, 22) · 0 open – 1 closed]
  note(((dx0 + dx1) / 2, cy0 - 0.4))[frame k uses EMG up to sample 2k + 1]

  // the flow between the rows
  let (ax, ay) = (xs.at(-1) + w + 0.25, mid)
  line((xs.at(-1) + w + 0.06, mid), (ax, mid), (ax, 5.3), (0.25, 5.3), (0.25, by), stroke: 0.6pt + muted)
  arrow((0.25, by), (bx - 0.85, by))
})
