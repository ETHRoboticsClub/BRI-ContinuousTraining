#import "style.typ": *
#import "values.typ": shares
#show: setup

// Pretraining and training (src/training/, scripts/pretrain.py, scripts/train.py). The shares of a are the real ones
// (values.typ); the signals are synthetic, the schedules computed as src/training/trainer.py does.

#let note(position, body, anchor: "north") = cetz.draw.content(position, anchor: anchor, align(center, text(
  size: 6.5pt,
  fill: muted,
  body,
)))
#let small(body, fill: muted) = text(size: 5.5pt, fill: fill, body)
#let short(name) = name.replace("ninapro_", "").replace("emg_epn612", "epn612").replace("capgmyo_dba", "capgmyo")
#let axes(x0, y0, x1, y1) = cetz.draw.line((x0, y1), (x0, y0), (x1, y0), stroke: 0.5pt + muted)
#let curve(xs, ys, color: ink, width: 0.6pt, dash: none) = cetz.draw.line(
  ..xs.zip(ys),
  stroke: (paint: color, thickness: width, dash: dash),
)

// Synthetic signals
#let ring-distance(i, c) = calc.min(calc.rem-euclid(i - c, 8), calc.rem-euclid(c - i, 8))
#let pickup(i, c) = calc.exp(-0.5 * calc.pow(ring-distance(i, c), 2))
#let n = 160
#let window = range(8).map(i => samples(n).zip(noise(n, 90 + i)).map(((t, z)) => (
  pickup(i, 1) * (bump(t, 0.25, width: 0.07) + 0.7 * bump(t, 0.7, width: 0.06)) + pickup(i, 5) * bump(t, 0.5, width: 0.07) + 0.06
) * z))
#let corrupted = window.enumerate().map(((i, r)) => r.enumerate().map(((t, v)) => {
  if i == 6 or (t > 60 and t < 80) { 0 } else { (1 + 0.2 * calc.sin(i)) * v + 0.04 * noise(n, 200 + i).at(t) }
}))
#let envelope(r) = moving-rms(r, 10).map(v => calc.ln(1 + 6 * v))
#let target = envelope(window.at(1))
#let sigmoid(t) = 1 / (1 + calc.exp(-t))

// Schedules (src/training/trainer.py): OneCycle (cosine, peak at 10 %) and warmup-stable-decay (lr_factor)
#let T = 200
#let onecycle(s) = {
  let warm = 0.1 * T
  if s < warm { 1 / 25 + (1 - 1 / 25) * (1 - calc.cos(calc.pi * s / warm)) / 2 } else {
    let f = 1 / (25 * 1e4)
    f + (1 - f) * (1 + calc.cos(calc.pi * (s - warm) / (T - warm))) / 2
  }
}
#let wsd(s, warmup: 0.05, decay: 0.2, final: 0.01) = {
  let (warm, cool) = (warmup * T, decay * T)
  if s < warm { 1 / 25 + (1 - 1 / 25) * s / warm } else if s < T - cool { 1.0 } else {
    final + (1 - final) * (1 + calc.cos(calc.pi * (s - T + cool) / cool)) / 2
  }
}

#cetz.canvas({
  import cetz.draw: *
  let (fw, fh) = (18.4, 9.0)
  frame(fw, fh)

  // a: what gets drawn
  row-label((0.3, fh - 0.3), [a], [Which windows: draws against hours (pretraining)], color: blue)
  let rows = shares.pretrain.pairs().sorted(key: ((_, v)) => -v.hours)
  let total = rows.map(((_, v)) => v.hours).sum()
  let (ax0, ax1, ay1, dy) = (1.6, 5.4, 8.2, 0.215)
  let pxa(v) = ax0 + (ax1 - ax0) * v / 0.6
  for v in (0, 0.2, 0.4, 0.6) {
    line((pxa(v), ay1), (pxa(v), ay1 - rows.len() * dy), stroke: (paint: rgb("#e4e3df"), thickness: 0.3pt))
    content((pxa(v), ay1 - rows.len() * dy - 0.03), anchor: "north", small[#calc.round(100 * v) %])
  }
  for (i, (name, v)) in rows.enumerate() {
    let y = ay1 - (i + 0.5) * dy
    let (h, p) = (v.hours / total, v.share)
    content((ax0 - 0.06, y), anchor: "east", small(fill: ink, short(name)))
    line((pxa(h), y), (pxa(p), y), stroke: 0.6pt + rgb("#c9c8c3"))
    circle((pxa(h), y), radius: 0.05, fill: rgb("#9b9a96"), stroke: none)
    circle((pxa(p), y), radius: 0.05, fill: blue, stroke: none)
  }
  let yb = ay1 - rows.len() * dy
  content((ax1, ay1 - 6 * dy), anchor: "east", small[#text(fill: rgb("#9b9a96"))[● hours] #h(4pt) #text(fill: blue)[● draws p]])
  note(((ax0 + ax1) / 2, yb - 0.3))[setup, then dataset by hours#super[0.5] · its subjects alike \ sessions by their seconds (active EMG; with joints: duration)]

  // b: pretraining
  row-label((6.3, fh - 0.3), [b], [Pretraining: rebuild the clean envelope from a corrupted window, now and ahead], color: blue)
  let (by0, by1) = (5.55, 8.15)
  let stack(x0, x1, rows, color) = sparkline(((x0, by0 + 0.1), (x1, by1 - 0.1)), rows.enumerate().map(((i, r)) => trace(r.map(v => v * 1.5 - 1.1 * i), color: color)))
  rect((6.6, by0), (8.9, by1), radius: 0.06, fill: kinds.data.fill, stroke: 0.6pt + blue)
  stack(6.7, 8.8, window, blue)
  note((7.75, by0 - 0.06))[clean window, 8 s]
  arrow((8.95, 6.85), (9.45, 6.85))
  rect((9.5, by0), (11.8, by1), radius: 0.06, fill: white, stroke: 0.6pt + muted)
  stack(9.6, 11.7, corrupted, muted)
  note((10.65, by0 - 0.06))[channels and spans zeroed \ gain, noise · rotation on both]
  arrow((11.85, 6.85), (12.35, 6.85))
  rect((12.4, 6.45), (13.6, 7.25), radius: 0.06, fill: kinds.data.fill, stroke: 0.6pt + blue)
  content((13.0, 6.85), align(center, text(size: 6pt)[front-end \ + S5 blocks]))
  arrow((13.65, 6.85), (14.15, 6.85), label: [8 × 4])
  let horizons = ((0, [now]), (5, [+50 ms]), (10, [+100 ms]), (20, [+200 ms]))
  let L = target.len()
  for (k, (h, label)) in horizons.enumerate() {
    let (y0, y1) = (by1 - (k + 1) * 0.65 + 0.08, by1 - k * 0.65)
    let ahead = range(L).map(i => target.at(calc.min(L - 1, i + h)))
    let guess = range(L).map(i => target.at(i) + (ahead.at(i) - target.at(i)) * (1 - 0.06 * k) + 0.02 * k * noise(L, 300 + k).at(i))
    sparkline(((14.3, y0), (17.0, y1)), (trace(ahead, color: ink), trace(guess, color: orange)))
    content((17.08, (y0 + y1) / 2), anchor: "west", small(label))
  }
  note((15.4, by0 - 0.06))[one channel: #text(fill: ink)[target], #text(fill: orange)[prediction] \ MSE over the horizons, zero targets left out]

  // c: a training step
  row-label((0.3, 4.15), [c], [Training: random 8 s windows, masked MSE on the joints], color: blue)
  let (cx0, cx1, cy0, cy1) = (0.8, 6.6, 1.1, 3.45)
  let m = 200
  let px(i) = cx0 + (cx1 - cx0) * i / (m - 1)
  let py(v) = cy0 + (cy1 - cy0 - 0.25) * v
  let label = samples(m).map(t => 0.1 + 0.8 * (sigmoid((t - 0.2) / 0.025) - sigmoid((t - 0.45) / 0.025) + sigmoid((t - 0.72) / 0.03) * 0.8))
  let guess = label.zip(noise(m, 120)).enumerate().map(((i, (v, z))) => {
    let lag = label.at(calc.max(0, i - 4))
    if i < 14 { 0.35 + 0.05 * z } else { 0.06 + 0.88 * lag + 0.04 * z }
  })
  rect((cx0, cy0), (px(12), cy1 - 0.2), fill: rgb("#efeeea"), stroke: none)
  rect((px(120), cy0), (px(135), cy1 - 0.2), fill: rgb("#f7e3da"), stroke: none)
  axes(cx0, cy0, cx1, cy1 - 0.2)
  let xs = range(m).map(px)
  let gap(i) = i >= 120 and i < 135
  let segs = ((0, 120), (135, m))
  for (a, b) in segs { curve(xs.slice(a, b), label.slice(a, b).map(py), color: ink, width: 0.7pt) }
  curve(xs, guess.map(py), color: orange, width: 0.6pt)
  content(((cx0 + px(12)) / 2, cy1 - 0.18), anchor: "south", small[burn-in 0.5 s])
  content((px(127.5), cy1 - 0.18), anchor: "south", small(fill: orange)[no label])
  content((cx1, cy1 - 0.18), anchor: "south-east", small[#text(fill: ink)[label] #h(4pt) #text(fill: orange)[prediction]])
  note(((cx0 + cx1) / 2, cy0 - 0.06))[drawn by the regression index p, 4096 an epoch · gain, rotation, noise \ loss on the labelled frames after the burn-in (the S5 state warms up)]

  // d: the learning rate
  row-label((7.2, 4.15), [d], [Learning rate, three groups], color: blue)
  let (dx0, dx1, dy0, dy1) = (7.6, 11.6, 1.1, 3.25)
  axes(dx0, dy0, dx1, dy1)
  let steps = range(T + 1)
  let pxd(s) = dx0 + (dx1 - dx0) * s / T
  let pyd(f) = dy0 + (dy1 - dy0 - 0.1) * f
  for (scale, color) in ((1, blue), (1 / 3, green)) {
    curve(steps.map(pxd), steps.map(s => pyd(scale * onecycle(s))), color: color, width: 0.7pt)
  }
  curve(steps.map(pxd), steps.map(s => pyd(wsd(s))), color: blue, width: 0.6pt, dash: "dashed")
  content((dx0, dy0 - 0.03), anchor: "north-west", small[0])
  content((dx1, dy0 - 0.03), anchor: "north-east", small[end])
  note(((dx0 + dx1) / 2, dy0 - 0.3))[AdamW · #text(fill: blue)[3e-3] · #text(fill: green)[S5 dt, A, B: 1e-3, no decay] \ OneCycle, or dashed warmup-stable-decay]

  // e: selection and test
  row-label((12.2, 4.15), [e], [Best epoch, then the test], color: green)
  let (ex0, ex1, ey0, ey1) = (12.6, 15.4, 1.1, 3.25)
  axes(ex0, ey0, ex1, ey1)
  let epochs = range(50)
  let val = epochs.map(e => 0.42 + 0.3 * (1 - calc.exp(-e / 9)) - 0.002 * calc.max(0, e - 30) + 0.012 * noise(50, 140).at(e))
  let best = val.enumerate().sorted(key: ((_, v)) => -v).first()
  let pxe(e) = ex0 + (ex1 - ex0) * e / 49
  let pye(v) = ey0 + (ey1 - ey0 - 0.1) * (v - 0.35) / 0.45
  curve(epochs.map(pxe), val.map(pye), color: blue, width: 0.7pt)
  content((pxe(best.at(0)), pye(best.at(1)) + 0.02), anchor: "south", text(size: 8pt, fill: orange)[★])
  content((ex0 + 0.05, ey1), anchor: "north-west", small[val finger-flexion r])
  content((ex1, ey0 - 0.03), anchor: "north-east", small[epoch])
  note(((ex0 + ex1) / 2, ey0 - 0.3))[fixed windows of held-out \ intact subjects, each dataset alike]
  arrow((15.5, 2.2), (15.9, 2.2))
  rect((16.0, 1.1), (18.0, 3.25), radius: 0.06, fill: kinds.result.fill, stroke: 0.6pt + green)
  content((17.0, 2.18), align(center, text(size: 6pt)[
    test subjects, \ whole recordings \ streamed \
    #v(2pt) r, RMSE (deg) \ per joint, subject, \ dataset, condition
  ]))
})
