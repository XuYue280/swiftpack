// Step-through animation of the 2MM baselines 6 - 12 on 8x8 matrices.
// Usage in markdown: <div class="mm-anim" data-baseline="6"></div>
(function () {
  const N = 8;
  // cell states: 0 idle, 1 read, 2 write, 5 partial, 6 complete
  const CLS = { 0: "idle", 1: "read", 2: "write", 5: "partial", 6: "complete" };
  const LEG = [[1, "read"], [2, "write"], [5, "partial"], [6, "complete"]];
  const R = (M, r, c, h, w) => [M, r, c, h, w];

  function gen(id) {
    const S = [];
    let mats, outs;
    const ev = () => ({ read: [], write: [], add: [], box: [] });

    if (id === 6) {            // single-level blocking on i and k
      mats = ["A", "B", "temp"]; outs = ["temp"];
      for (let ib = 0; ib < N; ib += 4) for (let kb = 0; kb < N; kb += 4) {
        const e = ev();
        e.read.push(R("A", ib, kb, 4, 4), R("B", kb, 0, 4, N));
        e.write.push(R("temp", ib, 0, 4, N)); e.add.push([...R("temp", ib, 0, 4, N), 4]);
        S.push(e);
      }
    }
    if (id === 7) {            // k unrolled by 4
      mats = ["A", "B", "temp"]; outs = ["temp"];
      for (let i = 0; i < N; i++) for (let k = 0; k < N; k += 4) {
        const e = ev();
        e.read.push(R("A", i, k, 1, 4), R("B", k, 0, 4, N));
        e.write.push(R("temp", i, 0, 1, N)); e.add.push([...R("temp", i, 0, 1, N), 4]);
        S.push(e);
      }
    }
    if (id === 8) {            // outer 4x4 block on i, k; inner 2x2
      mats = ["A", "B", "temp"]; outs = ["temp"];
      for (let ib = 0; ib < N; ib += 4) for (let kb = 0; kb < N; kb += 4)
        for (let r = ib; r < ib + 4; r += 2) for (let k = kb; k < kb + 4; k += 2)
          for (let j = 0; j < N; j += 2) {
            const e = ev();
            e.read.push(R("A", r, k, 2, 2), R("B", k, j, 2, 2));
            e.write.push(R("temp", r, j, 2, 2)); e.add.push([...R("temp", r, j, 2, 2), 2]);
            e.box.push(R("A", ib, kb, 4, 4), R("B", kb, 0, 4, N), R("temp", ib, 0, 4, N));
            S.push(e);
          }
    }
    if (id === 9) {            // 2x2 temp tile, used right away by the 2nd matmul
      mats = ["A", "Bᵀ", "temp", "C", "D"]; outs = ["temp", "D"];
      for (let r = 0; r < N; r += 2) for (let j = 0; j < N; j += 2) {
        let e = ev();
        e.read.push(R("A", r, 0, 2, N), R("Bᵀ", j, 0, 2, N));
        e.write.push(R("temp", r, j, 2, 2)); e.add.push([...R("temp", r, j, 2, 2), N]);
        S.push(e);
        e = ev();
        e.read.push(R("temp", r, j, 2, 2), R("C", j, 0, 2, N));
        e.write.push(R("D", r, 0, 2, N)); e.add.push([...R("D", r, 0, 2, N), 2]);
        S.push(e);
      }
    }
    if (id === 10) {           // fill a 4x4 outer block of temp, then the 2nd matmul
      mats = ["A", "Bᵀ", "temp", "Cᵀ", "D"]; outs = ["temp", "D"];
      for (let ib = 0; ib < N; ib += 4) for (let jb = 0; jb < N; jb += 4) {
        const bx = [R("A", ib, 0, 4, N), R("Bᵀ", jb, 0, 4, N), R("temp", ib, jb, 4, 4),
                    R("Cᵀ", 0, jb, N, 4), R("D", ib, 0, 4, N)];
        for (let r = ib; r < ib + 4; r += 2) for (let jt = jb; jt < jb + 4; jt += 2) {
          const e = ev();
          e.read.push(R("A", r, 0, 2, N), R("Bᵀ", jt, 0, 2, N));
          e.write.push(R("temp", r, jt, 2, 2)); e.add.push([...R("temp", r, jt, 2, 2), N]);
          e.box.push(...bx); S.push(e);
        }
        for (let r = ib; r < ib + 4; r += 2) for (let jj = 0; jj < N; jj += 2) {
          const e = ev();
          e.read.push(R("temp", r, jb, 2, 4), R("Cᵀ", jj, jb, 2, 4));
          e.write.push(R("D", r, jj, 2, 2)); e.add.push([...R("D", r, jj, 2, 2), 4]);
          e.box.push(...bx); S.push(e);
        }
      }
    }
    if (id === 11 || id === 12) {  // 2x2 micro kernel; per 4-row task: temp, then D
      const t = id === 12;
      const Bn = t ? "Bᵀ" : "B", Cn = t ? "Cᵀ" : "C";
      mats = ["A", Bn, "temp", Cn, "D"]; outs = ["temp", "D"];
      const MC = 4, NC = 4;
      const cols = (M, j, w) => (t ? R(M, j, 0, w, N) : R(M, 0, j, N, w));
      for (let i0 = 0; i0 < N; i0 += MC) {
        for (let jb = 0; jb < N; jb += NC) for (let r = i0; r < i0 + MC; r += 2)
          for (let j = jb; j < jb + NC; j += 2) {
            const e = ev();
            e.read.push(R("A", r, 0, 2, N), cols(Bn, j, 2));
            e.write.push(R("temp", r, j, 2, 2)); e.add.push([...R("temp", r, j, 2, 2), N]);
            e.box.push(R("A", i0, 0, MC, N), cols(Bn, jb, NC), R("temp", i0, jb, MC, NC));
            S.push(e);
          }
        for (let jb = 0; jb < N; jb += NC) for (let r = i0; r < i0 + MC; r += 2)
          for (let j = jb; j < jb + NC; j += 2) {
            const e = ev();
            e.read.push(R("temp", r, 0, 2, N), cols(Cn, j, 2));
            e.write.push(R("D", r, j, 2, 2)); e.add.push([...R("D", r, j, 2, 2), N]);
            e.box.push(R("temp", i0, 0, MC, N), cols(Cn, jb, NC), R("D", i0, jb, MC, NC));
            S.push(e);
          }
      }
    }
    if (!mats) return null;

    const cnt = {};
    outs.forEach((m) => (cnt[m] = Array(N * N).fill(0)));
    const snaps = S.map((e) => {
      e.add.forEach(([M, r, c, h, w, v]) => {
        for (let i = r; i < r + h; i++) for (let j = c; j < c + w; j++) cnt[M][i * N + j] += v;
      });
      const s = {};
      mats.forEach((m) => {
        s[m] = Array(N * N).fill(0);
        if (cnt[m]) cnt[m].forEach((v, i) => (s[m][i] = v === 0 ? 0 : v >= N ? 6 : 5));
      });
      [["read", 1], ["write", 2]].forEach(([k, st]) =>
        e[k].forEach(([M, r, c, h, w]) => {
          for (let i = r; i < r + h; i++) for (let j = c; j < c + w; j++) s[M][i * N + j] = st;
        }));
      return { s, box: e.box };
    });
    return { mats, snaps };
  }

  // 4x3 micro kernel of Baseline 12, one k step: 16 ymm registers x 4 FP64 lanes.
  // Usage: <div class="mm-anim" data-baseline="reg4x3"></div>
  function genReg() {
    const A = [0, 1, 2, 3].map((r) => [0, 1, 2, 3].map((l) => r + 1 + l));
    const B = [0, 1, 2].map((j) => [0, 1, 2, 3].map((l) => ((j + l) % 3) + 1));
    const acc = [];
    for (let r = 0; r < 4; r++) for (let j = 0; j < 3; j++) acc.push("s" + r + j);
    const regs = ["y", "x0", "x1", "x2", ...acc];
    const val = {};
    regs.forEach((n) => (val[n] = null));
    const snaps = [];
    const snap = (rd, wr, mem) => {
      const v = {};
      regs.forEach((n) => (v[n] = val[n] && val[n].slice()));
      snaps.push({ v, rd, wr, mem });
    };
    acc.forEach((n) => (val[n] = [0, 0, 0, 0]));
    snap([], acc, []);
    for (let j = 0; j < 3; j++) val["x" + j] = B[j].slice();
    snap([], ["x0", "x1", "x2"], [["B", 0], ["B", 1], ["B", 2]]);
    for (let r = 0; r < 4; r++) {
      val.y = A[r].slice();
      snap([], ["y"], [["A", r]]);
      for (let j = 0; j < 3; j++) {
        const n = "s" + r + j, x = val["x" + j];
        val[n] = val[n].map((s, l) => s + val.y[l] * x[l]);
        snap(["y", "x" + j], [n], []);
      }
    }
    const cs = 22, lw = 26, nw = 40, rw = nw + 4 * lw, gap = 18;
    const rx0 = (680 - (4 * rw + 3 * gap)) / 2;
    const my = 26, ry = 136, rgap = 12;
    const ax = (680 - (8 * cs + 80)) / 2, bx = ax + 4 * cs + 80;
    const pos = { y: [0, 0], x0: [0, 1], x1: [0, 2], x2: [0, 3] };
    for (let r = 0; r < 4; r++) for (let j = 0; j < 3; j++) pos["s" + r + j] = [r + 1, j + 1];
    const H = ry + 5 * cs + 4 * rgap + 6;
    // register names: y -> A, xj -> B(superscript T)j
    const rname = (n) =>
      n === "y" ? "A" : n[0] === "x" ? `B<tspan dy="-5" font-size="0.75em">T</tspan><tspan dy="5">${n.slice(1)}</tspan>` : n;
    const cell = (st, x, y, w, t) =>
      `<rect class="mm-cell mm-${st}" x="${x}" y="${y}" width="${w}" height="${cs}"/>` +
      (t === null ? "" : `<text class="mm-val${st === "idle" ? "" : " mm-val-on"}" x="${x + w / 2}" y="${y + cs / 2 + 4}" text-anchor="middle">${t}</text>`);
    return {
      n: snaps.length, legend: [[1, "read"], [2, "write"]], box: false,
      svg(k) {
        const s = snaps[k];
        let h = "";
        [["A", A, ax], ["B", B, bx]].forEach(([key, M, x]) => {
          h += `<text class="mm-label" x="${x + 2 * cs}" y="16" text-anchor="middle">${key === "A" ? "A" : "Bᵀ"}</text>`;
          M.forEach((row, i) => {
            const on = s.mem.some(([mm, ii]) => mm === key && ii === i);
            row.forEach((v, l) => (h += cell(on ? "read" : "idle", x + l * cs, my + i * cs, cs, v)));
          });
        });
        regs.forEach((n) => {
          const [pr, pc] = pos[n];
          const x = rx0 + pc * (rw + gap), y = ry + pr * (cs + rgap);
          const st = s.wr.includes(n) ? "write" : s.rd.includes(n) ? "read" : "idle";
          h += `<text class="mm-rname" x="${x + nw - 6}" y="${y + cs / 2 + 4}" text-anchor="end">${rname(n)}</text>`;
          for (let l = 0; l < 4; l++) h += cell(st, x + nw + l * lw, y, lw, s.v[n] ? s.v[n][l] : null);
        });
        return { H, h };
      },
    };
  }

  // matrix-level baselines 6 - 12
  function wrap(g) {
    if (!g) return null;
    return {
      n: g.snaps.length, legend: LEG, box: true,
      svg(k) {
        const sn = g.snaps[k], mats = g.mats, five = mats.length === 5;
        const cs = five ? 14 : 22, mw = cs * N, opw = five ? 28 : 56;
        const ops = five ? ["×", "→", "×", "→"] : ["×", "→"];
        const tot = mats.length * mw + ops.length * opw, x0 = (680 - tot) / 2, y0 = 26;
        let h = "";
        const X = {};
        mats.forEach((m, mi) => {
          const x = x0 + mi * (mw + opw);
          X[m] = x;
          h += `<text class="mm-label" x="${x + mw / 2}" y="16" text-anchor="middle">${m}</text>`;
          for (let i = 0; i < N; i++) for (let j = 0; j < N; j++)
            h += `<rect class="mm-cell mm-${CLS[sn.s[m][i * N + j]]}" x="${x + j * cs}" y="${y0 + i * cs}" width="${cs}" height="${cs}"/>`;
          if (mi < ops.length)
            h += `<text class="mm-op" x="${x + mw + opw / 2}" y="${y0 + mw / 2 + 5}" text-anchor="middle">${ops[mi]}</text>`;
        });
        sn.box.forEach(([M, r, c, hh, w]) => {
          h += `<rect class="mm-outer" x="${X[M] + c * cs}" y="${y0 + r * cs}" width="${w * cs}" height="${hh * cs}"/>`;
        });
        return { H: y0 + mw + 10, h };
      },
    };
  }

  function mount(root) {
    const id = root.dataset.baseline;
    const data = id === "reg4x3" ? genReg() : wrap(gen(parseInt(id, 10)));
    if (!data) return;
    root.innerHTML =
      '<div class="mm-ctrl">' +
      '<button class="mm-play" type="button" aria-label="Play">&#9654;</button>' +
      '<button class="mm-prev" type="button" aria-label="Previous step">&lsaquo;</button>' +
      '<input class="mm-slider" type="range" min="0" step="1" value="0">' +
      '<button class="mm-next" type="button" aria-label="Next step">&rsaquo;</button>' +
      '<span class="mm-count"></span></div>' +
      '<svg class="mm-svg" width="100%" viewBox="0 0 680 230"></svg>' +
      '<div class="mm-legend">' +
      data.legend.map(([s, t]) => `<span><i class="mm-sw mm-${CLS[s]}"></i>${t}</span>`).join("") +
      (data.box ? '<span><i class="mm-sw mm-box"></i>outer block</span>' : "") + "</div>";

    const sv = root.querySelector(".mm-svg");
    const sl = root.querySelector(".mm-slider");
    const cnt = root.querySelector(".mm-count");
    const play = root.querySelector(".mm-play");
    sl.max = data.n - 1;
    let timer = null;

    function draw() {
      const k = +sl.value, { H, h } = data.svg(k);
      sv.setAttribute("viewBox", `0 0 680 ${H}`);
      sv.innerHTML = h;
      cnt.textContent = `${k + 1} / ${data.n}`;
    }
    function stop() {
      if (timer) { clearInterval(timer); timer = null; }
      play.innerHTML = "&#9654;"; play.setAttribute("aria-label", "Play");
    }
    sl.addEventListener("input", () => { stop(); draw(); });
    root.querySelector(".mm-prev").addEventListener("click", () => {
      stop(); sl.value = Math.max(0, +sl.value - 1); draw();
    });
    root.querySelector(".mm-next").addEventListener("click", () => {
      stop(); sl.value = Math.min(+sl.max, +sl.value + 1); draw();
    });
    play.addEventListener("click", () => {
      if (timer) { stop(); return; }
      if (+sl.value >= +sl.max) sl.value = 0;
      play.innerHTML = "&#10074;&#10074;"; play.setAttribute("aria-label", "Pause");
      timer = setInterval(() => {
        if (+sl.value >= +sl.max) { stop(); return; }
        sl.value = +sl.value + 1; draw();
      }, 450);
    });
    draw();
  }

  function init() {
    document.querySelectorAll(".mm-anim:not([data-mm-ready])").forEach((el) => {
      el.setAttribute("data-mm-ready", "1");
      mount(el);
    });
  }
  // MkDocs Material with instant navigation exposes document$; fall back to DOMContentLoaded
  if (typeof document$ !== "undefined" && document$.subscribe) document$.subscribe(init);
  else if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
