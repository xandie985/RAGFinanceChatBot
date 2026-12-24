// The pixel scene behind the headline: a night desk among towers of annual reports.
// Drawn on a 320 by 200 grid and scaled up in whole squares.
const canvas = document.getElementById("scene");
const context = canvas.getContext("2d");
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const [W, H] = [320, 200];
let scale, left, top, width, height;

const box = (color, x, y, w, h) => {
  context.fillStyle = color;
  context.fillRect(left + x, top + y, w, h);
};
// A repeatable scatter, so stars and windows stay put between frames.
const noise = (i) => ((Math.sin(i * 91.7) * 43758.5) % 1 + 1) % 1;

function sky() {
  const bands = ["#0c0e1d", "#121433", "#1b1b47", "#2b2259", "#452a66", "#6b3568", "#9a4664"];
  const horizon = top + 150;
  const step = horizon / bands.length;
  bands.forEach((color, i) => {
    const y = Math.floor(i * step);
    box(color, -left, y - top, width, Math.ceil(step) + 1);
    // Two dithered rows soften the edge between bands.
    if (i) for (let x = 0; x < width; x += 2) {
      box(color, x - left, y - top - 1, 1, 1);
      if (x % 4 === 0) box(color, x + 1 - left, y - top - 3, 1, 1);
    }
  });
  box("#9a4664", -left, 148, width, H);
}

function stars(tick) {
  for (let i = 0; i < 90; i++) {
    if ((i + tick) % 11 === 0) continue;
    box(i % 7 ? "#8f93c9" : "#fff6d5", Math.floor(noise(i) * width) - left, Math.floor(noise(i + 200) * 110) - top, 1, 1);
  }
}

// One tower per report, drawn as a stack of bound pages with lit lines.
function tower(x, y, w, color, lit, seed) {
  box(color, x, y, w, 160 - y);
  box(lit, x, y, w, 2);
  for (let row = y + 6; row < 148; row += 6) {
    for (let col = x + 3; col < x + w - 4; col += 6) {
      const roll = noise(seed + row * 3 + col);
      if (roll > 0.55) box(roll > 0.86 ? lit : "#3a2f63", col, row, 4, 2);
    }
  }
}

function skyline() {
  [[-6, 96, 30], [28, 118, 22], [56, 84, 26], [86, 108, 34], [124, 126, 24], [258, 92, 30], [292, 112, 34]]
    .forEach(([x, y, w], i) => tower(x, y, w, "#231c46", ["#5b8cf0", "#9b6cf0", "#ec7a6c"][i % 3], i * 97));
}

function desk(tick) {
  box("#1c1426", -left, 160, width, H);
  box("#7a4a35", 118, 162, 214, 5);
  box("#4d2e2c", 118, 167, 214, 4);
  for (const x of [128, 312]) box("#4d2e2c", x, 171, 6, 29);

  // Lamp and its light.
  context.globalAlpha = 0.035;
  for (let i = 0; i < 6; i++) box("#ffd98a", 270 - i * 6, 126 + i * 6, 26 + i * 12, 6);
  context.globalAlpha = 1;
  box("#2f3150", 296, 160, 18, 2);
  box("#2f3150", 304, 128, 3, 32);
  box("#2f3150", 288, 124, 19, 3);
  box("#f7c948", 276, 120, 18, 6);
  box("#fff1b8", 279, 126, 12, 2);

  // Three reports, one per company.
  [["#3f6fd8", 0], ["#7d55cf", 1], ["#cf5f55", 2]].forEach(([color, i]) => {
    const [x, y] = [136 + i * 2, 154 - i * 8];
    box(color, x, y, 40, 8);
    box("#f4ecd8", x + 4, y + 2, 34, 4);
    box(color, x + 36, y, 4, 8);
  });

  // A cat asleep on the stack.
  box("#e08a46", 145, 126, 22, 10);
  box("#e08a46", 160, 120, 12, 11);
  box("#e08a46", 160, 117, 3, 3);
  box("#e08a46", 169, 117, 3, 3);
  box("#3b2a2a", 163, 125, 3, 1);
  box("#3b2a2a", 168, 125, 2, 1);
  box("#b8642c", 149, 126, 2, 5);
  box("#b8642c", 154, 126, 2, 5);
  box("#e08a46", 141, tick % 8 < 4 ? 133 : 131, 6, 3);
}

function reader(tick) {
  // Chair, body, head.
  box("#2f3150", 236, 128, 6, 72);
  box("#2e7d6b", 204, 134, 32, 28);
  box("#25655a", 228, 134, 8, 28);
  box("#2f3150", 204, 171, 34, 7);
  box("#2f3150", 204, 178, 7, 22);
  box("#c98a62", 214, 128, 10, 6);
  box("#c98a62", 208, 108, 22, 21);
  box("#2a1c22", 208, 104, 24, 8);
  box("#2a1c22", 226, 110, 8, 14);
  box("#1c1426", 209, 117, 6, 5);
  box("#1c1426", 218, 117, 6, 5);
  box("#9fd8ff", 210, 118, 4, 3);
  box("#9fd8ff", 219, 118, 4, 3);
  box("#1c1426", 215, 118, 3, 1);
  box("#8a4a3c", 212, 125, 6, 1);

  // Laptop with one highlighted figure.
  box("#4a4e78", 180, 138, 24, 22);
  box("#10122a", 182, 140, 20, 17);
  for (let row = 0; row < 4; row++) box("#8f93c9", 184, 142 + row * 4, row === 3 ? 9 : 15, 1);
  box(tick % 6 < 4 ? "#f7c948" : "#a98a35", 190, 149, 9, 3);
  box("#6a6f9e", 176, 160, 34, 2);
  box("#c98a62", 201, 154, 8, 5);
  box("#2e7d6b", 207, 150, 9, 9);

  // A page with a lens over it, floating up.
  const lift = tick % 10 < 5 ? 0 : 2;
  box("#f4ecd8", 246, 92 - lift, 20, 26);
  for (let row = 0; row < 5; row++) box("#8a86a0", 249, 96 - lift + row * 4, row % 2 ? 10 : 14, 1);
  box("#f7c948", 249, 104 - lift, 11, 2);
  box("#9fd8ff", 258, 104 - lift, 11, 11);
  box("#14122b", 260, 106 - lift, 7, 7);
  box("#f7c948", 261, 108 - lift, 5, 2);
  box("#9fd8ff", 268, 114 - lift, 3, 3);
  box("#9fd8ff", 270, 116 - lift, 3, 3);
}

function draw(tick) {
  sky();
  stars(tick);
  skyline();
  desk(tick);
  reader(tick);
}

function fit() {
  const { clientWidth, clientHeight } = canvas;
  // Fill the height, but keep the desk in view on narrow screens.
  scale = Math.max(2, Math.min(Math.floor(clientHeight / H), Math.ceil(clientWidth / 190)));
  [width, height] = [Math.ceil(clientWidth / scale), Math.ceil(clientHeight / scale)];
  [canvas.width, canvas.height] = [width, height];
  left = width < W ? Math.max(width - W, Math.round(width / 2 - 205)) : width - W;
  top = height - H;
  draw(0);
}

new ResizeObserver(fit).observe(canvas);
if (!still) {
  let tick = 0;
  setInterval(() => !document.hidden && draw(++tick), 450);
}
