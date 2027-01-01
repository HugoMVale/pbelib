// Interactive figures of the gallery. Each element with the class `pbe-demo` gets a drawing of the
// particles, their distribution, its history, and controls. The calculations are made by pbelib itself,
// compiled to WebAssembly from `crates/pbelib-wasm`.
//
// Without that module, nothing is added to the page, which still has the static figure.

const SVG = "http://www.w3.org/2000/svg";
const MAX_PARTICLES = 300;
const SECONDS = 8; // Duration of the animation

const number = (name, label, min, max, step, value) => ({ name, label, min, max, step, value });
const logarithmic = (...args) => ({ ...number(...args), log: true });
const choice = (name, label, options, value = 0) => ({ name, label, options, value });

// `power` is the conserved moment: 1 if x is a volume, and 3 if it is a size. The distribution is
// multiplied by x^weight.
const VOLUME = { power: 1, weight: 2, log: true, xlabel: "Volume", ylabel: "Mass per log. interval" };
const CRYSTALS = { power: 3, weight: 3, scale: 20, xlabel: "Size", ylabel: "Mass per size", hexagons: true };

const CASES = {
  aggregation: {
    hint: "Try a grid with 30 cells: it is too coarse, and too many large particles are formed.",
    ...VOLUME,
    range: [1e-2, 1e4],
    parameters: [
      choice("frequency", "Frequency", ["constant", "shear flow", "sum"]),
      number("cells", "Cells of the grid", 30, 120, 10, 100),
    ],
  },
  breakage: {
    hint: "Try erosion: small fragments leave particles that stay large.",
    ...VOLUME,
    range: [1e-4, 20],
    parameters: [
      choice("fragments", "Fragments", ["random", "two halves", "erosion, 1% and 99%"]),
      number("exponent", "Exponent of the frequency", 0.5, 2, 0.25, 1),
    ],
  },
  equilibrium: {
    hint: "Try other initial mean volumes: the final distribution is always the same.",
    ...VOLUME,
    range: [1e-3, 300],
    exact: "equilibrium",
    parameters: [
      logarithmic("breakage", "Breakage frequency", 0.05, 5, 0.05, 0.5),
      logarithmic("mean", "Initial mean volume", 0.1, 10, 0.05, 0.1),
    ],
  },
  growth: {
    hint: "Try order 1: it smears the peaks, even with many cells.",
    power: 3,
    weight: 0,
    xlabel: "Size",
    ylabel: "Number density",
    parameters: [
      choice("order", "Order of the method", ["1", "3", "5"], 2),
      number("cells", "Cells of the grid", 50, 300, 10, 200),
    ],
    values: { order: [1, 3, 5] },
  },
  seeded_batch: {
    hint: "Try more seeds: fewer new crystals are formed.",
    ...CRYSTALS,
    environment: "Supersaturation",
    parameters: [
      logarithmic("seeds", "Mass of the seeds", 0.001, 0.2, 0.05, 0.01),
      number("order", "Order of nucleation", 1, 6, 0.5, 3),
    ],
  },
  crystallizer: {
    hint: "Try a high order of nucleation: the supersaturation oscillates for longer.",
    ...CRYSTALS,
    range: [0, 0.6],
    environment: "Supersaturation",
    exact: "steady state",
    parameters: [
      number("tau", "Residence time", 0.5, 2, 0.1, 1),
      number("order", "Order of nucleation", 1, 6, 0.5, 3),
    ],
  },
};

const format = (value) => {
  if (value === 0) return "0";
  const size = Math.abs(value);
  return size >= 1e4 || size < 1e-3 ? value.toExponential(1) : String(Number(value.toPrecision(3)));
};

function html(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

function svg(tag, attributes = {}, parent = null) {
  const element = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  parent?.append(element);
  return element;
}

/** Chart with one axis of each type. The scales are functions that give positions. */
class Chart {
  constructor(width, height, label, margin) {
    this.width = width;
    this.height = height;
    this.margin = margin;
    this.root = svg("svg", { viewBox: `0 0 ${width} ${height}`, role: "img", "aria-label": label });
    this.axes = svg("g", { class: "pbe-axes" }, this.root);
    this.lines = svg("g", {}, this.root);
  }

  setAxes({ x: [xmin, xmax], y: ymax, log = false, xlabel, ylabel }) {
    const { left, right, top, bottom } = this.margin;
    const width = this.width - left - right;
    const height = this.height - top - bottom;
    const position = log ? Math.log10 : (value) => value;
    const [start, end] = [position(xmin), position(xmax)];
    this.range = [xmin, xmax];
    this.x = (value) => left + ((position(value) - start) / (end - start)) * width;
    this.y = (value) => top + height * (1 - value / ymax);
    this.invert = (pixel) => {
      const value = start + ((pixel - left) / width) * (end - start);
      return log ? 10 ** value : value;
    };

    this.axes.replaceChildren();
    const base = top + height;
    for (const value of ticks(0, ymax, 3)) {
      const y = this.y(value);
      svg("line", { x1: left, x2: left + width, y1: y, y2: y, class: "pbe-grid" }, this.axes);
      this.text(format(value), left - 6, y + 4, "end");
    }
    for (const value of log ? decades(xmin, xmax) : ticks(xmin, xmax, 5)) {
      const x = this.x(value);
      svg("line", { x1: x, x2: x, y1: base, y2: base + 4, class: "pbe-tick" }, this.axes);
      if (log) {
        const text = this.text("10", x, base + 18, "middle");
        const exponent = svg("tspan", { dy: -5, "font-size": "0.75em" }, text);
        exponent.textContent = Math.round(Math.log10(value));
      } else {
        this.text(format(value), x, base + 18, "middle");
      }
    }
    svg("line", { x1: left, x2: left + width, y1: base, y2: base, class: "pbe-tick" }, this.axes);
    this.text(xlabel, left + width / 2, this.height - 4, "middle");
    this.text(ylabel, left, top - 8, "start");
  }

  text(content, x, y, anchor) {
    const element = svg("text", { x, y, "text-anchor": anchor }, this.axes);
    element.textContent = content;
    return element;
  }

  line(kind) {
    return svg("path", { class: `pbe-line pbe-${kind}` }, this.lines);
  }

  path(xs, ys) {
    let path = "";
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] < this.range[0] || xs[i] > this.range[1]) continue;
      path += `${path ? "L" : "M"}${this.x(xs[i]).toFixed(1)},${this.y(ys[i]).toFixed(1)}`;
    }
    return path;
  }
}

function ticks(min, max, count) {
  const rough = (max - min) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((factor) => factor * power).find((value) => value >= rough * 0.999);
  const result = [];
  for (let i = Math.ceil(min / step); i * step <= max * (1 + 1e-9); i++) result.push(i * step);
  return result;
}

function decades(min, max) {
  const result = [];
  for (let i = Math.ceil(Math.log10(min) - 1e-9); i <= Math.log10(max) + 1e-9; i++) result.push(10 ** i);
  return result;
}

/** Results of a case, in the form of the figures. */
class Results {
  constructor(output, config) {
    const { times, edges, u, y, exact } = output;
    output.free();
    const n = edges.length - 1;
    Object.assign(this, { times, edges, n, y });
    this.centers = Array.from({ length: n }, (_, i) => (edges[i] + edges[i + 1]) / 2);
    const factors = this.centers.map((x) => (config.scale ?? 1) * x ** config.weight);
    const split = (values) =>
      Array.from({ length: values.length / n }, (_, t) => values.subarray(t * n, (t + 1) * n));
    const weigh = (values) => split(values).map((row) => factors.map((factor, i) => factor * row[i]));
    this.density = split(u);
    this.curves = weigh(u);
    this.exact = weigh(exact);
    this.numbers = this.density.map((row) =>
      row.reduce((sum, value, i) => sum + Math.max(value, 0) * (edges[i + 1] - edges[i]), 0),
    );
  }

  /** Sizes of `count` particles that represent the distribution. */
  sample(frame, count) {
    const row = this.density[frame];
    const sums = [0];
    for (let i = 0; i < this.n; i++) {
      sums.push(sums[i] + Math.max(row[i], 0) * (this.edges[i + 1] - this.edges[i]));
    }
    return Array.from({ length: count }, (_, k) => {
      // Evenly distributed for any count, so particles can be added and removed at the end
      const target = ((0.5 + k * 0.6180339887) % 1) * sums[this.n];
      let [low, high] = [0, this.n];
      while (high - low > 1) {
        const middle = (low + high) >> 1;
        if (sums[middle] <= target) low = middle;
        else high = middle;
      }
      const fraction = (target - sums[low]) / (sums[low + 1] - sums[low] || 1);
      return this.edges[low] + fraction * (this.edges[low + 1] - this.edges[low]);
    });
  }
}

/** Drawing of particles in a box of 300 x 300. */
class Particles {
  constructor(config) {
    this.config = config;
    this.root = svg("svg", {
      viewBox: "0 0 300 300",
      role: "img",
      "aria-label": "Drawing of the particles",
      class: "pbe-box",
    });
    this.shapes = [];
  }

  /** Use the same scales for all times, so that numbers and sizes can be compared. */
  setScale(results) {
    const largest = Math.max(...results.numbers);
    this.perParticle = largest / MAX_PARTICLES;
    let area = 0;
    let size = 0;
    for (let frame = 0; frame < results.times.length; frame += 10) {
      const sizes = this.sizes(results, frame);
      area = Math.max(area, sizes.reduce((sum, r) => sum + Math.PI * r * r, 0));
      size = Math.max(size, ...sizes);
    }
    // At most 30% of the box is covered, and no particle is larger than a quarter of it
    this.scale = Math.min(Math.sqrt((0.3 * 300 * 300) / area), 75 / size);
  }

  sizes(results, frame) {
    const count = Math.round(results.numbers[frame] / this.perParticle);
    return results.sample(frame, count).map((x) => x ** (this.config.power === 1 ? 1 / 3 : 1));
  }

  draw(results, frame) {
    const sizes = this.sizes(results, frame);
    while (this.shapes.length < sizes.length) {
      const shape = this.config.hexagons
        ? svg("polygon", { points: "1,0 .5,.866 -.5,.866 -1,0 -.5,-.866 .5,-.866" })
        : svg("circle", { r: 1 });
      this.shapes.push(shape);
      this.root.append(shape);
    }
    this.shapes.forEach((shape, k) => {
      shape.style.display = k < sizes.length ? "" : "none";
      if (k >= sizes.length) return;
      const radius = Math.max(this.scale * sizes[k], 0.8);
      // Points that fill the box evenly, for any number of them
      const place = (factor) => radius + ((0.5 + (k + 1) * factor) % 1) * (300 - 2 * radius);
      const [x, y] = [place(0.7548776662), place(0.5698402910)];
      shape.setAttribute("transform", `translate(${x.toFixed(1)} ${y.toFixed(1)}) scale(${radius.toFixed(2)})`);
    });
  }
}

class Demo {
  constructor(root, name, run, narrow) {
    this.name = name;
    this.config = CASES[name];
    this.run = run;
    this.frame = 0;
    this.build(root, narrow);
    this.compute();
  }

  build(root, narrow) {
    const { config } = this;
    this.particles = new Particles(config);
    this.chart = new Chart(460, 300, "Distribution of the particles", { left: 52, right: 12, top: 28, bottom: 42 });
    this.initial = this.chart.line("initial");
    this.current = this.chart.line("current");
    this.exact = this.chart.line("exact");
    this.cursor = svg("line", { class: "pbe-cursor", visibility: "hidden" }, this.chart.root);
    this.history = new Chart(narrow ? 400 : 780, 130, "Evolution in time", { left: 52, right: 12, top: 24, bottom: 36 });
    this.evolution = this.history.line("current");
    this.now = svg("circle", { r: 5, class: "pbe-now" }, this.history.root);

    const key = (kind, label) => html("span", { class: `pbe-key pbe-key-${kind}` }, label);
    this.initialKey = key("initial", "start");
    this.exactKey = key("exact", config.exact ? `exact ${config.exact}` : "exact");
    const legend = html("div", { class: "pbe-legend" }, this.initialKey, key("current", "pbelib"), this.exactKey);
    this.tip = html("span", { class: "pbe-tip" });
    legend.append(this.tip);

    this.inputs = config.parameters.map((parameter) => this.input(parameter));
    this.play = html("button", { type: "button", class: "pbe-play" }, "Play");
    this.play.addEventListener("click", () => (this.playing ? this.stop() : this.start()));
    this.slider = html("input", { type: "range", min: 0, step: 1, value: 0, "aria-label": "Time" });
    this.slider.addEventListener("input", () => {
      this.stop();
      this.show(Number(this.slider.value));
    });
    this.readout = html("output", { class: "pbe-readout" });

    this.chart.root.addEventListener("pointermove", (event) => this.hover(event));
    this.chart.root.addEventListener("pointerleave", () => this.hover(null));

    root.append(
      html("div", { class: "pbe-controls" }, ...this.inputs.map(({ element }) => element)),
      html(
        "div",
        { class: "pbe-figures" },
        this.particles.root,
        html("div", {}, legend, this.chart.root),
      ),
      html("div", { class: "pbe-time" }, this.play, this.slider, this.readout),
      this.history.root,
      html("p", { class: "pbe-hint" }, `${config.hint} The drawing shows a sample of at most ${MAX_PARTICLES} particles.`),
    );
  }

  /** Control for a parameter, with a function that gives its value. */
  input(parameter) {
    const { name, label, options, min, max, step, log } = parameter;
    if (options) {
      const select = html("select", { name });
      options.forEach((option, i) => select.append(html("option", { value: i }, option)));
      select.value = parameter.value;
      select.addEventListener("change", () => this.update());
      const values = this.config.values?.[name];
      const value = () => (values ? values[Number(select.value)] : Number(select.value));
      return { element: html("label", {}, html("span", {}, label), select), value };
    }
    const scale = log ? Math.log10 : (x) => x;
    const range = html("input", {
      type: "range",
      name,
      min: scale(min),
      max: scale(max),
      step: log ? "any" : step,
      value: scale(parameter.value),
    });
    const value = () => (log ? 10 ** Number(range.value) : Number(range.value));
    const text = html("output", {}, format(value()));
    // Steps for the arrow keys, which `any` does not define
    if (log) {
      range.addEventListener("keydown", (event) => {
        const direction = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1 }[event.key];
        if (!direction) return;
        event.preventDefault();
        range.value = Number(range.value) + direction * step;
        range.dispatchEvent(new Event("input"));
      });
    }
    range.addEventListener("input", () => {
      text.textContent = format(value());
      range.setAttribute("aria-valuetext", text.textContent);
      this.update();
    });
    range.setAttribute("aria-valuetext", text.textContent);
    return { element: html("label", {}, html("span", {}, label, " ", text), range), value };
  }

  /** Repeat the calculation, at most once per frame of the screen. */
  update() {
    if (this.pending) return;
    this.pending = true;
    requestAnimationFrame(() => {
      this.pending = false;
      this.compute();
    });
  }

  compute() {
    const { config } = this;
    const parameters = new Float64Array(this.inputs.map(({ value }) => value()));
    const results = new Results(this.run(this.name, parameters), config);
    this.results = results;
    const last = results.times.length - 1;
    this.slider.max = last;

    const { edges, n } = results;
    let range = config.range ?? [edges[0], edges[n]];
    if (!config.log) range = [edges[0], edges[0] + (edges[n] - edges[0]) * (config.range?.[1] ?? 1)];
    const highest = Math.max(...[...results.curves, ...results.exact].map((row) => Math.max(...row)));
    this.chart.setAxes({ ...config, x: range, y: 1.05 * highest });
    const empty = results.numbers[0] === 0;
    this.initialKey.hidden = empty;
    this.initial.setAttribute("d", empty ? "" : this.chart.path(results.centers, results.curves[0]));
    this.exactKey.hidden = results.exact.length === 0;

    const values = config.environment ? results.y : results.numbers;
    this.history.setAxes({
      x: [0, results.times[last]],
      y: 1.05 * Math.max(...values),
      xlabel: "Time",
      ylabel: config.environment ?? "Number of particles",
    });
    this.evolution.setAttribute("d", this.history.path(results.times, values));
    this.values = values;
    this.particles.setScale(results);
    this.show(Math.min(this.frame, last));
  }

  show(frame) {
    const { results, config } = this;
    this.frame = frame;
    this.slider.value = frame;
    const time = format(results.times[frame]);
    this.slider.setAttribute("aria-valuetext", `t = ${time}`);
    this.current.setAttribute("d", this.chart.path(results.centers, results.curves[frame]));
    const exact = results.exact[results.exact.length === 1 ? 0 : frame];
    this.exact.setAttribute("d", exact ? this.chart.path(results.centers, exact) : "");
    this.now.setAttribute("cx", this.history.x(results.times[frame]));
    this.now.setAttribute("cy", this.history.y(this.values[frame]));
    this.particles.draw(results, frame);
    let text = `t = ${time}, number of particles ${format(results.numbers[frame])}`;
    if (config.environment) text += `, ${config.environment.toLowerCase()} ${format(results.y[frame])}`;
    this.readout.textContent = text;
    if (this.pointer) this.hover(this.pointer);
  }

  /** Show the values for the cell below the pointer. */
  hover(event) {
    this.pointer = event;
    const { chart, results, cursor, tip } = this;
    const box = chart.root.getBoundingClientRect();
    const x = event ? chart.invert(((event.clientX - box.left) / box.width) * chart.width) : NaN;
    if (!(x >= chart.range[0] && x <= chart.range[1])) {
      cursor.setAttribute("visibility", "hidden");
      tip.textContent = "";
      return;
    }
    const cell = Math.max(0, results.edges.findIndex((edge) => edge > x) - 1);
    const position = chart.x(results.centers[cell]);
    for (const [name, value] of Object.entries({
      x1: position,
      x2: position,
      y1: chart.margin.top,
      y2: chart.height - chart.margin.bottom,
      visibility: "visible",
    })) {
      cursor.setAttribute(name, value);
    }
    const value = format(results.curves[this.frame][cell]);
    tip.textContent = `${this.config.xlabel} ${format(results.centers[cell])}: ${value}`;
  }

  start() {
    const last = this.results.times.length - 1;
    const first = this.frame >= last ? 0 : this.frame;
    const begin = performance.now();
    this.playing = true;
    this.play.textContent = "Pause";
    const step = (now) => {
      if (!this.playing) return;
      const frame = first + Math.floor(((now - begin) / 1000 / SECONDS) * last);
      this.show(Math.min(Math.max(frame, first), last));
      if (frame >= last) this.stop();
      else requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  stop() {
    this.playing = false;
    this.play.textContent = "Play";
  }
}

const elements = document.querySelectorAll(".pbe-demo");
if (elements.length) {
  try {
    const { default: init, run } = await import("./wasm/pbelib_wasm.js");
    await init();
    for (const element of elements) {
      // Added to the page only if the first calculation works
      const figure = html("div");
      new Demo(figure, element.dataset.case, run, element.clientWidth < 600);
      element.replaceChildren(...figure.children);
      element.classList.add("pbe-ready");
    }
  } catch (error) {
    console.warn("The interactive figure is not available:", error);
  }
}
