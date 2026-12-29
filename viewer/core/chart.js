// A small line chart: one x axis (frames or steps), a marker at the current x, click or drag to go there.
const SVG = 'http://www.w3.org/2000/svg';
const node = (name, attributes, text) => {
  const element = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  if (text !== undefined) element.textContent = text;
  return element;
};

export const formatNumber = value => !Number.isFinite(value) ? '–'
  : value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 1e5) ? value.toExponential(1) : String(+value.toPrecision(3));

const WIDTH = 250, HEIGHT = 96, LEFT = 40, RIGHT = 6, TOP = 8, BOTTOM = 18;

export class Chart {
  constructor(container, {onPick, xName}) {
    this.svg = node('svg', {viewBox: `0 0 ${WIDTH} ${HEIGHT}`, class: 'chart', role: 'img'});
    this.xName = xName;
    container.append(this.svg);
    const pick = event => {
      if (!this.count) return;
      const box = this.svg.getBoundingClientRect();
      const x = ((event.clientX - box.left) / box.width * WIDTH - LEFT) / (WIDTH - LEFT - RIGHT);
      onPick(Math.round(Math.max(0, Math.min(1, x)) * (this.count - 1)));
    };
    this.svg.addEventListener('pointerdown', event => { this.svg.setPointerCapture(event.pointerId); pick(event); });
    this.svg.addEventListener('pointermove', event => { if (event.buttons) pick(event); });
  }

  /** series: [{color, values}] */
  draw(series, current, {log = false, label = ''} = {}) {
    this.count = Math.max(...series.map(line => line.values.length));
    const values = series.flatMap(line => [...line.values]).filter(value => Number.isFinite(value) && (!log || value > 0));
    this.svg.replaceChildren();
    this.svg.setAttribute('aria-label', label);
    if (!values.length) {
      this.count = 0;
      this.svg.append(node('text', {x: WIDTH / 2, y: HEIGHT / 2, 'text-anchor': 'middle'}, 'not defined here'));
      return;
    }
    const scale = log ? Math.log10 : value => value;
    let low = log ? scale(Math.min(...values)) : 0, high = scale(Math.max(...values));
    if (high - low < 1e-12) high = low + (Math.abs(low) || 1) * .1;
    const x = index => LEFT + (WIDTH - LEFT - RIGHT) * (this.count > 1 ? index / (this.count - 1) : .5);
    const y = value => TOP + (HEIGHT - TOP - BOTTOM) * (1 - (scale(value) - low) / (high - low));
    for (const position of [low, high]) {
      const value = log ? 10 ** position : position;
      this.svg.append(node('line', {x1: LEFT, x2: WIDTH - RIGHT, y1: y(value), y2: y(value), class: 'grid'}));
      this.svg.append(node('text', {x: LEFT - 5, y: y(value) + 3.5, 'text-anchor': 'end'}, formatNumber(value)));
    }
    this.svg.append(node('text', {x: LEFT, y: HEIGHT - 4}, `${this.xName} ${this.xName === 'frame' ? 1 : 0}`));
    if (this.count > 1) this.svg.append(node('text', {x: WIDTH - RIGHT, y: HEIGHT - 4, 'text-anchor': 'end'}, String(this.xName === 'frame' ? this.count : this.count - 1)));
    this.svg.append(node('line', {x1: x(current), x2: x(current), y1: TOP, y2: HEIGHT - BOTTOM, class: 'marker'}));
    for (const {color, values: line} of series) {
      let path = '', open = false;
      line.forEach((value, index) => {
        const valid = Number.isFinite(value) && (!log || value > 0);
        if (valid) path += `${open ? 'L' : 'M'}${x(index).toFixed(1)} ${y(value).toFixed(1)}`;
        open = valid;
      });
      this.svg.append(node('path', {d: path, stroke: color, class: 'line'}));
      if (Number.isFinite(line[current])) this.svg.append(node('circle', {cx: x(current), cy: y(line[current]), r: 3, fill: color}));
    }
  }
}
