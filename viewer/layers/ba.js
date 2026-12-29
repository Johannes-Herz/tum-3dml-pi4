// Bundle adjustment: solver steps, landmarks, and tracked vs. projected pixels.
import * as THREE from 'three';
import {Chart, formatNumber} from '../core/chart.js';

const MAX_ERROR = 5; // px, end of the colour scale
const LOW = [232, 190, 214], HIGH = [130, 10, 75];
const errorColor = error => {
  const amount = Math.min(1, error / MAX_ERROR);
  return LOW.map((low, index) => low + (HIGH[index] - low) * amount);
};
const css = color => `rgb(${color.map(Math.round).join()})`;

export class BALayer {
  constructor(app) {
    this.app = app;
    this.panel = document.createElement('section');
    this.panel.innerHTML = `
      <h2>Bundle adjustment</h2>
      <div class="step-row">
        <button data-id="play" aria-pressed="false">Play</button>
        <label class="field"><span>Solver step <output data-id="step-value"></output></span><input data-id="step" type="range" min="0" value="0"></label>
      </div>
      <h3>What the solver minimizes (cost)</h3><div data-id="cost"></div>
      <h3>Camera error (ATE)</h3><div data-id="ate"></div>
      <p class="hint">The solver never sees the ground truth. If the cost falls while the camera error rises, it follows wrong tracks or depths.</p>
      <dl data-id="numbers"></dl>
      <label class="check"><span>Landmarks</span><input data-id="landmarks" type="checkbox" checked></label>
      <label class="check"><span>Tracked points on the image</span><input data-id="pixels" type="checkbox" checked></label>
      <label class="field"><span>Draw pixel errors</span><select data-id="magnify"><option value="1">to scale</option><option value="5">5× longer</option><option value="10" selected>10× longer</option></select></label>
      <div class="scale" style="background:linear-gradient(90deg, ${css(LOW)}, ${css(HIGH)})"></div>
      <div class="scale-labels"><span>0 px</span><span>reprojection error</span><span>≥ ${MAX_ERROR} px</span></div>`;
    this.ui = Object.fromEntries([...this.panel.querySelectorAll('[data-id]')].map(element => [element.dataset.id, element]));
    const pickStep = step => { this.stop(); app.set({step}); };
    this.costChart = new Chart(this.ui.cost, {xName: 'step', onPick: pickStep});
    this.ateChart = new Chart(this.ui.ate, {xName: 'step', onPick: pickStep});
    this.ui.step.oninput = () => pickStep(Number(this.ui.step.value));
    for (const id of ['landmarks', 'pixels', 'magnify']) this.ui[id].onchange = () => app.refresh();
    this.ui.play.onclick = () => this.timer ? this.stop() : this.play();

    this.points = new THREE.Points(new THREE.BufferGeometry(), new THREE.ShaderMaterial({
      depthTest: false, transparent: true, toneMapped: false,
      vertexShader: 'attribute vec3 color; varying vec3 vColor; void main() { vColor = color; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); gl_PointSize = 4.; }',
      fragmentShader: 'varying vec3 vColor; void main() { if (length(gl_PointCoord - .5) > .5) discard; gl_FragColor = vec4(vColor, 1.); }',
    }));
    this.points.frustumCulled = false;
    this.points.renderOrder = 1;
    app.world.add(this.points);
  }

  play() {
    const {run, state} = this.app;
    if (state.step >= run.steps - 1) this.app.set({step: 0});
    this.app.set({before: false});
    this.ui.play.textContent = 'Stop';
    this.ui.play.setAttribute('aria-pressed', 'true');
    this.timer = setInterval(() => {
      this.app.set({step: this.app.state.step + 1});
      if (this.app.state.step >= this.app.run.steps - 1) this.stop();
    }, 250);
  }

  stop() {
    clearInterval(this.timer);
    this.timer = null;
    this.ui.play.textContent = 'Play';
    this.ui.play.setAttribute('aria-pressed', 'false');
  }

  /** shared: {observations [T,N,2], mask [T,N]}, data: {landmarks [S,N,3]}, info: this run's entry in scene.json */
  setRun(shared, data, info) {
    this.stop();
    Object.assign(this, {shared, data, info, count: data.landmarks.shape[1]});
    this.ui.step.max = this.app.run.steps - 1;
    this.points.geometry.dispose();
    this.points.geometry = new THREE.BufferGeometry();
    this.points.geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.count * 3), 3));
    this.points.geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(this.count * 3), 3));
  }

  /** Pixel errors at a step, with the real (not exaggerated) poses and landmarks. */
  project(step) {
    const {app, count, shared, data} = this;
    const frames = app.scene.frames.length;
    const {poses, correction} = app.run.data, K = app.base.intrinsics;
    const projected = new Float32Array(frames * count * 2), errors = new Float32Array(frames * count).fill(NaN);
    for (let frame = 0; frame < frames; frame++) {
      const p = (step * frames + frame) * 16, k = frame * 9;
      const focal = correction[(step * frames + frame) * 3 + 2];
      for (let index = 0; index < count; index++) {
        const at = frame * count + index;
        if (!shared.mask[at]) continue;
        const l = (step * count + index) * 3;
        const dx = data.landmarks[l] - poses[p + 3], dy = data.landmarks[l + 1] - poses[p + 7], dz = data.landmarks[l + 2] - poses[p + 11];
        const x = poses[p] * dx + poses[p + 4] * dy + poses[p + 8] * dz;
        const y = poses[p + 1] * dx + poses[p + 5] * dy + poses[p + 9] * dz;
        const z = poses[p + 2] * dx + poses[p + 6] * dy + poses[p + 10] * dz;
        const u = projected[at * 2] = K[k] * focal * x / z + K[k + 2];
        const v = projected[at * 2 + 1] = K[k + 4] * focal * y / z + K[k + 5];
        errors[at] = Math.hypot(u - shared.observations[at * 2], v - shared.observations[at * 2 + 1]);
      }
    }
    return {projected, errors, median: errors.filter(Number.isFinite).sort().at(Math.floor(errors.filter(Number.isFinite).length / 2))};
  }

  update() {
    const {app, count, data} = this, {step, frame, before} = app.state, shown = before ? 0 : step;
    const {run} = app;
    this.ui.step.value = step;
    this.ui['step-value'].textContent = `${step} of ${run.steps - 1}`;
    if (this.key !== `${run.name}/${shown}` || this.owner !== data) {
      this.pixels = this.project(shown);
      this.key = `${run.name}/${shown}`;
      this.owner = data;
    }
    const color = getComputedStyle(document.documentElement).getPropertyValue('--run');
    this.costChart.draw([{color, values: this.info.costs}], step, {log: true, label: 'Cost per solver step'});
    this.ateChart.draw([{color, values: run.ate.map(value => value ?? NaN)}], step, {label: 'Camera error per solver step'});

    this.points.visible = this.ui.landmarks.checked;
    const {position, color: colors} = this.points.geometry.attributes, frames = app.scene.frames.length;
    for (let index = 0; index < count; index++) {
      let sum = 0, seen = 0;
      for (let t = 0; t < frames; t++) {
        const error = this.pixels.errors[t * count + index];
        if (Number.isFinite(error)) { sum += error; seen++; }
      }
      const rgb = errorColor(seen ? sum / seen : 0);
      for (let axis = 0; axis < 3; axis++) {
        const start = data.landmarks[index * 3 + axis], end = data.landmarks[(step * count + index) * 3 + axis];
        position.array[index * 3 + axis] = start + app.amount * (end - start);
        colors.array[index * 3 + axis] = rgb[axis] / 255;
      }
    }
    position.needsUpdate = colors.needsUpdate = true;

    let visible = 0;
    for (let index = 0; index < count; index++) visible += this.shared.mask[frame * count + index];
    app.fillList(this.ui.numbers, [
      ['Median pixel error', `${formatNumber(this.pixels.median)} px`],
      ['Landmarks', count.toLocaleString('en')],
      ['… seen in this frame', visible.toLocaleString('en')],
      ['Finished', this.info.converged ? 'converged' : 'step limit reached'],
    ]);
  }

  /** Draw on the input image; `scale`: canvas pixels per image pixel. */
  drawImage(context, scale) {
    if (!this.ui.pixels.checked) return '';
    const {count, shared} = this, {frame} = this.app.state, magnify = Number(this.ui.magnify.value);
    const visible = [];
    for (let index = 0; index < count; index++) if (shared.mask[frame * count + index]) visible.push(frame * count + index);
    const every = Math.max(1, Math.ceil(visible.length / 400));
    context.lineWidth = Math.max(1.5, scale * .8);
    for (let i = 0; i < visible.length; i += every) {
      const at = visible[i];
      const x = (shared.observations[at * 2] + .5) * scale, y = (shared.observations[at * 2 + 1] + .5) * scale;
      const dx = (this.pixels.projected[at * 2] - shared.observations[at * 2]) * scale * magnify;
      const dy = (this.pixels.projected[at * 2 + 1] - shared.observations[at * 2 + 1]) * scale * magnify;
      context.strokeStyle = context.fillStyle = css(errorColor(this.pixels.errors[at]));
      context.beginPath();
      context.arc(x, y, Math.max(1.8, scale), 0, 7);
      context.fill();
      context.beginPath();
      context.moveTo(x, y);
      context.lineTo(x + dx, y + dy);
      context.stroke();
    }
    return `dot: tracked, line: to the projected landmark${magnify > 1 ? ` (${magnify}×)` : ''}`;
  }

  hide() {
    this.stop();
    this.points.visible = false;
  }

  dispose() {
    this.stop();
    this.app.world.remove(this.points);
    this.points.geometry.dispose();
    this.points.material.dispose();
    this.panel.remove();
  }
}
