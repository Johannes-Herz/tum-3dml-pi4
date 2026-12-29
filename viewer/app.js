import * as THREE from 'three';
import {predictedCameraView, SmoothCameraFollower} from './core/camera-follow.js';
import {Chart, formatNumber} from './core/chart.js';
import {Cloud} from './core/cloud.js';
import {ScreenTrackballControls} from './core/controls.js';
import {listScenes, SceneFiles} from './core/data.js';
import {CameraPath, connectionSegments, ThickLines} from './core/lines.js';
import {blendPoses, readPoses, rotationBetween} from './core/poses.js';
import {BALayer} from './layers/ba.js';

// name in the run's `extras` -> class. A layer is only shown for runs that have its data.
const LAYERS = {ba: BALayer};

const byId = id => document.getElementById(id);
const COLORS = Object.fromEntries(['pi4', 'run', 'gt'].map(name => [name, getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim()]));
const label = name => name === 'pi4' ? 'π⁴' : name.replace(/^pi4x-/, '').replace(/^ba$/, 'BA').replace(/^ba-/, 'BA + ').replaceAll('-', ' + ');

const viewport = byId('viewport');
const renderer = new THREE.WebGLRenderer({antialias: true, alpha: true});
viewport.prepend(renderer.domElement);
const threeScene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(45, 1, 1e-4, 100);
const controls = new ScreenTrackballControls(camera, renderer.domElement);
Object.assign(controls, {rotateSpeed: 1.5, zoomSpeed: 1.15, panSpeed: 1, staticMoving: true, keys: [], minDistance: 1e-4, maxDistance: 1e3});
const follower = new SmoothCameraFollower(camera, controls);
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
let dirty = true;

const app = {
  world: new THREE.Group(), // world coordinates of pi4, scaled to about 1
  state: {frame: 0, step: 0, before: false, exaggerate: 1, follow: false, playing: false},
  layers: {},

  /** How much of the change to show: 0 = pi4, 1 = the result, more = exaggerated. */
  get amount() { return this.state.before ? 0 : this.state.exaggerate; },

  set(changes) {
    Object.assign(this.state, changes);
    this.state.step = Math.min(this.state.step, (this.run?.steps ?? 1) - 1);
    this.refresh();
  },

  refresh() {
    if (!this.run || this.refreshing) return;
    this.refreshing = requestAnimationFrame(() => { this.refreshing = 0; draw(); });
  },

  fillList(list, rows) {
    list.replaceChildren(...rows.flatMap(([name, value]) => {
      const dt = document.createElement('dt'), dd = document.createElement('dd');
      dt.textContent = name;
      dd.textContent = value;
      return [dt, dd];
    }));
  },
};
threeScene.add(app.world);

const errorChart = new Chart(byId('error-chart'), {xName: 'frame', onPick: frame => { stopPlaying(); app.set({frame}); }});

function message(text, error = false) {
  byId('banner').hidden = !text;
  byId('banner').textContent = text;
  byId('banner').classList.toggle('error', error);
}

// ---- drawing ----

function draw() {
  const {run, scene, state, base} = app, {frame, step} = state;
  const frames = scene.frames.length;
  const target = readPoses(run.data.poses, step);
  const poses = app.poses = blendPoses(base.pi4, target, app.amount);
  const correction = Array.from({length: frames}, (_, t) => {
    const [scale, shift, focal] = run.data.correction.subarray((step * frames + t) * 3);
    return [1 + app.amount * (scale - 1), app.amount * shift, focal ** app.amount];
  });

  app.cloud.setPoses(poses, correction);
  const far = Number(byId('far').value), limit = far >= 1 ? 1e9 : app.depths[Math.floor(far * (app.depths.length - 1))];
  const pixelRatio = renderer.getPixelRatio();
  app.cloud.set({
    frame, mode: byId('mode').value, size: Number(byId('size').value) * pixelRatio, fade: Number(byId('fade').value), far: limit,
    confidence: app.hasConfidence ? Number(byId('confidence').value) : 0, hideMoving: byId('hide-moving').checked,
  });
  const size = Number(byId('camera-size').value) * app.extent;
  // an exaggerated path has no true counterpart: compare with pi4 then
  const alignToRun = byId('gt-align').value === 'run' && app.amount === 1;
  app.gt = alignToRun ? readPoses(run.data.gt, step) : base.gt;
  app.paths.gt.update(app.gt, frame, app.corners, size);
  app.paths.pi4.update(base.pi4, frame, app.corners, size);
  app.paths.run.update(poses, frame, app.corners, size);
  app.links.setSegments(connectionSegments(base.pi4, poses, frame));
  // looking through a camera, the camera drawings would only be in the way
  app.paths.gt.visible = byId('show-gt').checked && !state.follow;
  app.paths.pi4.visible = byId('show-pi4').checked && !state.follow;
  app.paths.run.visible = !state.before && !run.skipped && !state.follow;
  app.links.visible = app.paths.run.visible && byId('show-links').checked;

  const layer = app.layers[app.layerName];
  layer?.update();
  drawImage(layer);
  drawPanel(target);
  if (state.follow) look();
  writeAddress();
  dirty = true;
}

function drawImage(layer) {
  const {scene, state} = app, canvas = byId('image'), [width, height] = scene.image_size;
  const image = app.images[state.frame];
  if (!image.complete) { image.onload = () => app.refresh(); return; }
  const scale = Math.max(1, Math.ceil(canvas.clientWidth * devicePixelRatio / width));
  if (canvas.width !== width * scale) { canvas.width = width * scale; canvas.height = height * scale; }
  const context = canvas.getContext('2d');
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  byId('image-note').textContent = layer?.drawImage?.(context, scale) || 'Input image';
}

function drawPanel(target) {
  const {run, runs, scene, state, base} = app, {frame, step} = state, frames = scene.frames.length;
  byId('frame').value = frame;
  byId('frame-value').textContent = `${frame + 1} / ${frames}`;
  byId('before').setAttribute('aria-pressed', String(state.before));
  byId('look-through').setAttribute('aria-pressed', String(state.follow));
  byId('amount').value = Math.log10(state.exaggerate);
  byId('amount-value').textContent = state.exaggerate === 1 ? 'off (true size)' : `${formatNumber(state.exaggerate)}×`;
  byId('amount-note').hidden = state.exaggerate === 1;
  byId('size-value').textContent = `${byId('size').value} px`;
  byId('fade-value').textContent = `${Math.round(byId('fade').value * 100)}%`;
  byId('far-value').textContent = Number(byId('far').value) >= 1 ? 'off' : `nearest ${Math.round(byId('far').value * 100)}%`;
  byId('camera-size-value').textContent = `${Math.round(byId('camera-size').value * 100)}% of path`;
  byId('confidence-value').textContent = Number(byId('confidence').value).toFixed(2);

  const errors = data => data.center_errors.subarray(0);
  const pi4 = runs[0];
  const series = [{color: COLORS.pi4, values: errors(pi4.data)}];
  if (!run.skipped) series.push({color: COLORS.run, values: run.data.center_errors.subarray(step * frames, (step + 1) * frames)});
  errorChart.draw(series, frame, {label: 'Camera error per frame'});

  const moved = base.pi4[frame].position.distanceTo(target[frame].position) / app.medianDepth * 100;
  const turned = THREE.MathUtils.radToDeg(rotationBetween(base.pi4[frame], target[frame]).angle);
  const change = (before, after, unit = '') => `${formatNumber(before ?? NaN)} → ${formatNumber(after ?? NaN)}${unit}`;
  app.fillList(byId('numbers'), [
    ['This camera moved', `${moved.toFixed(2)}% of scene depth`],
    ['This camera turned', `${turned.toFixed(2)}°`],
    ['Camera error (ATE)', [pi4.ate[0], run.ate[step]].map(ate => ate?.toFixed(4) ?? '–').join(' → ')],
    ['Turn error per frame', change(pi4.rotation[0], run.rotation[step], '°')],
  ]);
}

// ---- view ----

function clip() {
  const distance = camera.position.distanceTo(controls.target);
  camera.near = Math.max(1e-6, Math.min(distance * .01, .002));
  camera.far = distance + 100;
  camera.updateProjectionMatrix();
  dirty = true;
}
controls.addEventListener('viewchange', clip);

const pathPoints = () => [...app.base.pi4, ...(app.gt ?? app.base.gt), ...(app.run.skipped ? [] : app.poses ?? [])].map(pose => pose.position);

function placeView(center, radius, direction, up) {
  if (app.state.follow) app.set({follow: false});
  follower.stop();
  controls.cancelInteraction();
  camera.fov = 45;
  const narrow = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * Math.min(1, camera.aspect);
  controls.target.copy(app.world.localToWorld(center.clone()));
  camera.up.copy(up);
  camera.position.copy(controls.target).addScaledVector(direction.normalize(), radius * app.world.scale.x / narrow);
  camera.lookAt(controls.target);
  controls.update();
  clip();
}

function viewAxes() {
  const middle = app.base.pi4[Math.floor(app.base.pi4.length / 2)].quaternion;
  const axis = (x, y, z) => new THREE.Vector3(x, y, z).applyQuaternion(middle);
  return {forward: axis(0, 0, 1), up: axis(0, -1, 0), right: axis(1, 0, 0)};
}

function fitCameras() {
  const box = new THREE.Box3().setFromPoints(pathPoints());
  const radius = Math.max(box.getSize(new THREE.Vector3()).length() / 2, app.extent * .5) + Number(byId('camera-size').value) * app.extent;
  const {forward, up, right} = viewAxes();
  placeView(box.getCenter(new THREE.Vector3()).addScaledVector(forward, radius * .3), radius * 1.35, forward.clone().negate().addScaledVector(up, .6).addScaledVector(right, .55), up);
}

function fitScene() {
  const {forward, up, right} = viewAxes();
  placeView(app.center, app.sceneSize * .6, forward.clone().negate().addScaledVector(up, .35).addScaledVector(right, .3), up);
}

function look() {
  const pose = app.poses[app.state.frame], matrix = new THREE.Matrix4().compose(pose.position, pose.quaternion, new THREE.Vector3(1, 1, 1));
  const e = matrix.elements;
  const rows = [0, 1, 2, 3].map(row => [0, 1, 2, 3].map(column => e[column * 4 + row]));
  const view = predictedCameraView(rows, {center: app.center.toArray(), scale: 1 / app.world.scale.x});
  // wide enough to see the whole input image
  const [width, height] = app.scene.image_size, K = app.base.intrinsics;
  camera.fov = 2 * THREE.MathUtils.radToDeg(Math.atan(1.05 * Math.max(height / 2 / K[4], width / 2 / K[0] / camera.aspect)));
  if (view) follower.setView(view, app.medianDepth * app.world.scale.x, reducedMotion.matches);
  clip();
}

function resize() {
  const {width, height} = viewport.getBoundingClientRect();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(Math.max(1, width), Math.max(1, height));
  camera.aspect = Math.max(1, width) / Math.max(1, height);
  camera.updateProjectionMatrix();
  controls.handleResize();
  app.refresh();
  dirty = true;
}

let lastTime = performance.now(), playTime = 0;
function animate(now) {
  requestAnimationFrame(animate);
  const elapsed = Math.min(.2, Math.max(0, (now - lastTime) / 1000));
  lastTime = now;
  if (app.state.playing && app.run) {
    playTime += elapsed;
    if (playTime > .1) { playTime = 0; app.set({frame: (app.state.frame + 1) % app.scene.frames.length}); }
  }
  if (follower.update(elapsed)) clip();
  controls.update();
  if (!dirty) return;
  dirty = false;
  renderer.render(threeScene, camera);
}

// ---- loading ----

let generation = 0;

async function openScene(path, wanted = {}) {
  const current = ++generation;
  stopPlaying();
  byId('loading').hidden = false;
  byId('loading').textContent = 'Loading…';
  message('');
  app.files?.dispose();
  const files = app.files = new SceneFiles(path);
  try {
    const scene = await files.json('scene.json');
    if (scene.format !== 'pi4x_compare_v1') throw new Error('Unknown format: export it again');
    const pi4Run = scene.runs[0];
    const [points, base, pi4Data] = await Promise.all([files.bundle(scene.points), files.bundle(scene.base), files.bundle(pi4Run.data)]);
    if (current !== generation) return;
    closeScene();
    pi4Run.data = pi4Data;
    Object.assign(app, {path, scene, runs: scene.runs, shared: {}, hasConfidence: Boolean(points.confidence)});
    app.base = {pi4: readPoses(pi4Data.poses), gt: readPoses(pi4Data.gt), intrinsics: base.intrinsics};
    measure(points);
    app.cloud = new Cloud(points, scene.points.counts);
    app.paths = {gt: new CameraPath(COLORS.gt, 2), pi4: new CameraPath(COLORS.pi4, 3), run: new CameraPath(COLORS.run, 4)};
    app.links = new ThickLines(1.5, 2);
    app.world.add(app.cloud, app.links, ...Object.values(app.paths));
    app.images = scene.frames.map(file => Object.assign(new Image(), {src: files.url(file)}));
    byId('confidence-field').hidden = !points.confidence;
    byId('moving-field').hidden = !points.moving;
    byId('frame').max = scene.frames.length - 1;
    app.state.frame = Math.min(wanted.frame ?? 0, scene.frames.length - 1);
    listRuns();
    const run = scene.runs.find(candidate => candidate.name === wanted.run) ?? scene.runs[1] ?? pi4Run;
    if (await openRun(run, wanted.step)) fitCameras();
  } catch (error) {
    if (error.name === 'AbortError' || current !== generation) return;
    byId('loading').hidden = true;
    message(error.message, true);
    throw error;
  }
}

function closeScene() {
  app.run = null;
  app.poses = null;
  for (const layer of Object.values(app.layers)) layer.dispose();
  app.layers = {};
  for (const object of [app.cloud, app.links, ...Object.values(app.paths ?? {})]) {
    if (object) { app.world.remove(object); object.dispose(); }
  }
}

/** Typical sizes of the scene, from a sample of pi4's points. */
function measure(points) {
  const {scene, base} = app, sample = [], depths = [];
  let start = 0;
  scene.points.counts.forEach((count, frame) => {
    for (let index = start; index < start + count; index += 97) {
      const point = new THREE.Vector3().fromArray(points.position, index * 3);
      depths.push(point.z);
      sample.push(point.applyQuaternion(base.pi4[frame].quaternion).add(base.pi4[frame].position));
    }
    start += count;
  });
  depths.sort((a, b) => a - b);
  app.depths = depths;
  app.medianDepth = depths[Math.floor(depths.length / 2)];
  // far background would make everything else tiny: ignore the outer tenth on every side
  const range = ['x', 'y', 'z'].map(axis => {
    const values = sample.map(point => point[axis]).sort((a, b) => a - b);
    return [values[Math.floor(values.length * .1)], values[Math.floor(values.length * .9)]];
  });
  app.center = new THREE.Vector3(...range.map(([low, high]) => (low + high) / 2));
  app.sceneSize = Math.hypot(...range.map(([low, high]) => high - low));
  const scale = 1 / Math.max(app.sceneSize, 1e-9);
  app.world.scale.setScalar(scale);
  app.world.position.copy(app.center).multiplyScalar(-scale);
  app.world.updateMatrixWorld(true);
  const path = new THREE.Box3().setFromPoints(base.pi4.map(pose => pose.position)).getSize(new THREE.Vector3()).length();
  app.extent = Math.max(path, app.medianDepth * .01); // a camera that stays in place still needs a size
  const [width, height] = scene.image_size, K = base.intrinsics;
  app.corners = [[0, 0], [width, 0], [width, height], [0, height]].map(([u, v]) => new THREE.Vector3((u - K[2]) / K[0], (v - K[5]) / K[4], 1));
}

function listRuns() {
  const pi4 = app.runs[0].ate[0];
  byId('runs').replaceChildren(...app.runs.map((run, index) => {
    const row = document.createElement(index ? 'button' : 'div');
    row.className = 'run';
    row.dataset.name = run.name;
    const ate = run.ate.at(-1);
    const dot = document.createElement('i'), name = document.createElement('span'), score = document.createElement('span');
    name.textContent = label(run.name);
    score.className = 'score';
    score.textContent = run.skipped ? 'skipped' : ate === null ? '–' : ate.toFixed(4);
    if (index && !run.skipped && ate !== null && pi4) {
      const change = document.createElement('small'), percent = Math.round((ate / pi4 - 1) * 100);
      change.textContent = `${percent > 0 ? '+' : percent < 0 ? '−' : '±'}${Math.abs(percent)}%`;
      change.className = percent > 0 ? 'worse' : percent < 0 ? 'better' : '';
      score.append(change);
    }
    row.append(dot, name, score);
    if (index) {
      row.setAttribute('role', 'radio');
      row.onclick = () => openRun(run).catch(error => message(error.message, true));
    }
    return row;
  }));
}

/** Show a run at its last step, or at `step`. */
async function openRun(run, step = Infinity) {
  const {files} = app, request = app.request = {};
  if (run.data.file) {
    byId('loading').hidden = false;
    run.data = await files.bundle(run.data);
  }
  const layerName = Object.keys(run.extras).find(name => LAYERS[name]);
  if (layerName) {
    const extra = run.extras[layerName];
    if (extra.arrays.file) extra.arrays = await files.bundle(extra.arrays);
    app.shared[layerName] ??= await files.bundle(app.scene.shared[layerName]);
  }
  if (files !== app.files || request !== app.request) return false; // something else was chosen meanwhile
  byId('loading').hidden = true;
  app.run = run;
  app.layerName = layerName;
  if (layerName) {
    const layer = app.layers[layerName] ??= new LAYERS[layerName](app);
    layer.setRun(app.shared[layerName], run.extras[layerName].arrays, run.extras[layerName]);
    byId('layers').append(layer.panel);
  }
  for (const [name, layer] of Object.entries(app.layers)) {
    layer.panel.hidden = name !== layerName;
    if (name !== layerName) layer.hide();
  }
  for (const row of byId('runs').children) if (row.role === 'radio') row.setAttribute('aria-checked', String(row.dataset.name === run.name));
  byId('legend-run').textContent = label(run.name);
  message(run.skipped ? `${label(run.name)} did not run: ${run.skipped}. π⁴'s cameras are unchanged.` : '');
  for (const id of ['before', 'amount']) byId(id).disabled = Boolean(run.skipped);
  app.state.step = Math.min(step, run.steps - 1);
  cancelAnimationFrame(app.refreshing);
  app.refreshing = 0;
  draw();
  return true;
}

// ---- address: a link opens the same view ----

function writeAddress() {
  const {state, run, path} = app;
  history.replaceState(null, '', `#${new URLSearchParams({scene: path, run: run.name, step: state.step, frame: state.frame})}`);
}

function readAddress() {
  const values = new URLSearchParams(location.hash.slice(1));
  const whole = key => /^\d+$/.test(values.get(key) ?? '') ? Number(values.get(key)) : undefined;
  return {scene: values.get('scene'), run: values.get('run'), step: whole('step'), frame: whole('frame')};
}

// ---- input ----

function stopPlaying() {
  app.state.playing = false;
  byId('play').setAttribute('aria-pressed', 'false');
  byId('play').setAttribute('aria-label', 'Play');
}
function togglePlaying() {
  if (app.state.playing) return stopPlaying();
  app.state.playing = true;
  byId('play').setAttribute('aria-pressed', 'true');
  byId('play').setAttribute('aria-label', 'Pause');
}

byId('play').onclick = togglePlaying;
byId('frame').oninput = () => { stopPlaying(); app.set({frame: Number(byId('frame').value)}); };
byId('before').onclick = () => app.set({before: !app.state.before});
byId('amount').oninput = () => app.set({exaggerate: 10 ** Number(byId('amount').value), before: false});
for (const id of ['size', 'fade', 'far', 'confidence', 'camera-size']) byId(id).oninput = () => app.refresh();
for (const id of ['mode', 'hide-moving', 'gt-align', 'show-pi4', 'show-gt', 'show-links']) byId(id).onchange = () => app.refresh();
byId('fit-cameras').onclick = fitCameras;
byId('fit-scene').onclick = fitScene;
byId('look-through').onclick = () => { if (app.state.follow) follower.stop(); app.set({follow: !app.state.follow}); };
byId('enlarge').onclick = () => {
  const large = byId('image-inset').classList.toggle('large');
  byId('enlarge').setAttribute('aria-pressed', String(large));
  byId('enlarge').textContent = large ? 'Shrink' : 'Enlarge';
  app.refresh();
};
byId('sequence').onchange = () => openScene(byId('sequence').value, {run: app.run?.name}).catch(console.error);
const stopFollowing = () => { if (app.state.follow) { follower.stop(); app.set({follow: false}); } };
renderer.domElement.addEventListener('pointerdown', event => {
  stopFollowing();
  controls.mouseButtons.LEFT = event.shiftKey || event.metaKey ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
}, true);
renderer.domElement.addEventListener('wheel', stopFollowing, {capture: true, passive: true});

window.addEventListener('keydown', event => {
  if (!app.run || event.ctrlKey || event.metaKey || event.altKey || document.activeElement?.tagName === 'SELECT') return;
  const typing = document.activeElement?.type === 'range';
  const {frame, step} = app.state, move = amount => { stopPlaying(); app.set({frame: Math.max(0, Math.min(app.scene.frames.length - 1, frame + amount))}); };
  const key = event.key.toLowerCase();
  if (key === ' ' && document.activeElement?.tagName !== 'BUTTON' && document.activeElement?.type !== 'checkbox') togglePlaying();
  else if (key === 'arrowleft' && !typing) move(-1);
  else if (key === 'arrowright' && !typing) move(1);
  else if (key === '[') app.set({step: Math.max(0, step - 1)});
  else if (key === ']') app.set({step: step + 1});
  else if (key === 'b' && !event.repeat && !app.run.skipped) { app.held = app.state.before; app.set({before: !app.held}); }
  else if (key === 'c') fitCameras();
  else if (key === 's') fitScene();
  else if (key === 'l') byId('look-through').click();
  else return;
  event.preventDefault();
});
const release = () => { if (app.held !== undefined) { app.set({before: app.held}); app.held = undefined; } };
window.addEventListener('keyup', event => { if (event.key.toLowerCase() === 'b') release(); });
window.addEventListener('blur', release);

new ResizeObserver(resize).observe(viewport);
resize();
requestAnimationFrame(animate);

async function start() {
  const scenes = await listScenes();
  if (!scenes.length) throw new Error('Nothing exported yet. Run scripts/python/export_viewer.py');
  byId('sequence').replaceChildren(...scenes.map(({path, sequence}) => new Option(sequence, path)));
  const wanted = readAddress();
  const path = scenes.some(scene => scene.path === wanted.scene) ? wanted.scene : scenes[0].path;
  byId('sequence').value = path;
  await openScene(path, wanted);
}
start().catch(error => { byId('loading').hidden = true; message(error.message, true); console.error(error); });

window.viewer = app; // for the browser console
