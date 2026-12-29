// The dense point cloud. Points are stored once, in camera coordinates; the shader moves every frame's points
// with that frame's camera. So switching runs or steps only uploads a few numbers per frame.
// Point drawing adapted from pi4's viewer (point-cloud.js).
import * as THREE from 'three';

const TEXELS = 5; // per frame: 4 matrix columns, then depth scale, depth shift, focal factor
const MODES = {current: 0, until: 1, all: 2};

export class Cloud extends THREE.Points {
  constructor(points, counts) {
    const total = points.position.length / 3;
    const geometry = new THREE.BufferGeometry();
    const add = (name, array, size, normalized = false) => geometry.setAttribute(name, new THREE.BufferAttribute(array, size, normalized));
    add('position', points.position, 3);
    add('color', points.color, 3, true);
    const frameId = new Float32Array(total);
    let start = 0;
    counts.forEach((count, frame) => { frameId.fill(frame, start, start + count); start += count; });
    add('frameId', frameId, 1);
    add('confidence', points.confidence ?? new Float32Array(total).fill(1), 1);
    add('moving', points.moving ?? new Uint8Array(total), 1);
    const frames = new THREE.DataTexture(new Float32Array(counts.length * TEXELS * 4), TEXELS, counts.length, THREE.RGBAFormat, THREE.FloatType);
    super(geometry, new THREE.ShaderMaterial({
      toneMapped: false,
      uniforms: {
        uFrames: {value: frames}, uFrame: {value: 0}, uMode: {value: 2}, uSize: {value: 2}, uFade: {value: 0},
        uFar: {value: 1e9}, uConfidence: {value: 0}, uHideMoving: {value: true},
      },
      vertexShader: `
        attribute vec3 color;
        attribute float frameId, confidence, moving;
        uniform highp sampler2D uFrames;
        uniform float uFrame, uSize, uFade, uFar, uConfidence;
        uniform int uMode;
        uniform bool uHideMoving;
        varying vec3 vColor;
        void main() {
          bool current = abs(frameId - uFrame) < .5;
          bool visible = uMode == 2 || current || (uMode == 1 && frameId < uFrame);
          if (position.z > uFar || confidence < uConfidence) visible = false;
          if (uHideMoving && moving > .5 && !current) visible = false;
          if (!visible) { gl_Position = vec4(2., 2., 2., 1.); gl_PointSize = 0.; return; }
          int row = int(frameId + .5);
          mat4 pose = mat4(texelFetch(uFrames, ivec2(0, row), 0), texelFetch(uFrames, ivec2(1, row), 0),
                           texelFetch(uFrames, ivec2(2, row), 0), texelFetch(uFrames, ivec2(3, row), 0));
          vec3 change = texelFetch(uFrames, ivec2(4, row), 0).xyz;
          // same as correct_points in src/pi4x/ba/problem.py
          float z = max(change.x * position.z + change.y, .1 * position.z);
          vec3 point = vec3(position.xy / position.z / change.z * z, z);
          vColor = mix(color, vec3(.965, .96, .98), uFade);
          gl_Position = projectionMatrix * modelViewMatrix * pose * vec4(point, 1.);
          gl_PointSize = uSize;
        }`,
      fragmentShader: `
        varying vec3 vColor;
        void main() {
          if (length(gl_PointCoord - .5) > .5) discard;
          gl_FragColor = vec4(vColor, 1.);
        }`,
    }));
    this.frustumCulled = false;
    this.frames = frames;
  }

  /** poses: [{position, quaternion}], correction: per frame [scale, shift, focal] */
  setPoses(poses, correction) {
    const data = this.frames.image.data, one = new THREE.Vector3(1, 1, 1), matrix = new THREE.Matrix4();
    poses.forEach((pose, frame) => {
      matrix.compose(pose.position, pose.quaternion, one).toArray(data, frame * TEXELS * 4);
      data.set(correction[frame], frame * TEXELS * 4 + 16);
    });
    this.frames.needsUpdate = true;
  }

  set({frame, mode, size, fade, far, confidence, hideMoving}) {
    const uniforms = this.material.uniforms;
    uniforms.uFrame.value = frame;
    uniforms.uMode.value = MODES[mode];
    uniforms.uSize.value = size;
    uniforms.uFade.value = fade;
    uniforms.uFar.value = far;
    uniforms.uConfidence.value = confidence;
    uniforms.uHideMoving.value = hideMoving;
  }

  dispose() {
    this.geometry.dispose();
    this.material.dispose();
    this.frames.dispose();
  }
}
