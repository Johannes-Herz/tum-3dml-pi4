// Lines with a width in pixels (WebGL's own lines are always 1 px), and the cameras drawn with them.
import * as THREE from 'three';

export class ThickLines extends THREE.Mesh {
  constructor(width, order = 1) {
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.setAttribute('position', new THREE.Float32BufferAttribute([0, -1, 0, 1, -1, 0, 1, 1, 0, 0, 1, 0], 3));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.instanceCount = 0;
    super(geometry, new THREE.ShaderMaterial({
      transparent: true, depthTest: false, depthWrite: false, toneMapped: false, side: THREE.DoubleSide,
      uniforms: {uWidth: {value: width}, uResolution: {value: new THREE.Vector2(1, 1)}},
      vertexShader: `
        attribute vec3 start, end;
        attribute vec4 lineColor;
        uniform float uWidth;
        uniform vec2 uResolution;
        varying vec4 vColor;
        void main() {
          vec4 a = projectionMatrix * modelViewMatrix * vec4(start, 1.);
          vec4 b = projectionMatrix * modelViewMatrix * vec4(end, 1.);
          const float NEAR = 1e-4;
          vColor = lineColor;
          if (a.w < NEAR && b.w < NEAR) { gl_Position = vec4(2., 2., 2., 1.); return; }
          if (a.w < NEAR) a = mix(a, b, (NEAR - a.w) / (b.w - a.w));
          if (b.w < NEAR) b = mix(b, a, (NEAR - b.w) / (a.w - b.w));
          vec2 along = (b.xy / b.w - a.xy / a.w) * uResolution;
          along = length(along) > 1e-6 ? normalize(along) : vec2(1., 0.);
          vec4 point = mix(a, b, position.x);
          vec2 offset = vec2(-along.y, along.x) * position.y + along * (position.x * 2. - 1.) * .5;
          point.xy += offset * uWidth / uResolution * point.w;
          gl_Position = point;
        }`,
      fragmentShader: 'varying vec4 vColor; void main() { gl_FragColor = vColor; }',
    }));
    this.frustumCulled = false;
    this.renderOrder = order;
    this.onBeforeRender = renderer => renderer.getDrawingBufferSize(this.material.uniforms.uResolution.value);
  }

  /** segments: [[start Vector3, end Vector3, [r, g, b, a]]] */
  setSegments(segments) {
    const start = new Float32Array(segments.length * 3), end = start.slice(), color = new Float32Array(segments.length * 4);
    segments.forEach(([from, to, rgba], index) => {
      from.toArray(start, index * 3);
      to.toArray(end, index * 3);
      color.set(rgba, index * 4);
    });
    this.geometry.dispose(); // the number of segments may have changed
    this.geometry.setAttribute('start', new THREE.InstancedBufferAttribute(start, 3));
    this.geometry.setAttribute('end', new THREE.InstancedBufferAttribute(end, 3));
    this.geometry.setAttribute('lineColor', new THREE.InstancedBufferAttribute(color, 4));
    this.geometry.instanceCount = segments.length;
  }

  dispose() { this.geometry.dispose(); this.material.dispose(); }
}

const rgba = (hex, alpha) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).concat(alpha);

/** One camera path with some of its cameras. */
export class CameraPath extends THREE.Group {
  constructor(color, order) {
    super();
    this.color = color;
    this.path = new ThickLines(3, order);
    this.cameras = new ThickLines(1.5, order);
    this.currentCamera = new ThickLines(3, order + 4);
    this.add(this.path, this.cameras, this.currentCamera);
  }

  /** corners: image corners in camera coordinates at depth 1 */
  update(poses, frame, corners, size) {
    const strong = rgba(this.color, 1), faint = rgba(this.color, .38);
    this.path.setSegments(poses.slice(1).map((pose, index) => [poses[index].position, pose.position, strong]));
    const every = Math.max(1, Math.round(poses.length / 8));
    const outline = (pose, color) => {
      const points = corners.map(corner => corner.clone().multiplyScalar(size).applyQuaternion(pose.quaternion).add(pose.position));
      return points.flatMap((point, index) => [[pose.position, point, color], [point, points[(index + 1) % 4], color]]);
    };
    this.cameras.setSegments(poses.flatMap((pose, index) => index % every || index === frame ? [] : outline(pose, faint)));
    this.currentCamera.setSegments(outline(poses[frame], strong));
  }

  dispose() { this.children.forEach(child => child.dispose()); }
}

export function connectionSegments(from, to, frame) {
  return from.map((pose, index) => [pose.position, to[index].position, index === frame ? [.19, .19, .24, .9] : [.19, .19, .24, .28]]);
}
