// Camera-to-world poses, and blending between pi4's pose and a run's pose.
import * as THREE from 'three';

/** Poses [T,4,4] (row-major, one step) -> [{position, quaternion}] */
export function readPoses(array, step = 0) {
  const frames = array.shape.at(-3);
  const matrix = new THREE.Matrix4();
  return Array.from({length: frames}, (_, frame) => {
    const start = (step * frames + frame) * 16;
    matrix.fromArray(array, start).transpose();
    return {
      position: new THREE.Vector3().setFromMatrixPosition(matrix),
      quaternion: new THREE.Quaternion().setFromRotationMatrix(matrix),
    };
  });
}

export function rotationBetween(from, to) {
  const turn = to.quaternion.clone().multiply(from.quaternion.clone().invert()).normalize();
  if (turn.w < 0) turn.set(-turn.x, -turn.y, -turn.z, -turn.w);
  const sine = Math.hypot(turn.x, turn.y, turn.z);
  const axis = sine > 1e-9 ? new THREE.Vector3(turn.x, turn.y, turn.z).divideScalar(sine) : new THREE.Vector3(1, 0, 0);
  return {axis, angle: 2 * Math.atan2(sine, turn.w)};
}

/** amount 0: from, 1: to, 10: the change ten times as large. */
export function blendPoses(from, to, amount) {
  if (amount === 1) return to;
  if (amount === 0) return from;
  return from.map((start, frame) => {
    const {axis, angle} = rotationBetween(start, to[frame]);
    return {
      position: start.position.clone().lerp(to[frame].position, amount),
      quaternion: new THREE.Quaternion().setFromAxisAngle(axis, angle * amount).multiply(start.quaternion),
    };
  });
}
