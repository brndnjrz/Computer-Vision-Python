import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import * as THREE from 'three';

export type Framing = 'face' | 'upper' | 'full';

export const FRAMING_LABELS: Record<Framing, string> = {
  face: 'Face',
  upper: 'Upper body',
  full: 'Full body',
};

/** Heights (world Y, metres) of key bones, measured from the loaded model. */
export interface BodyHeights {
  head: number;
  chest: number;
  hips: number;
  feet: number;
}

export interface FramingBox {
  centerY: number;
  height: number;
  width: number;
}

/**
 * The region of the body to keep in view for each framing mode.
 * Widths leave room for raised arms, so reactions never wave off-screen.
 */
export function framingBox(body: BodyHeights, mode: Framing): FramingBox {
  const tall = Math.max(0.5, body.head - body.feet);
  // The head bone sits at the base of the skull. Anime heads and hair go well above it.
  const top = body.head + tall * 0.16;
  const bottom = {
    face: body.chest - tall * 0.02,
    upper: body.hips - tall * 0.1,
    full: body.feet - tall * 0.03,
  }[mode];
  const height = top - bottom;
  const width = { face: height * 1.1, upper: tall * 0.6, full: tall * 0.55 }[mode];
  return { centerY: (top + bottom) / 2, height, width };
}

/** Camera distance that fits the box in view for a vertical field of view (degrees) and aspect ratio. */
export function fitDistance(box: FramingBox, fovDegrees: number, aspect: number): number {
  const tanHalf = Math.tan(THREE.MathUtils.degToRad(fovDegrees) / 2);
  const forHeight = box.height / 2 / tanHalf;
  const forWidth = box.width / 2 / (tanHalf * aspect);
  return Math.max(forHeight, forWidth) * 1.05;
}

function boneWorld(vrm: VRM, name: VRMHumanBoneName): THREE.Vector3 | null {
  const node = vrm.humanoid.getRawBoneNode(name);
  return node ? node.getWorldPosition(new THREE.Vector3()) : null;
}

/** Measures the model's skeleton so framing adapts to tall, short, or chibi models. */
export function measureBody(vrm: VRM): { heights: BodyHeights; center: THREE.Vector3 } {
  vrm.scene.updateMatrixWorld(true);
  const hips = boneWorld(vrm, 'hips') ?? new THREE.Vector3(0, 0.9, 0);
  const head = boneWorld(vrm, 'head') ?? new THREE.Vector3(0, hips.y * 1.6, 0);
  const chest = boneWorld(vrm, 'upperChest') ?? boneWorld(vrm, 'chest') ?? boneWorld(vrm, 'spine') ?? hips;
  const feet = [boneWorld(vrm, 'leftFoot'), boneWorld(vrm, 'rightFoot')]
    .filter((v): v is THREE.Vector3 => v !== null)
    .map((v) => v.y);
  return {
    heights: { head: head.y, chest: chest.y, hips: hips.y, feet: feet.length ? Math.min(...feet) : 0 },
    center: new THREE.Vector3(hips.x, 0, hips.z),
  };
}
