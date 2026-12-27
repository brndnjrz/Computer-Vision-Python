import { describe, expect, it } from 'vitest';

import type { VRM } from '@pixiv/three-vrm';
import * as THREE from 'three';

import type { FaceState } from '../vision/types';
import { Animator, targetPose } from './Animator';
import { CUE_RESPONSES, cueExpressionNames, cueFrame, cueLength, faceAttention, mirrorFace, mirrorHead, tiltEcho } from './cues';
import { RESTING_FACE } from './liveliness';

const CENTER = { x: 0, y: 0 };

function face(overrides: Partial<FaceState> = {}): FaceState {
  return {
    detected: true,
    facing: true,
    calibrated: true,
    yaw: 0,
    pitch: 0,
    roll: 0,
    smile: 0,
    brows: 0,
    distance: 1,
    position: { x: 0.5, y: 0.45 },
    expressions: {},
    ...overrides,
  };
}

describe('cueFrame', () => {
  it('fades in, holds and fades out, then is gone', () => {
    const smile = CUE_RESPONSES.smile!;
    const cue = { name: 'smile' as const, startedAt: 10 };
    expect(cueFrame(10, cue)!.weight).toBe(0);
    expect(cueFrame(10 + smile.attack / 2, cue)!.weight).toBeCloseTo(0.5, 1);
    expect(cueFrame(10 + smile.attack + 0.1, cue)!.weight).toBe(1);
    expect(cueFrame(10 + cueLength(smile) - 0.05, cue)!.weight).toBeLessThan(0.05);
    expect(cueFrame(10 + cueLength(smile), cue)).toBeNull();
  });

  it('has nothing for cues she does not answer with her face', () => {
    expect(cueFrame(0, { name: 'arms_crossed', startedAt: 0 })).toBeNull();
    expect(cueFrame(0, { name: 'left', startedAt: 0 })).toBeNull();
    expect(cueFrame(0, null)).toBeNull();
  });

  it('nods back twice, the second nod smaller', () => {
    const nod = CUE_RESPONSES.nod!;
    const first = nod.body!(0.19).head![0];
    const second = nod.body!(0.38 + 0.19).head![0];
    expect(first).toBeGreaterThan(0.05);
    expect(second).toBeGreaterThan(0);
    expect(second).toBeLessThan(first);
  });

  it('lists every expression the responses use', () => {
    expect(cueExpressionNames()).toEqual(expect.arrayContaining(['happy', 'Curious', 'Listening']));
  });
});

describe('targetPose with cues', () => {
  it('smiles back over her resting face', () => {
    const cue = cueFrame(1, { name: 'smile', startedAt: 0 });
    const pose = targetPose(1, null, CENTER, { cue });
    expect(pose.expressions.happy).toBeCloseTo(0.7, 2);
    expect(pose.expressions.Amused ?? 0).toBeLessThan(RESTING_FACE.Amused!);
  });

  it('keeps her own emotion half visible while she talks', () => {
    const cue = cueFrame(1, { name: 'smile', startedAt: 0 });
    const pose = targetPose(1, null, CENTER, { cue, line: { emotion: 'Concerned', t: 1, duration: 3 } });
    expect(pose.expressions.Concerned).toBeGreaterThan(0.3);
    expect(pose.expressions.happy).toBeCloseTo(0.35, 2);
  });

  it('echoes a head tilt', () => {
    const level = targetPose(1, null, CENTER).bones.head![2];
    const tilted = targetPose(1, null, CENTER, { tilt: -0.1 }).bones.head![2];
    expect(tilted - level).toBeCloseTo(-0.1, 5);
  });

  it('in mirror mode takes your face and head instead of hers', () => {
    const you = face({ yaw: 20, expressions: { mouthSmileLeft: 0.8, mouthSmileRight: 0.8, jawOpen: 0.5 } });
    const pose = targetPose(1, null, { x: 0.8, y: 0 }, { mirror: you });
    expect(pose.expressions.happy).toBeGreaterThan(0.9);
    expect(pose.expressions.aa).toBeCloseTo(0.6, 2);
    expect(pose.expressions.Amused).toBeUndefined();
    expect(pose.bones.head).toEqual(mirrorHead(you).head);
  });
});

describe('following your face', () => {
  it('looks straight ahead when you are in the usual spot', () => {
    expect(faceAttention({ x: 0.5, y: 0.45 })).toEqual({ x: 0, y: 0 });
  });

  it('looks toward you when you sit to one side', () => {
    const a = faceAttention({ x: 0.8, y: 0.3 });
    expect(a.x).toBeGreaterThan(0.3);
    expect(a.y).toBeGreaterThan(0.1);
  });

  it('echoes only a clear tilt, mirrored, and only a little', () => {
    expect(tiltEcho(3)).toBe(0);
    expect(tiltEcho(15)).toBeLessThan(0); // you tilt toward screen-right: so does she (her left)
    expect(tiltEcho(-15)).toBeGreaterThan(0);
    expect(Math.abs(tiltEcho(60))).toBeLessThanOrEqual(0.12);
  });
});

describe('mirror mode', () => {
  it('turns, looks and tilts the same way as you, like a mirror', () => {
    const head = (f: FaceState) => mirrorHead(f).head!;
    expect(head(face({ yaw: 20 }))[1]).toBeGreaterThan(0); // toward screen-right
    expect(head(face({ pitch: 15 }))[0]).toBeLessThan(0); // chin up
    expect(head(face({ roll: 15 }))[2]).toBeLessThan(0); // toward screen-right
  });

  it('closes the eye on the same side of the screen', () => {
    const out = mirrorFace(face({ expressions: { eyeBlinkLeft: 0.9, eyeBlinkRight: 0.05 } }));
    expect(out.blinkLeft).toBeGreaterThan(0.9);
    expect(out.blinkRight).toBeGreaterThan(0);
    expect(out.happy).toBeUndefined();
  });
});

function fakeVrm(): VRM {
  const nodes = new Map<string, THREE.Object3D>();
  return {
    meta: { metaVersion: '1' },
    lookAt: null,
    expressionManager: undefined,
    humanoid: {
      getNormalizedBoneNode: (name: string) => {
        if (!nodes.has(name)) nodes.set(name, new THREE.Object3D());
        return nodes.get(name)!;
      },
    },
  } as unknown as VRM;
}

function run(animator: Animator, seconds: number): void {
  for (let t = 0; t < seconds; t += 1 / 60) animator.update(1 / 60);
}

function head(vrm: VRM): THREE.Euler {
  return vrm.humanoid.getNormalizedBoneNode('head')!.rotation;
}

describe('Animator and your face', () => {
  it('nods back when you nod', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    run(animator, 1);
    const before = head(vrm).x;
    animator.notice('nod');
    run(animator, 0.25);
    expect(head(vrm).x - before).toBeGreaterThan(0.03);
  });

  it('tilts her head with yours', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    run(animator, 1);
    const level = head(vrm).z;
    animator.setFace(face({ roll: 20 }));
    run(animator, 1);
    expect(head(vrm).z - level).toBeLessThan(-0.05);
  });

  it('ignores a face that is not detected, and stops mirroring without one', () => {
    const vrm = fakeVrm();
    const animator = new Animator(vrm, new THREE.PerspectiveCamera(), () => 0.5);
    animator.setMirror(true);
    animator.setFace(face({ yaw: 30 }));
    run(animator, 1);
    expect(head(vrm).y).toBeGreaterThan(0.2);
    animator.setFace(face({ detected: false, yaw: 30 }));
    run(animator, 1.5);
    expect(Math.abs(head(vrm).y)).toBeLessThan(0.15);
  });
});
