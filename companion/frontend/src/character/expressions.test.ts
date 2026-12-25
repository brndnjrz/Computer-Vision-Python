import { type VRM, VRMExpression, VRMExpressionManager, VRMExpressionMorphTargetBind } from '@pixiv/three-vrm';
import * as THREE from 'three';
import { describe, expect, it } from 'vitest';

import {
  addSpeakingFaces,
  blendBlinkWithEmotions,
  describeModel,
  repairEmptyEmotions,
  resolveExpressions,
  SPEAKING_SUFFIX,
  workingExpressions,
} from './expressions';

/** A stand-in VRM with the same face shapes as the user's model: visemes, blinks, and "Blink Happy". */
function fakeVrm(options: { happyAlreadyBound?: boolean } = {}): { vrm: VRM; manager: VRMExpressionManager } {
  const mesh = new THREE.Mesh();
  mesh.morphTargetDictionary = { 'Blink Happy': 0, 'vrc.v_aa': 1, 'vrc.blink_left': 2 };
  mesh.morphTargetInfluences = [0, 0, 0];
  const scene = new THREE.Group();
  scene.add(mesh);

  const manager = new VRMExpressionManager();
  const happy = new VRMExpression('happy');
  if (options.happyAlreadyBound) {
    happy.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index: 1, weight: 1 }));
  }
  const aa = new VRMExpression('aa');
  aa.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index: 1, weight: 1 }));
  const sad = new VRMExpression('sad'); // empty, and no matching face shape exists
  [happy, aa, sad].forEach((e) => manager.registerExpression(e));

  const vrm = { scene, expressionManager: manager, meta: { metaVersion: '0' } } as unknown as VRM;
  return { vrm, manager };
}

describe('repairEmptyEmotions', () => {
  it('connects an empty "happy" to a face shape named like it', () => {
    const { vrm, manager } = fakeVrm();
    const repaired = repairEmptyEmotions(vrm);
    expect(repaired.get('happy')).toEqual(['Blink Happy']);
    expect(manager.getExpression('happy')!.binds).toHaveLength(1);
  });

  it('never borrows lip-sync or blink shapes, and leaves unmatched emotions empty', () => {
    const { vrm } = fakeVrm();
    const repaired = repairEmptyEmotions(vrm);
    expect([...repaired.values()].flat()).not.toContain('vrc.v_aa');
    expect(repaired.has('sad')).toBe(false);
  });

  it('leaves a model that is already set up alone', () => {
    const { vrm, manager } = fakeVrm({ happyAlreadyBound: true });
    expect(repairEmptyEmotions(vrm).size).toBe(0);
    expect(manager.getExpression('happy')!.binds).toHaveLength(1);
  });
});

describe('resolveExpressions', () => {
  const working = new Set(['happy', 'aa', 'oh', 'blink']);

  it('passes through expressions the model can do', () => {
    expect(resolveExpressions({ happy: 0.8, aa: 0.3 }, working)).toEqual({ happy: 0.8, aa: 0.3 });
  });

  it('substitutes an O mouth for a missing "surprised"', () => {
    expect(resolveExpressions({ surprised: 1 }, working)).toEqual({ oh: 0.7 });
  });

  it('keeps the strongest value when a substitute overlaps a direct request', () => {
    expect(resolveExpressions({ surprised: 1, oh: 0.9 }, working)).toEqual({ oh: 0.9 });
  });

  it('drops expressions with no substitute', () => {
    expect(resolveExpressions({ angry: 1 }, working)).toEqual({});
  });
});

describe('describeModel', () => {
  it('reports working, empty, auto-connected and substituted expressions', () => {
    const { vrm } = fakeVrm();
    const repaired = repairEmptyEmotions(vrm);
    const info = describeModel(vrm, repaired, ['happy', 'surprised', 'sad']);

    expect(workingExpressions(vrm)).toEqual(new Set(['happy', 'aa']));
    expect(info.vrmVersion).toBe('0');
    expect(info.expressions).toContainEqual({ name: 'happy', working: true, autoBound: ['Blink Happy'] });
    expect(info.expressions).toContainEqual({ name: 'sad', working: false, autoBound: [] });
    expect(info.substitutes).toEqual([
      { wanted: 'surprised', using: [] },
      { wanted: 'sad', using: [] },
    ]);
  });
});

describe('custom expressions', () => {
  it('falls back to standard presets on models without the custom expression', () => {
    expect(resolveExpressions({ Playful: 1 }, new Set(['happy', 'blinkLeft']))).toEqual({ happy: 0.5, blinkLeft: 1 });
  });

  it('uses the custom expression directly when the model has it', () => {
    expect(resolveExpressions({ Playful: 1 }, new Set(['Playful', 'happy']))).toEqual({ Playful: 1 });
  });
});

describe('blendBlinkWithEmotions', () => {
  it('makes blinking give way to emotions but not to mouth shapes', () => {
    const { vrm, manager } = fakeVrm();
    const changed = blendBlinkWithEmotions(vrm);
    expect(changed).toEqual(['happy', 'sad']);
    expect(manager.getExpression('happy')!.overrideBlink).toBe('blend');
    expect(manager.getExpression('aa')!.overrideBlink).toBe('none');
  });

  it('keeps a setting the model already chose', () => {
    const { vrm, manager } = fakeVrm();
    manager.getExpression('happy')!.overrideBlink = 'block';
    blendBlinkWithEmotions(vrm);
    expect(manager.getExpression('happy')!.overrideBlink).toBe('block');
  });
});

describe('addSpeakingFaces', () => {
  /** Like her model's Excited: a smile plus the mouth held part open. */
  function excitedVrm() {
    const mesh = new THREE.Mesh();
    mesh.morphTargetDictionary = { Smile: 0, 'vrc.v_aa': 1 };
    mesh.morphTargetInfluences = [0, 0];
    const manager = new VRMExpressionManager();
    const aa = new VRMExpression('aa');
    aa.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index: 1, weight: 1 }));
    const excited = new VRMExpression('Excited');
    excited.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index: 0, weight: 1 }));
    excited.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index: 1, weight: 0.3 }));
    const amused = new VRMExpression('Amused'); // smile only: needs no speaking copy
    amused.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index: 0, weight: 0.6 }));
    [aa, excited, amused].forEach((e) => manager.registerExpression(e));
    const vrm = { scene: new THREE.Group(), expressionManager: manager, meta: { metaVersion: '0' } } as unknown as VRM;
    return { vrm, manager, mesh };
  }

  it('gives emotions that move the mouth a copy without the mouth part', () => {
    const { vrm, manager } = excitedVrm();
    expect(addSpeakingFaces(vrm)).toEqual(['Excited']);
    const speaking = manager.getExpression('Excited' + SPEAKING_SUFFIX)!;
    expect(speaking.binds).toHaveLength(1);
    expect((speaking.binds[0] as VRMExpressionMorphTargetBind).index).toBe(0); // the smile stays
    expect(manager.getExpression('Amused' + SPEAKING_SUFFIX)).toBeNull();
    expect(workingExpressions(vrm).has('Excited' + SPEAKING_SUFFIX)).toBe(true);
  });

  it('the speaking copy smiles but leaves the mouth to lip-sync', () => {
    const { vrm, manager, mesh } = excitedVrm();
    addSpeakingFaces(vrm);
    manager.setValue('Excited' + SPEAKING_SUFFIX, 1);
    manager.update();
    expect(mesh.morphTargetInfluences).toEqual([1, 0]);
  });
});
