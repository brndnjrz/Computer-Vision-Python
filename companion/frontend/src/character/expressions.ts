import { type VRM, VRMExpression, VRMExpressionMorphTargetBind } from '@pixiv/three-vrm';
import * as THREE from 'three';

import type { ExpressionPose } from './pose';

/** The emotion presets the reactions use. Mouth shapes (aa, oh...) and blinks are left alone. */
const EMOTIONS = ['happy', 'sad', 'angry', 'surprised', 'relaxed'] as const;

/**
 * Face shape (morph target) names that probably belong to each emotion. Used to repair models whose
 * emotion presets exist but are not connected to anything, which is common in converted models.
 */
const EMOTION_KEYWORDS: Record<(typeof EMOTIONS)[number], RegExp> = {
  happy: /happy|smile|joy|笑|にこ/i,
  sad: /sad|sorrow|cry|悲|困/i,
  angry: /angry|anger|mad|怒/i,
  surprised: /surprise|shock|驚|びっくり/i,
  relaxed: /relax|calm|fun|なごみ/i,
};

/** Face shapes reserved for lip-sync and blinking. Never borrowed for emotions. */
const RESERVED_SHAPE = /^vrc\.|^blink[_ ]?(l|r|left|right)?$|^(a|i|u|e|o)$/i;

/**
 * Stand-ins for expressions a model can't do. Weights are multiplied by the requested weight.
 * For example, without "surprised" she makes an "O" mouth instead.
 */
const FALLBACKS: Record<string, ExpressionPose> = {
  surprised: { oh: 0.7 },
  relaxed: { happy: 0.6 },
  blinkLeft: { blink: 0.6 },
  blinkRight: { blink: 0.6 },
  // Custom expressions from the restyled model. Other models fall back to the standard presets.
  Confident: { happy: 0.5 },
  Curious: { surprised: 0.4, ou: 0.15 },
  Thinking: { ou: 0.3 },
  Listening: { relaxed: 0.4 },
  Amused: { happy: 0.6 },
  Concerned: { sad: 0.6 },
  Excited: { happy: 1, aa: 0.3 },
  Focused: { angry: 0.25 },
  Embarrassed: { happy: 0.4 },
  Playful: { happy: 0.5, blinkLeft: 1 },
};

/** Mouth shapes, blinks and gaze. Everything else is treated as an emotion. */
const NOT_EMOTION = /^(neutral|aa|ih|ou|ee|oh|blink|blinkLeft|blinkRight|lookUp|lookDown|lookLeft|lookRight)$/;

export interface ExpressionInfo {
  name: string;
  /** True when the expression actually moves the face. */
  working: boolean;
  /** Face shapes we connected automatically because the model left this expression empty. */
  autoBound: string[];
}

export interface ModelInfo {
  vrmVersion: '0' | '1';
  expressions: ExpressionInfo[];
  /** Expressions the reactions want but the model lacks, and what is used instead. */
  substitutes: { wanted: string; using: string[] }[];
}

function hasBinds(expression: VRMExpression): boolean {
  return expression.binds.length > 0;
}

/** Every mesh in the model that has a face shape with this name, with that shape's index. */
function findMorphTargets(vrm: VRM): Map<string, { mesh: THREE.Mesh; index: number }[]> {
  const targets = new Map<string, { mesh: THREE.Mesh; index: number }[]>();
  vrm.scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh || !mesh.morphTargetDictionary) return;
    for (const [name, index] of Object.entries(mesh.morphTargetDictionary)) {
      const list = targets.get(name) ?? [];
      list.push({ mesh, index });
      targets.set(name, list);
    }
  });
  return targets;
}

/**
 * Connects empty emotion presets to face shapes whose names match (for example, "Blink Happy" -> happy).
 * Only touches presets that do nothing at all, so a properly set-up model is never changed.
 * Returns the face shape names bound to each repaired preset.
 */
export function repairEmptyEmotions(vrm: VRM): Map<string, string[]> {
  const repaired = new Map<string, string[]>();
  const manager = vrm.expressionManager;
  if (!manager) return repaired;

  const shapes = findMorphTargets(vrm);
  const used = new Set<string>();
  for (const emotion of EMOTIONS) {
    let expression = manager.getExpression(emotion);
    if (expression && hasBinds(expression)) continue;

    const matches = [...shapes.keys()].filter(
      (name) => !RESERVED_SHAPE.test(name) && !used.has(name) && EMOTION_KEYWORDS[emotion].test(name),
    );
    if (matches.length === 0) continue;

    if (!expression) {
      expression = new VRMExpression(emotion);
      manager.registerExpression(expression);
      vrm.scene.add(expression);
    }
    for (const name of matches) {
      for (const { mesh, index } of shapes.get(name) ?? []) {
        expression.addBind(new VRMExpressionMorphTargetBind({ primitives: [mesh], index, weight: 1 }));
      }
      used.add(name);
    }
    repaired.set(emotion, matches);
  }
  return repaired;
}

/**
 * Makes the automatic blink give way to emotions, in proportion to their strength.
 * Many emotions already narrow or close the eyes (smiles, winks, squints); adding a full blink on
 * top pushes the eyelids past closed. VRM 0.x files cannot say this themselves, so it is set here.
 * Returns the names of the expressions changed.
 */
export function blendBlinkWithEmotions(vrm: VRM): string[] {
  const changed: string[] = [];
  for (const expression of vrm.expressionManager?.expressions ?? []) {
    if (NOT_EMOTION.test(expression.expressionName) || expression.overrideBlink !== 'none') continue;
    expression.overrideBlink = 'blend';
    changed.push(expression.expressionName);
  }
  return changed;
}

/** Names of expressions that actually move the face. */
/** Her five mouth shapes, in the order the backend sends them. */
export const VISEME_NAMES = ['aa', 'ih', 'ou', 'ee', 'oh'] as const;
export type Viseme = (typeof VISEME_NAMES)[number];
/** How far each mouth shape is formed right now, 0 to 1. */
export type MouthShape = Record<Viseme, number>;
export const CLOSED_MOUTH: MouthShape = { aa: 0, ih: 0, ou: 0, ee: 0, oh: 0 };
/** The version of an emotion used while she talks: the same face, but the mouth left to lip-sync. */
export const SPEAKING_SUFFIX = '__speaking';

/**
 * Some emotions move the mouth themselves (this model's Excited holds it 30% open, Thinking purses
 * it). While she talks that fights the lip-sync: the mouth can't close between words and is pulled
 * toward the wrong shape. So for each such emotion, register a speaking copy without the mouth parts.
 * Returns the emotions that got one.
 */
export function addSpeakingFaces(vrm: VRM): string[] {
  const manager = vrm.expressionManager;
  if (!manager) return [];
  const key = (mesh: THREE.Object3D, index: number) => `${mesh.uuid}:${index}`;
  const mouth = new Set<string>();
  for (const name of VISEME_NAMES) {
    for (const bind of manager.getExpression(name)?.binds ?? []) {
      if (bind instanceof VRMExpressionMorphTargetBind) bind.primitives.forEach((p) => mouth.add(key(p, bind.index)));
    }
  }
  const movesMouth = (bind: unknown) =>
    bind instanceof VRMExpressionMorphTargetBind && bind.primitives.some((p) => mouth.has(key(p, bind.index)));

  const added: string[] = [];
  for (const expression of [...manager.expressions]) {
    const name = expression.expressionName;
    if (NOT_EMOTION.test(name) || name.endsWith(SPEAKING_SUFFIX) || !expression.binds.some(movesMouth)) continue;
    const speaking = new VRMExpression(name + SPEAKING_SUFFIX);
    speaking.isBinary = expression.isBinary;
    speaking.overrideBlink = expression.overrideBlink;
    speaking.overrideLookAt = expression.overrideLookAt;
    speaking.overrideMouth = expression.overrideMouth;
    for (const bind of expression.binds) if (!movesMouth(bind)) speaking.addBind(bind);
    manager.registerExpression(speaking);
    added.push(name);
  }
  return added;
}

export function workingExpressions(vrm: VRM): Set<string> {
  const names = new Set<string>();
  for (const expression of vrm.expressionManager?.expressions ?? []) {
    if (hasBinds(expression)) names.add(expression.expressionName);
  }
  return names;
}

/**
 * Rewrites a wanted set of expressions into ones this model can do, using FALLBACKS for missing ones.
 * Pure function, so it is easy to test.
 */
export function resolveExpressions(wanted: ExpressionPose, working: ReadonlySet<string>): ExpressionPose {
  const result: ExpressionPose = {};
  const add = (name: string, weight: number) => {
    result[name] = Math.max(result[name] ?? 0, Math.min(1, weight));
  };
  for (const [name, weight] of Object.entries(wanted)) {
    if (working.has(name)) {
      add(name, weight);
      continue;
    }
    for (const [substitute, factor] of Object.entries(FALLBACKS[name] ?? {})) {
      if (working.has(substitute)) add(substitute, weight * factor);
    }
  }
  return result;
}

/** Which wanted expressions are missing and what (if anything) stands in for them. */
export function describeSubstitutes(wanted: Iterable<string>, working: ReadonlySet<string>): ModelInfo['substitutes'] {
  const out: ModelInfo['substitutes'] = [];
  for (const name of new Set(wanted)) {
    if (working.has(name)) continue;
    const using = Object.keys(FALLBACKS[name] ?? {}).filter((s) => working.has(s));
    out.push({ wanted: name, using });
  }
  return out;
}

export function describeModel(vrm: VRM, repaired: Map<string, string[]>, wanted: Iterable<string>): ModelInfo {
  const working = workingExpressions(vrm);
  const expressions = (vrm.expressionManager?.expressions ?? []).map((expression) => ({
    name: expression.expressionName,
    working: working.has(expression.expressionName),
    autoBound: repaired.get(expression.expressionName) ?? [],
  }));
  return {
    vrmVersion: vrm.meta?.metaVersion === '0' ? '0' : '1',
    expressions,
    substitutes: describeSubstitutes(wanted, working),
  };
}

