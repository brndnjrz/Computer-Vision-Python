// Load a VRM with the same three.js + three-vrm versions the app uses, without a browser,
// and report what the runtime sees: expressions (and whether each one moves the mesh),
// look-at ranges, extra meshes, and a short spring-bone (physics) simulation.
//
// Usage (from companion/frontend):
//   node scripts/check-vrm.mjs public/models/character.vrm [--json out.json]
//
// Textures are skipped (Node has no image decoder); geometry, expressions, look-at and
// spring bones do not need them.

import { readFile, writeFile } from 'node:fs/promises';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin } from '@pixiv/three-vrm';

const SIM_SECONDS = 3;
const SETTLE_SECONDS = 2;
const SIM_FPS = 60;
const SWAY_METRES = 0.15;
const SWAY_HZ = 1.2;

class SkipTexturesPlugin {
  constructor() {
    this.name = 'SKIP_TEXTURES';
  }
  loadTexture() {
    return Promise.resolve(new THREE.Texture());
  }
}

async function loadVrm(path) {
  const data = await readFile(path);
  const buffer = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
  const loader = new GLTFLoader();
  loader.register(() => new SkipTexturesPlugin());
  loader.register((parser) => new VRMLoaderPlugin(parser, { migrateV0Surprised: true }));
  const gltf = await new Promise((resolve, reject) => loader.parse(buffer, '', resolve, reject));
  if (!gltf.userData.vrm) throw new Error('File loaded but contains no VRM data');
  return gltf.userData.vrm;
}

function morphSnapshot(scene) {
  const values = [];
  scene.traverse((obj) => {
    if (obj.morphTargetInfluences) values.push(...obj.morphTargetInfluences);
  });
  return values;
}

function checkExpressions(vrm) {
  const manager = vrm.expressionManager;
  const results = [];
  for (const expression of manager.expressions) {
    manager.resetValues();
    manager.update();
    const before = morphSnapshot(vrm.scene);
    manager.setValue(expression.expressionName, 1);
    manager.update();
    const after = morphSnapshot(vrm.scene);
    const morphsMoved = after.filter((v, i) => Math.abs(v - before[i]) > 1e-6).length;
    results.push({
      name: expression.expressionName,
      binds: expression._binds?.length ?? 0,
      morphsMoved,
      materialBinds: (expression._binds ?? []).filter((b) => b.constructor.name.includes('Material')).length,
    });
  }
  manager.resetValues();
  manager.update();
  return results;
}

/** Face shapes that are switched on while every expression is off. These stay on forever in the app. */
function stuckMorphs(vrm) {
  const manager = vrm.expressionManager;
  manager?.resetValues();
  manager?.update();
  const stuck = [];
  vrm.scene.traverse((obj) => {
    if (!obj.morphTargetInfluences || !obj.morphTargetDictionary) return;
    for (const [name, index] of Object.entries(obj.morphTargetDictionary)) {
      const value = obj.morphTargetInfluences[index];
      if (Math.abs(value) > 1e-6) stuck.push(`${obj.name}:${name}=${value.toFixed(3)}`);
    }
  });
  return [...new Set(stuck)];
}

function checkLookAt(vrm) {
  const lookAt = vrm.lookAt;
  if (!lookAt) return null;
  const applier = lookAt.applier;
  const range = (map) => (map ? { inputMaxValue: map.inputMaxValue, outputScale: map.outputScale } : null);
  return {
    applier: applier?.constructor?.name,
    horizontalOuter: range(applier?.rangeMapHorizontalOuter),
    horizontalInner: range(applier?.rangeMapHorizontalInner),
    verticalUp: range(applier?.rangeMapVerticalUp),
    verticalDown: range(applier?.rangeMapVerticalDown),
  };
}

/** World position of the point a joint simulates: its child bone, or the virtual tail past a chain's end. */
function jointTip(joint) {
  return joint.bone.localToWorld(joint._initialLocalChildPosition.clone());
}

function simulateSprings(vrm) {
  const manager = vrm.springBoneManager;
  if (!manager || manager.joints.size === 0) return { joints: 0, colliders: 0 };
  const joints = [...manager.joints];
  const colliders = [...manager.colliders];
  const hips = vrm.humanoid.getNormalizedBoneNode('hips');
  const startX = hips.position.x;
  vrm.scene.updateMatrixWorld(true);
  manager.setInitState();

  const rest = joints.map((j) => jointTip(j));
  const maxMove = joints.map(() => 0);
  let finite = true;
  const dt = 1 / SIM_FPS;

  // Standing still first: how far each tip drifts from the authored pose under gravity alone.
  for (let frame = 0; frame < SETTLE_SECONDS * SIM_FPS; frame += 1) vrm.update(dt);
  const settle = joints.map((joint, i) => jointTip(joint).distanceTo(rest[i]));
  for (let frame = 0; frame < SIM_SECONDS * SIM_FPS; frame += 1) {
    const t = frame * dt;
    hips.position.x = startX + SWAY_METRES * Math.sin(2 * Math.PI * SWAY_HZ * t);
    vrm.update(dt);
    const hipsOffset = new THREE.Vector3(hips.position.x - startX, 0, 0);
    joints.forEach((joint, i) => {
      const p = jointTip(joint);
      if (!Number.isFinite(p.x + p.y + p.z)) finite = false;
      maxMove[i] = Math.max(maxMove[i], p.sub(hipsOffset).distanceTo(rest[i]));
    });
  }

  // Penetration check at the end: each joint's moving tip against the colliders its own spring uses.
  let worstPenetration = 0;
  let worstPair = null;
  for (const joint of joints) {
    const p = jointTip(joint);
    const groups = joint.colliderGroups ?? [];
    for (const group of groups) {
      for (const collider of group.colliders) {
        const shape = collider.shape;
        if (shape.type !== 'sphere') continue;
        const centre = shape.offset.clone().applyMatrix4(collider.matrixWorld);
        const depth = shape.radius + joint.settings.hitRadius - p.distanceTo(centre);
        if (depth > worstPenetration) {
          worstPenetration = depth;
          worstPair = `${joint.bone.name} in collider on ${collider.parent?.name ?? '?'}`;
        }
      }
    }
  }

  const byFamily = {};
  joints.forEach((joint, i) => {
    const family = joint.bone.name.replace(/^\+/, '').replace(/_.*/, '');
    byFamily[family] ??= { joints: 0, settleM: 0, maxMoveM: 0 };
    byFamily[family].joints += 1;
    byFamily[family].settleM = Math.max(byFamily[family].settleM, Number(settle[i].toFixed(3)));
    byFamily[family].maxMoveM = Math.max(byFamily[family].maxMoveM, Number(maxMove[i].toFixed(3)));
  });
  return {
    joints: joints.length,
    colliders: colliders.length,
    finite,
    worstPenetrationM: Number(worstPenetration.toFixed(4)),
    worstPair,
    byFamily,
  };
}

function listMeshes(vrm) {
  const names = new Set();
  vrm.scene.traverse((obj) => {
    if (obj.isMesh || obj.isSkinnedMesh) names.add(obj.parent?.isGroup ? obj.parent.name : obj.name);
  });
  return [...names].sort();
}

async function main() {
  const [path, flag, jsonOut] = process.argv.slice(2);
  if (!path) {
    console.error('Usage: node scripts/check-vrm.mjs <file.vrm> [--json out.json]');
    process.exit(2);
  }
  const vrm = await loadVrm(path);
  const report = {
    file: path.split('/').pop(),
    metaVersion: vrm.meta?.metaVersion,
    humanBones: Object.keys(vrm.humanoid.humanBones).length,
    meshes: listMeshes(vrm),
    expressions: checkExpressions(vrm),
    stuckMorphs: stuckMorphs(vrm),
    lookAt: checkLookAt(vrm),
    springs: simulateSprings(vrm),
  };
  if (flag === '--json' && jsonOut) await writeFile(jsonOut, JSON.stringify(report, null, 2));

  console.log(`${report.file}: VRM ${report.metaVersion}, ${report.humanBones} humanoid bones`);
  console.log(`Meshes: ${report.meshes.join(', ')}`);
  console.log('Expressions (name: morphs moved / material binds):');
  console.log(
    '  ' + report.expressions.map((e) => `${e.name}: ${e.morphsMoved}/${e.materialBinds}`).join(', '),
  );
  const dead = report.expressions.filter((e) => e.morphsMoved === 0 && e.materialBinds === 0).map((e) => e.name);
  console.log(`Expressions that do nothing: ${dead.length ? dead.join(', ') : 'none'}`);
  console.log(`Face shapes stuck on at rest: ${report.stuckMorphs.length ? report.stuckMorphs.join(', ') : 'none'}`);
  console.log(`Look-at: ${JSON.stringify(report.lookAt)}`);
  console.log(`Springs: ${JSON.stringify(report.springs)}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
