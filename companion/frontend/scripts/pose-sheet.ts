// Renders the real Animator at fixed moments into a PNG contact sheet, without a browser, so poses
// can be reviewed for arm placement and clipping. A small software renderer draws flat-shaded
// geometry (no textures), which is enough to judge silhouettes.
//
// Usage (from companion/frontend):
//   npx vite-node scripts/pose-sheet.ts -- out.png [gesture] [--times 0,0.5,1] [--warm 2]
//       [--view upper|full|face] [--yaw 0] [--cell 360] [--release 1.5] [--try pose.json]
//       [--focus rightHand --dist 0.35]
//
// gesture: a reaction name (wave, peace...), "thinking" (her reply is being written) or "idle". --release: for open_palm, seconds after the
// trigger when your hand goes away (without it, the hand stays up the whole time).
// --try: a JSON file of bone rotations ({"leftUpperArm": [0, 0, -1.3], ...}, same conventions as
// pose.ts) that replace the Animator's for those bones, to try numbers before putting them in code.

import { readFile, writeFile } from 'node:fs/promises';
import { deflateSync } from 'node:zlib';

import { type VRM, type VRMHumanBoneName, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import { Animator } from '../src/character/Animator';
import { addSpeakingFaces, blendBlinkWithEmotions, repairEmptyEmotions } from '../src/character/expressions';
import { type Framing, fitDistance, framingBox, measureBody } from '../src/character/framing';
import type { GestureName } from '../src/vision/types';

const STEP = 1 / 60;
const FOV = 30;
const BACKGROUND = [23, 23, 37];
const LIGHT = new THREE.Vector3(0.6, 1, 1).normalize();

class SkipTexturesPlugin {
  readonly name = 'SKIP_TEXTURES';
  loadTexture(): Promise<THREE.Texture> {
    return Promise.resolve(new THREE.Texture());
  }
}

function seeded(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function loadVrm(path: string): Promise<VRM> {
  const data = await readFile(path);
  const buffer = data.buffer.slice(data.byteOffset, data.byteOffset + data.byteLength);
  const loader = new GLTFLoader();
  loader.register(() => new SkipTexturesPlugin() as never);
  loader.register((parser) => new VRMLoaderPlugin(parser, { migrateV0Surprised: true }));
  const gltf = await new Promise<{ userData: { vrm?: VRM } }>((resolve, reject) =>
    loader.parse(buffer, '', resolve as never, reject),
  );
  const vrm = gltf.userData.vrm!;
  VRMUtils.rotateVRM0(vrm);
  repairEmptyEmotions(vrm);
  blendBlinkWithEmotions(vrm);
  addSpeakingFaces(vrm);
  return vrm;
}

interface Part {
  mesh: THREE.Mesh;
  /** [start, count, rgb] ranges of the index buffer with their colour. */
  groups: [number, number, [number, number, number]][];
}

function colourOf(material: THREE.Material): [number, number, number] | null {
  const m = material as THREE.Material & { color?: THREE.Color; isOutline?: boolean; isMToonMaterial?: boolean };
  if (m.isOutline || (m as { outlineWidthMode?: string }).name?.includes('Outline')) return null;
  if (!m.visible) return null;
  // Textures are skipped, so each material gets its own pale tint to tell skin, cloth and hair apart.
  let hash = 0;
  for (const ch of material.name) hash = (hash * 31 + ch.charCodeAt(0)) >>> 0;
  const c = new THREE.Color().setHSL((hash % 360) / 360, 0.35, 0.72);
  return [c.r, c.g, c.b];
}

function parts(vrm: VRM): Part[] {
  const out: Part[] = [];
  vrm.scene.traverse((object) => {
    const mesh = object as THREE.Mesh;
    if (!mesh.isMesh || !mesh.visible) return;
    const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const index = mesh.geometry.index;
    const total = index ? index.count : mesh.geometry.attributes.position.count;
    const groups: Part['groups'] = [];
    const sourceGroups = mesh.geometry.groups.length ? mesh.geometry.groups : [{ start: 0, count: total, materialIndex: 0 }];
    for (const g of sourceGroups) {
      const material = materials[g.materialIndex ?? 0];
      const colour = material ? colourOf(material) : null;
      if (colour) groups.push([g.start, Math.min(g.count, total - g.start), colour]);
    }
    if (groups.length) out.push({ mesh, groups });
  });
  return out;
}

class Sheet {
  readonly rgb: Uint8Array;
  readonly depth: Float32Array;
  constructor(
    readonly width: number,
    readonly height: number,
  ) {
    this.rgb = new Uint8Array(width * height * 3);
    for (let i = 0; i < width * height; i += 1) this.rgb.set(BACKGROUND, i * 3);
    this.depth = new Float32Array(width * height).fill(Infinity);
  }

  png(): Buffer {
    const row = this.width * 3 + 1;
    const raw = Buffer.alloc(row * this.height);
    for (let y = 0; y < this.height; y += 1) {
      raw[y * row] = 0;
      raw.set(this.rgb.subarray(y * this.width * 3, (y + 1) * this.width * 3), y * row + 1);
    }
    const chunk = (type: string, body: Buffer): Buffer => {
      const length = Buffer.alloc(4);
      length.writeUInt32BE(body.length);
      const typed = Buffer.concat([Buffer.from(type, 'ascii'), body]);
      const crc = Buffer.alloc(4);
      crc.writeUInt32BE(crc32(typed));
      return Buffer.concat([length, typed, crc]);
    };
    const header = Buffer.alloc(13);
    header.writeUInt32BE(this.width, 0);
    header.writeUInt32BE(this.height, 4);
    header[8] = 8;
    header[9] = 2;
    return Buffer.concat([
      Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]),
      chunk('IHDR', header),
      chunk('IDAT', deflateSync(raw)),
      chunk('IEND', Buffer.alloc(0)),
    ]);
  }
}

const CRC_TABLE = Array.from({ length: 256 }, (_, n) => {
  let c = n;
  for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});

function crc32(data: Buffer): number {
  let c = 0xffffffff;
  for (const byte of data) c = CRC_TABLE[(c ^ byte) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/** Draws the posed model into one cell of the sheet. */
function draw(sheet: Sheet, cellX: number, cellW: number, camera: THREE.PerspectiveCamera, model: Part[]): void {
  const viewProj = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
  const v = new THREE.Vector3();
  for (const { mesh, groups } of model) {
    const geometry = mesh.geometry;
    const count = geometry.attributes.position.count;
    const world = new Float32Array(count * 3);
    const screen = new Float32Array(count * 3);
    for (let i = 0; i < count; i += 1) {
      mesh.getVertexPosition(i, v);
      v.applyMatrix4(mesh.matrixWorld);
      world.set([v.x, v.y, v.z], i * 3);
      const w = v.clone().applyMatrix4(camera.matrixWorldInverse).z;
      v.applyMatrix4(viewProj);
      screen[i * 3] = cellX + ((v.x + 1) / 2) * cellW;
      screen[i * 3 + 1] = ((1 - v.y) / 2) * sheet.height;
      screen[i * 3 + 2] = -w;
    }
    const index = geometry.index;
    const at = (k: number): number => (index ? index.getX(k) : k);
    for (const [start, length, colour] of groups) {
      for (let k = start; k + 2 < start + length; k += 3) {
        const a = at(k);
        const b = at(k + 1);
        const c = at(k + 2);
        const ax = world[a * 3], ay = world[a * 3 + 1], az = world[a * 3 + 2];
        const ux = world[b * 3] - ax, uy = world[b * 3 + 1] - ay, uz = world[b * 3 + 2] - az;
        const wx = world[c * 3] - ax, wy = world[c * 3 + 1] - ay, wz = world[c * 3 + 2] - az;
        const n = new THREE.Vector3(uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx).normalize();
        const shade = 0.45 + 0.55 * Math.abs(n.dot(LIGHT));
        triangle(sheet, cellX, cellW, screen, a, b, c, colour.map((ch) => Math.min(255, ch * shade * 255)) as never);
      }
    }
  }
}

function triangle(
  sheet: Sheet,
  cellX: number,
  cellW: number,
  s: Float32Array,
  a: number,
  b: number,
  c: number,
  rgb: [number, number, number],
): void {
  const x0 = s[a * 3], y0 = s[a * 3 + 1], z0 = s[a * 3 + 2];
  const x1 = s[b * 3], y1 = s[b * 3 + 1], z1 = s[b * 3 + 2];
  const x2 = s[c * 3], y2 = s[c * 3 + 1], z2 = s[c * 3 + 2];
  if (z0 <= 0 || z1 <= 0 || z2 <= 0) return;
  const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
  if (Math.abs(area) < 1e-9) return;
  const minX = Math.max(cellX, Math.floor(Math.min(x0, x1, x2)));
  const maxX = Math.min(cellX + cellW - 1, Math.ceil(Math.max(x0, x1, x2)));
  const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2)));
  const maxY = Math.min(sheet.height - 1, Math.ceil(Math.max(y0, y1, y2)));
  for (let y = minY; y <= maxY; y += 1) {
    for (let x = minX; x <= maxX; x += 1) {
      const px = x + 0.5, py = y + 0.5;
      const w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) / area;
      const w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) / area;
      const w2 = 1 - w0 - w1;
      if (w0 < 0 || w1 < 0 || w2 < 0) continue;
      const z = w0 * z0 + w1 * z1 + w2 * z2;
      const i = y * sheet.width + x;
      if (z >= sheet.depth[i]) continue;
      sheet.depth[i] = z;
      sheet.rgb.set(rgb, i * 3);
    }
  }
}

function option(args: string[], name: string, fallback: string): string {
  const i = args.indexOf(`--${name}`);
  return i >= 0 ? args[i + 1] : fallback;
}

async function main(): Promise<void> {
  const args = process.argv.slice(2).filter((a) => a !== '--');
  const out = args[0];
  const thinking = args[1] === 'thinking';
  const gesture =
    args[1] && !args[1].startsWith('--') && args[1] !== 'idle' && !thinking ? (args[1] as GestureName) : null;
  const times = option(args, 'times', '0,0.5,1,1.5,2').split(',').map(Number);
  const warm = Number(option(args, 'warm', '2'));
  const view = option(args, 'view', 'upper') as Framing;
  const yaws = option(args, 'yaw', '0').split(',').map((d) => THREE.MathUtils.degToRad(Number(d)));
  const cellW = Number(option(args, 'cell', '360'));
  const release = args.includes('--release') ? Number(option(args, 'release', '0')) : null;
  type Trial = Record<string, [number, number, number]>;
  const trials: Trial[] = args.includes('--try')
    ? await Promise.all(option(args, 'try', '').split(',').map(async (f) => JSON.parse(await readFile(f, 'utf8')) as Trial))
    : [{}];
  const cellH = Math.round(cellW * (view === 'full' ? 1.8 : 1.25));

  const vrm = await loadVrm('public/models/character.vrm');
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(FOV, cellW / cellH, 0.05, 50);
  scene.add(camera, vrm.scene);
  const body = measureBody(vrm);
  const box = framingBox(body.heights, view);
  const distance = fitDistance(box, FOV, camera.aspect);
  const target = new THREE.Vector3(body.center.x, box.centerY, body.center.z);
  const focus = args.includes('--focus') ? (option(args, 'focus', 'head') as VRMHumanBoneName) : null;
  const focusDistance = Number(option(args, 'dist', '0.35'));
  const aim = (yaw: number): void => {
    if (focus) {
      const node = vrm.humanoid.getNormalizedBoneNode(focus)!;
      const at = node.getWorldPosition(new THREE.Vector3());
      camera.position.set(at.x + Math.sin(yaw) * focusDistance, at.y, at.z + Math.cos(yaw) * focusDistance);
      camera.lookAt(at);
      camera.updateMatrixWorld(true);
      return;
    }
    camera.position.set(target.x + Math.sin(yaw) * distance, target.y, target.z + Math.cos(yaw) * distance);
    camera.lookAt(target);
    camera.updateMatrixWorld(true);
  };
  aim(0);

  const animator = new Animator(vrm, camera, seeded(7));
  const held = animator as Animator & { setHandHeld?: (held: boolean) => void };
  let now = 0;
  const advance = (until: number): void => {
    while (now < until - 1e-9) {
      animator.update(STEP);
      vrm.update(STEP);
      now += STEP;
    }
  };

  advance(warm);
  const start = now;
  if (thinking) animator.setThinking(true);
  if (gesture) {
    if (gesture === 'open_palm') held.setHandHeld?.(true);
    animator.trigger(gesture);
  }
  const sheet = new Sheet(cellW * times.length * trials.length * yaws.length, cellH);
  const model = parts(vrm);
  let released = false;
  let cell = 0;
  for (const t of times) {
    if (release !== null && !released && t >= release) {
      advance(start + release);
      held.setHandHeld?.(false);
      released = true;
    }
    advance(start + t);
    const flip = vrm.meta?.metaVersion === '0' ? -1 : 1;
    const animated = new Map<string, THREE.Euler>();
    for (const trial of trials) {
      for (const [name, [x, y, z]] of Object.entries(trial)) {
        const node = vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName);
        if (!node) continue;
        if (!animated.has(name)) animated.set(name, node.rotation.clone());
        node.rotation.set(x * flip, y, z * flip);
      }
      vrm.humanoid.update();
      vrm.scene.updateMatrixWorld(true);
      for (const yaw of yaws) {
        aim(yaw);
        draw(sheet, cell * cellW, cellW, camera, model);
        cell += 1;
      }
      for (const [name, rotation] of animated) vrm.humanoid.getNormalizedBoneNode(name as VRMHumanBoneName)?.rotation.copy(rotation);
    }
  }
  await writeFile(out, sheet.png());
  console.log(`wrote ${out} (${gesture ?? (thinking ? 'thinking' : 'idle')} at ${times.join(', ')} s)`);
}

main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});
