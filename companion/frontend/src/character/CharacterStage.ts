import { type VRM, VRMLoaderPlugin, VRMUtils } from '@pixiv/three-vrm';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

import type { ThinkingMode, Tone } from '../chat/types';
import type { CueName, FaceState, GestureName, Point2D } from '../vision/types';
import { Animator } from './Animator';
import {
  addSpeakingFaces,
  blendBlinkWithEmotions,
  describeModel,
  type ModelInfo,
  type MouthShape,
  repairEmptyEmotions,
} from './expressions';
import { type BodyHeights, type Framing, fitDistance, framingBox, measureBody } from './framing';
import { cueExpressionNames } from './cues';
import { reactionExpressionNames } from './reactions';

const CAMERA_FOV = 30;
const MAX_FRAME_DT = 0.1;

/** Every expression name any reaction asks for, so we can report which ones the model lacks. */
const WANTED_EXPRESSIONS = [...new Set([...reactionExpressionNames(), ...cueExpressionNames()])];

/**
 * Owns the three.js scene: renderer, camera, light, and the loaded VRM character.
 * Plain TypeScript (no React) so it can be reused or driven from anywhere.
 */
export class CharacterStage {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene = new THREE.Scene();
  private readonly camera: THREE.PerspectiveCamera;
  private readonly controls: OrbitControls;
  private readonly clock = new THREE.Clock();
  private readonly resizeObserver: ResizeObserver;
  private vrm: VRM | null = null;
  private animator: Animator | null = null;
  private body: { heights: BodyHeights; center: THREE.Vector3 } | null = null;
  private framing: Framing = 'upper';
  private voiceLevel: () => number = () => 0;
  private voiceShape: () => MouthShape | null = () => null;
  private voiceStress: () => boolean = () => false;
  private mirror = false;
  private disposed = false;

  constructor(private readonly container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(this.renderer.domElement);

    this.camera = new THREE.PerspectiveCamera(CAMERA_FOV, 1, 0.05, 50);
    this.camera.position.set(0, 1.2, 2.5);
    this.scene.add(this.camera);

    // Drag to rotate, scroll to zoom, right-drag to pan. Framing buttons reset the view.
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.minDistance = 0.3;
    this.controls.maxDistance = 10;
    this.controls.target.set(0, 1.1, 0);

    const key = new THREE.DirectionalLight(0xffffff, Math.PI * 0.9);
    key.position.set(0.6, 1, 1).normalize();
    this.scene.add(key);
    this.scene.add(new THREE.AmbientLight(0xffffff, 0.4));

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    this.renderer.setAnimationLoop(() => this.frame());
  }

  /**
   * Load a .vrm file from a URL. Replaces any model already on stage. Throws on failure.
   * Returns what the model can do (for the expressions panel), or null if the stage was disposed meanwhile.
   */
  async loadModel(url: string): Promise<ModelInfo | null> {
    const loader = new GLTFLoader();
    // migrateV0Surprised: VRM 0.x has no "surprised" preset, so a custom group named "Surprised"
    // is promoted to the standard one.
    loader.register((parser) => new VRMLoaderPlugin(parser, { migrateV0Surprised: true }));
    const gltf = await loader.loadAsync(url);

    const vrm = gltf.userData.vrm as VRM | undefined;
    if (!vrm) {
      throw new Error('The file loaded, but it is not a VRM model.');
    }
    if (this.disposed) {
      // The view was torn down while the file was downloading. Free it and stop.
      VRMUtils.deepDispose(vrm.scene);
      return null;
    }

    VRMUtils.rotateVRM0(vrm);
    vrm.scene.traverse((object) => {
      object.frustumCulled = false;
    });
    const repaired = repairEmptyEmotions(vrm);
    blendBlinkWithEmotions(vrm);
    addSpeakingFaces(vrm);

    this.removeModel();
    this.vrm = vrm;
    this.scene.add(vrm.scene);
    this.body = measureBody(vrm);
    this.animator = new Animator(vrm, this.camera);
    this.animator.setVoiceLevel(this.voiceLevel);
    this.animator.setVoiceShape(this.voiceShape);
    this.animator.setVoiceStress(this.voiceStress);
    this.animator.setMirror(this.mirror);
    this.applyFraming();

    return describeModel(vrm, repaired, WANTED_EXPRESSIONS);
  }

  /** Move the camera to show her face, upper body, or full body. Also undoes any manual orbiting. */
  setFraming(framing: Framing): void {
    this.framing = framing;
    this.applyFraming();
  }

  triggerReaction(name: GestureName): void {
    this.animator?.trigger(name);
  }

  /** Something she noticed about you (smile, nod, sat down...). */
  notice(name: CueName): void {
    this.animator?.notice(name);
  }

  /** Your face this frame (or null), so she looks at you and echoes a head tilt. */
  setFace(face: FaceState | null): void {
    this.animator?.setFace(face);
  }

  /** Mirror mode: your face and head drive hers. Kept across model reloads. */
  setMirror(on: boolean): void {
    this.mirror = on;
    this.animator?.setMirror(on);
  }

  /** Whether your palm is still held up, so her high five keeps waiting. */
  setHandHeld(held: boolean): void {
    this.animator?.setHandHeld(held);
  }

  previewExpression(name: string): void {
    this.animator?.previewExpression(name);
  }

  setAttention(palm: Point2D | null): void {
    this.animator?.setAttention(palm);
  }

  /** Her reply is about the object at this point in the mirrored preview: she looks at it. */
  setFocus(point: Point2D | null): void {
    this.animator?.setFocus(point);
  }

  setThinking(thinking: boolean, mode: ThinkingMode | null = null): void {
    this.animator?.setThinking(thinking, mode);
  }

  /** Nobody is there: she rests until someone sits down. */
  setStandby(on: boolean): void {
    this.animator?.setStandby(on);
  }

  setListening(listening: boolean): void {
    this.animator?.setListening(listening);
  }

  say(text: string, emotion: string | null, duration?: number, tone: Tone | null = null): void {
    this.animator?.say(text, emotion, duration, tone);
  }

  /** Her mouth follows this loudness source while she talks. Kept across model reloads. */
  setVoiceLevel(source: () => number): void {
    this.voiceLevel = source;
    this.animator?.setVoiceLevel(source);
  }

  setVoiceShape(source: () => MouthShape | null): void {
    this.voiceShape = source;
    this.animator?.setVoiceShape(source);
  }

  /** Tells her a stressed word is coming, so she can nod on it. Kept across model reloads. */
  setVoiceStress(source: () => boolean): void {
    this.voiceStress = source;
    this.animator?.setVoiceStress(source);
  }

  stopSpeaking(): void {
    this.animator?.stopSpeaking();
  }

  dispose(): void {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    this.controls.dispose();
    this.removeModel();
    this.renderer.dispose();
    this.renderer.domElement.remove();
  }

  private applyFraming(): void {
    if (!this.body) return;
    const box = framingBox(this.body.heights, this.framing);
    const distance = fitDistance(box, this.camera.fov, this.camera.aspect);
    const { x, z } = this.body.center;
    // VRM models face +Z once loaded, so the camera sits in front of her on the +Z side.
    this.controls.target.set(x, box.centerY, z);
    this.camera.position.set(x, box.centerY, z + distance);
    this.camera.lookAt(this.controls.target);
    this.controls.update();
  }

  private removeModel(): void {
    this.animator?.detach();
    this.animator = null;
    this.body = null;
    if (this.vrm) {
      this.scene.remove(this.vrm.scene);
      VRMUtils.deepDispose(this.vrm.scene);
      this.vrm = null;
    }
  }

  private frame(): void {
    const dt = Math.min(this.clock.getDelta(), MAX_FRAME_DT);
    this.controls.update();
    if (this.vrm && this.animator) {
      this.animator.update(dt);
      this.vrm.update(dt);
    }
    this.renderer.render(this.scene, this.camera);
  }

  private resize(): void {
    const width = Math.max(1, this.container.clientWidth);
    const height = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(width, height);
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.applyFraming();
  }
}
