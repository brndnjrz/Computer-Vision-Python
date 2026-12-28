// Mirrors backend/protocol.py. Keep the two in sync.

export type Handedness = 'Left' | 'Right';

export type GestureName =
  | 'wave'
  | 'thumbs_up'
  | 'thumbs_down'
  | 'peace'
  | 'fist'
  | 'point_up'
  | 'love'
  | 'open_palm';

export type VisionState = 'starting' | 'running' | 'camera_unavailable' | 'model_missing' | 'error';

/** Screen directions as you see the mirrored preview. "forward" is pointing at the camera (at her). */
export type PointingDirection = 'up' | 'down' | 'left' | 'right' | 'forward';

/** Things she noticed about you. Each arrives once, when it happens. */
export type CueName =
  | 'arrived'
  | 'left'
  | 'looked_away'
  | 'looked_back'
  | 'smile'
  | 'brows_raised'
  | 'head_tilt'
  | 'nod'
  | 'shake'
  | 'lean_in'
  | 'lean_back'
  | 'shrug'
  | 'arms_crossed';

/** off: switched off in settings. missing: model not downloaded. error: failed to load. */
export type FeatureState = 'off' | 'missing' | 'ready' | 'error';

export interface Point2D {
  x: number;
  y: number;
}

export interface HandState {
  handedness: Handedness;
  gesture: GestureName | null;
  gesture_score: number;
  fingers_up: number;
  palm: Point2D;
  pointing?: PointingDirection | null;
}

/** Your face this frame. Angles are degrees from your own calibrated neutral. */
export interface FaceState {
  detected: boolean;
  facing: boolean;
  calibrated: boolean;
  /** + turned toward screen-right */
  yaw: number;
  /** + looking up */
  pitch: number;
  /** + tilted toward screen-right */
  roll: number;
  smile: number;
  brows: number;
  /** Face size against your normal: above 1 is closer. */
  distance: number;
  position: Point2D;
  /** Raw expression scores (0..1) for mirror mode, ARKit names, left/right as on the mirrored frame. */
  expressions: Record<string, number>;
}

export interface BodyState {
  visible: boolean;
  shrugging: boolean;
  arms_crossed: boolean;
}

export interface CueEvent {
  id: number;
  name: CueName;
  value: number;
}

export interface PerceptionStatus {
  face: FeatureState;
  body: FeatureState;
  objects?: FeatureState;
}

/** A rectangle in the mirrored preview, 0..1. */
export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
}

/** An object in view (backend vision/objects.py). `id` stays the same while it is in view. */
export interface ObjectState {
  id: number;
  label: string;
  score: number;
  box: Box;
  held_by: Handedness | null;
  pointed: boolean;
}

export interface GestureEvent {
  id: number;
  name: GestureName;
  handedness: Handedness;
}

export interface VisionStatus {
  state: VisionState;
  detail: string | null;
}

export interface VisionUpdate {
  type: 'vision';
  status: VisionStatus;
  fps: number;
  hands: HandState[];
  events: GestureEvent[];
  /** Missing from older backends, so these are optional. */
  face?: FaceState | null;
  body?: BodyState | null;
  cues?: CueEvent[];
  present?: boolean;
  perception?: PerceptionStatus;
  objects?: ObjectState[];
  /** The object her current reply is about, highlighted in the preview. */
  focus_id?: number | null;
}

export type ConnectionState = 'connecting' | 'open' | 'closed';

export const GESTURE_LABELS: Record<GestureName, string> = {
  wave: 'Wave',
  thumbs_up: 'Thumbs up',
  thumbs_down: 'Thumbs down',
  peace: 'Peace sign',
  fist: 'Fist',
  point_up: 'Point up',
  love: 'I love you',
  open_palm: 'Open palm (hold still)',
};

export const CUE_LABELS: Record<CueName, string> = {
  arrived: 'You sat down',
  left: 'You left',
  looked_away: 'You looked away',
  looked_back: 'You looked back',
  smile: 'You smiled',
  brows_raised: 'Eyebrows up',
  head_tilt: 'Head tilt',
  nod: 'Nod',
  shake: 'Head shake',
  lean_in: 'Leaned in',
  lean_back: 'Leaned back',
  shrug: 'Shrug',
  arms_crossed: 'Arms crossed',
};
