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
