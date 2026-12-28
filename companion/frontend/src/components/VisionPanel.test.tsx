import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';

import type { VisionUpdate } from '../vision/types';
import { describeObjects, VisionPanel } from './VisionPanel';

const running: VisionUpdate = {
  type: 'vision',
  status: { state: 'running', detail: null },
  fps: 29.6,
  hands: [{ handedness: 'Right', gesture: 'thumbs_up', gesture_score: 0.9, fingers_up: 1, palm: { x: 0.5, y: 0.5 } }],
  events: [],
};

describe('VisionPanel', () => {
  it('shows hands, fps and recent gestures when the camera is running', () => {
    render(
      <VisionPanel
        connection="open"
        latest={running}
        recentEvents={[{ id: 3, name: 'wave', handedness: 'Left' }]}
      />,
    );

    expect(screen.getByText('Connected')).toBeInTheDocument();
    expect(screen.getByText('30 fps')).toBeInTheDocument();
    expect(screen.getByText('Right hand: Thumbs up, 1 finger up')).toBeInTheDocument();
    expect(screen.getByText('Wave')).toBeInTheDocument();
    expect(screen.getByText('Left hand')).toBeInTheDocument();
  });

  it('shows the camera preview only after it is switched on', async () => {
    render(<VisionPanel connection="open" latest={running} recentEvents={[]} />);
    expect(screen.queryByAltText('Camera preview')).not.toBeInTheDocument();

    await userEvent.click(screen.getByLabelText('Camera preview'));
    expect(screen.getByAltText('Camera preview')).toHaveAttribute('src', '/api/video');
  });

  it('prompts the user when no hands are visible', () => {
    render(<VisionPanel connection="open" latest={{ ...running, hands: [] }} recentEvents={[]} />);
    expect(screen.getByText('Show your hand to the camera.')).toBeInTheDocument();
    expect(screen.getByText('None yet')).toBeInTheDocument();
  });

  it('shows a waiting state before the first update arrives', () => {
    render(<VisionPanel connection="connecting" latest={null} recentEvents={[]} />);
    expect(screen.getByText('Waiting for the camera...')).toBeInTheDocument();
  });

  it('explains when the backend cannot be reached', () => {
    render(<VisionPanel connection="closed" latest={null} recentEvents={[]} />);
    expect(screen.getByText('Disconnected')).toBeInTheDocument();
    expect(screen.getByRole('alert')).toHaveTextContent("Can't reach the vision backend");
  });

  it('shows the backend detail when the camera is unavailable', () => {
    const update: VisionUpdate = {
      ...running,
      hands: [],
      status: { state: 'camera_unavailable', detail: 'Could not open camera 0.' },
    };
    render(<VisionPanel connection="open" latest={update} recentEvents={[]} />);
    expect(screen.getByRole('alert')).toHaveTextContent('Camera unavailable. Could not open camera 0.');
  });
});

describe('VisionPanel perception', () => {
  const face = {
    detected: true,
    facing: true,
    calibrated: true,
    yaw: 0,
    pitch: 0,
    roll: 0,
    smile: 0.6,
    brows: 0,
    distance: 1,
    position: { x: 0.5, y: 0.45 },
    expressions: {},
  };

  it('says what she sees of your face and body, and what she noticed', () => {
    const update: VisionUpdate = {
      ...running,
      face,
      body: { visible: true, shrugging: false, arms_crossed: true },
      present: true,
      perception: { face: 'ready', body: 'ready' },
    };
    render(
      <VisionPanel
        connection="open"
        latest={update}
        recentEvents={[]}
        recentCues={[{ id: 1, name: 'smile', value: 0.6 }]}
      />,
    );
    expect(screen.getByText('Face: looking at her, smiling')).toBeInTheDocument();
    expect(screen.getByText('Body: in view, arms crossed')).toBeInTheDocument();
    expect(screen.getByText('You smiled')).toBeInTheDocument();
  });

  it('explains how to turn face tracking on when its model is missing', () => {
    const update: VisionUpdate = { ...running, perception: { face: 'missing', body: 'off' } };
    render(<VisionPanel connection="open" latest={update} recentEvents={[]} />);
    expect(screen.getByText('Face tracking: model not downloaded')).toBeInTheDocument();
    expect(screen.getByText('Body tracking: switched off')).toBeInTheDocument();
    expect(screen.getByText(/download_model\.py/)).toBeInTheDocument();
  });

  it('offers mirror mode once face tracking works', async () => {
    const changes: boolean[] = [];
    const update: VisionUpdate = { ...running, face, perception: { face: 'ready', body: 'off' } };
    render(
      <VisionPanel
        connection="open"
        latest={update}
        recentEvents={[]}
        mirrorOn={false}
        onMirrorChange={(on) => changes.push(on)}
      />,
    );
    await userEvent.click(screen.getByLabelText('Mirror me (your face drives hers)'));
    expect(changes).toEqual([true]);
  });

  it('shows no mirror switch while face tracking is unavailable', () => {
    const update: VisionUpdate = { ...running, perception: { face: 'missing', body: 'missing' } };
    render(<VisionPanel connection="open" latest={update} recentEvents={[]} onMirrorChange={() => {}} />);
    expect(screen.queryByLabelText(/Mirror me/)).not.toBeInTheDocument();
  });
});

describe('VisionPanel attention', () => {
  it('shows her attention state and what she decided', () => {
    render(
      <VisionPanel
        connection="open"
        latest={running}
        recentEvents={[]}
        attention={{
          mode: 'engaged',
          waiting: true,
          decisions: [{ at: 3, input: 'noticed: looked_away', outcome: 'pausing after this sentence' }],
        }}
      />,
    );
    expect(screen.getByText('Attention: Waiting for you to look back')).toBeInTheDocument();
    expect(screen.getByText('pausing after this sentence')).toBeInTheDocument();
  });

  it('says when she is resting', () => {
    render(<VisionPanel connection="open" latest={running} recentEvents={[]} attention={{ mode: 'standby', waiting: false, decisions: [] }} />);
    expect(screen.getByText('Attention: Resting: nobody there')).toBeInTheDocument();
  });
});

describe('VisionPanel objects', () => {
  const cup = { id: 1, label: 'cup', score: 0.9, box: { x: 0.6, y: 0.4, w: 0.2, h: 0.2 }, held_by: 'Right' as const, pointed: false };
  const book = { id: 2, label: 'book', score: 0.7, box: { x: 0.1, y: 0.4, w: 0.2, h: 0.2 }, held_by: null, pointed: true };

  it('lists what is in view, what you hold or point at, and what she is looking at', () => {
    const update: VisionUpdate = {
      ...running,
      objects: [cup, book],
      focus_id: 2,
      perception: { face: 'off', body: 'off', objects: 'ready' },
    };
    expect(describeObjects(update)).toBe('cup (in your right hand), book (pointed at, she is looking at it)');
    render(<VisionPanel connection="open" latest={update} recentEvents={[]} />);
    expect(screen.getByText(/Objects: cup \(in your right hand\)/)).toBeInTheDocument();
  });

  it('says when the object model is missing', () => {
    const update: VisionUpdate = { ...running, perception: { face: 'ready', body: 'ready', objects: 'missing' } };
    render(<VisionPanel connection="open" latest={update} recentEvents={[]} />);
    expect(screen.getByText(/Object labels:/)).toBeInTheDocument();
    expect(screen.getByText(/download_model.py/)).toBeInTheDocument();
  });
});

