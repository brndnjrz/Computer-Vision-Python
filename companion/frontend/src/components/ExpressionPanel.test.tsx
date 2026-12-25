import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import type { ModelInfo } from '../character/expressions';
import { ExpressionPanel } from './ExpressionPanel';

const info: ModelInfo = {
  vrmVersion: '0',
  expressions: [
    { name: 'aa', working: true, autoBound: [] },
    { name: 'happy', working: true, autoBound: ['Blink Happy'] },
    { name: 'sad', working: false, autoBound: [] },
  ],
  substitutes: [
    { wanted: 'surprised', using: ['oh'] },
    { wanted: 'sad', using: [] },
  ],
};

describe('ExpressionPanel', () => {
  it('asks for a model when none is loaded', () => {
    render(<ExpressionPanel info={null} onPreview={vi.fn()} />);
    expect(screen.getByText('Load a character to see her expressions.')).toBeInTheDocument();
  });

  it('previews a working expression when clicked', async () => {
    const onPreview = vi.fn();
    render(<ExpressionPanel info={info} onPreview={onPreview} />);

    await userEvent.click(screen.getByText('happy (auto)'));
    expect(onPreview).toHaveBeenCalledWith('happy');
  });

  it('lists empty expressions and the stand-ins used for missing ones', () => {
    render(<ExpressionPanel info={info} onPreview={vi.fn()} />);
    expect(screen.getByText('Empty in this model')).toBeInTheDocument();
    expect(screen.getByText('sad: skipped')).toBeInTheDocument();
    expect(screen.getByText('surprised: uses oh')).toBeInTheDocument();
  });
});
