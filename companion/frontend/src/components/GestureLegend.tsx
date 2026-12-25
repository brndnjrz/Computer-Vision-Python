import { Paper, Table, TableBody, TableCell, TableRow, Typography } from '@mui/material';

import type { GestureName } from '../vision/types';
import { GESTURE_LABELS } from '../vision/types';

const REACTION_DESCRIPTIONS: Record<GestureName, string> = {
  wave: 'Waves back',
  thumbs_up: 'Smiles and nods',
  thumbs_down: 'Looks sad',
  peace: 'Peace sign and a wink',
  fist: 'Looks surprised',
  point_up: 'Looks up',
  love: 'Happy sway',
  open_palm: 'Raises her hand for a high five',
};

/** How to make the less obvious gestures. Palm toward the camera, about an arm's length away. */
const GESTURE_HINTS: Partial<Record<GestureName, string>> = {
  wave: 'Open hand, swing side to side',
  love: 'Thumb, index and pinky up. Middle and ring fingers folded down. Hold still.',
  open_palm: 'All fingers up, hold still for a moment',
  point_up: 'Only the index finger up',
};

/** Cheat sheet of which gesture triggers which reaction. */
export function GestureLegend() {
  return (
    <Paper elevation={3} sx={{ p: 2 }}>
      <Typography variant="subtitle1" fontWeight={600} mb={1}>
        Try these
      </Typography>
      <Table size="small">
        <TableBody>
          {(Object.keys(REACTION_DESCRIPTIONS) as GestureName[]).map((name) => (
            <TableRow key={name}>
              <TableCell sx={{ pl: 0 }}>
                {GESTURE_LABELS[name]}
                {GESTURE_HINTS[name] && (
                  <Typography variant="caption" color="text.secondary" display="block">
                    {GESTURE_HINTS[name]}
                  </Typography>
                )}
              </TableCell>
              <TableCell sx={{ pr: 0 }}>{REACTION_DESCRIPTIONS[name]}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Paper>
  );
}
