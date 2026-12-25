import { Alert, Box, Chip, Paper, Stack, Tooltip, Typography } from '@mui/material';

import type { ModelInfo } from '../character/expressions';

interface ExpressionPanelProps {
  info: ModelInfo | null;
  onPreview: (name: string) => void;
}

/** Shows which of the model's expressions actually work, and lets you preview each one. */
export function ExpressionPanel({ info, onPreview }: ExpressionPanelProps) {
  if (info === null) {
    return (
      <Paper elevation={3} sx={{ p: 2 }}>
        <Typography variant="subtitle1" fontWeight={600}>
          Expressions
        </Typography>
        <Typography variant="body2" color="text.secondary">
          Load a character to see her expressions.
        </Typography>
      </Paper>
    );
  }

  const working = info.expressions.filter((e) => e.working);
  const empty = info.expressions.filter((e) => !e.working);
  const missing = info.substitutes;

  return (
    <Paper elevation={3} sx={{ p: 2 }}>
      <Stack direction="row" justifyContent="space-between" alignItems="baseline">
        <Typography variant="subtitle1" fontWeight={600}>
          Expressions
        </Typography>
        <Typography variant="caption" color="text.secondary">
          VRM {info.vrmVersion === '0' ? '0.x' : '1.0'}
        </Typography>
      </Stack>

      <Typography variant="body2" color="text.secondary" mt={0.5} mb={1}>
        Click one to preview it.
      </Typography>
      {working.length === 0 ? (
        <Typography variant="body2">This model has no working expressions.</Typography>
      ) : (
        <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75 }}>
          {working.map((expression) => {
            const chip = (
              <Chip
                key={expression.name}
                label={expression.autoBound.length ? `${expression.name} (auto)` : expression.name}
                color={expression.autoBound.length ? 'secondary' : 'primary'}
                size="small"
                onClick={() => onPreview(expression.name)}
              />
            );
            return expression.autoBound.length ? (
              <Tooltip key={expression.name} title={`Connected automatically to: ${expression.autoBound.join(', ')}`}>
                {chip}
              </Tooltip>
            ) : (
              chip
            );
          })}
        </Box>
      )}

      {empty.length > 0 && (
        <>
          <Typography variant="subtitle2" mt={1.5}>
            Empty in this model
          </Typography>
          <Typography variant="body2" color="text.secondary" mb={0.75}>
            These exist but aren't connected to any face shape, so they do nothing.
          </Typography>
          <Box sx={{ display: 'flex', flexWrap: 'wrap', gap: 0.75 }}>
            {empty.map((expression) => (
              <Chip key={expression.name} label={expression.name} size="small" variant="outlined" disabled />
            ))}
          </Box>
        </>
      )}

      {missing.length > 0 && (
        <Alert severity="info" sx={{ mt: 1.5 }}>
          Reactions use stand-ins for what this model can't do:
          <Box component="ul" sx={{ m: 0, pl: 2.5 }}>
            {missing.map(({ wanted, using }) => (
              <li key={wanted}>
                {wanted}: {using.length ? `uses ${using.join(' + ')}` : 'skipped'}
              </li>
            ))}
          </Box>
        </Alert>
      )}
    </Paper>
  );
}
