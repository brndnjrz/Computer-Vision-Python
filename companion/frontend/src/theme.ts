import { createTheme } from '@mui/material';

export const theme = createTheme({
  palette: {
    mode: 'dark',
    primary: { main: '#f48fb1' },
    background: { paper: 'rgba(30, 26, 46, 0.85)' },
  },
  shape: { borderRadius: 10 },
});
