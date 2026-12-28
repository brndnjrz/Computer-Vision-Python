# Project notes for Claude Code

This is a personal project. Where these notes differ from the global developer preferences, these win.

- Packages come from public PyPI and npm, not Apple's internal registries.
- The frontend (`companion/frontend`) calls the backend with the browser's built-in `fetch`, not axios.
  There is no axios in this project. Keep all HTTP calls in `src/api/` (one module per area, such as
  `src/api/memories.ts`), with error handling there; components and hooks never call `fetch` directly.
  Live data comes over the WebSockets at `/ws/vision` and `/ws/chat`.
- Branch names start with the date the branch is created: `YYYY-MM-DD-anime-companion/<topic>`.
