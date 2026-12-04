/**
 * Shared paged-gallery navigation bar (status, page slider, play/pause, fps, star)
 * used by Show2D and Show3D.
 */
import Box from "@mui/material/Box";
import IconButton from "@mui/material/IconButton";
import MenuItem from "@mui/material/MenuItem";
import Select from "@mui/material/Select";
import Typography from "@mui/material/Typography";
import Slider from "./Slider";
import { PlayPauseButton } from "../PlayPauseButton";
import { sliderStyles, typography } from "../controlStyles";
import type { ThemeColors } from "../theme";

export interface PageNavigationBarProps {
  /** Data attribute placed on the root box (e.g. `data-show2d-page-controls` or `data-show3d-page-controls`). */
  rootAttrs?: Record<string, string>;
  /** Data attribute placed on the status typography (e.g. `data-show2d-page-status`). */
  statusAttrs?: Record<string, string>;
  pageControlStatus: string;
  pageControlLabel: string;
  pageControlIdx: number;
  currentPageIdx: number;
  nPages: number;
  clampPageIdx: (idx: number) => number;
  stopPagePlayback: () => void;
  setPageSliderPreviewIdx: (idx: number) => void;
  commitPageIdx: (idx: number, sync?: boolean) => void;
  pagePlaying: boolean;
  onTogglePagePlaying: () => void;
  pagePlayFps: number;
  defaultFps: number;
  fpsOptions: readonly number[];
  onChangePagePlayFps: (fps: number) => void;
  pageStarred: number[] | undefined;
  onChangePageStarred: (next: number[]) => void;
  themeColors: ThemeColors;
  selectSx: Record<string, unknown>;
  menuProps: Record<string, unknown>;
}

export function PageNavigationBar({
  rootAttrs,
  statusAttrs,
  pageControlStatus,
  pageControlLabel,
  pageControlIdx,
  currentPageIdx,
  nPages,
  clampPageIdx,
  stopPagePlayback,
  setPageSliderPreviewIdx,
  commitPageIdx,
  pagePlaying,
  onTogglePagePlaying,
  pagePlayFps,
  defaultFps,
  fpsOptions,
  onChangePagePlayFps,
  pageStarred,
  onChangePageStarred,
  themeColors,
  selectSx,
  menuProps,
}: PageNavigationBarProps) {
  const starred = Boolean(pageStarred?.[pageControlIdx]);
  return (
    <Box
      {...rootAttrs}
      aria-label="Page navigation"
      sx={{
        display: "flex",
        alignItems: "center",
        flexWrap: "wrap",
        columnGap: "8px",
        rowGap: "3px",
        mb: "3px",
        minHeight: 26,
        pb: "3px",
        borderBottom: `1px solid ${themeColors.border}`,
      }}
    >
      <Box sx={{ display: "flex", alignItems: "baseline", gap: "5px", flex: "1 1 240px", minWidth: 0 }}>
        <Typography sx={{ ...typography.label, fontSize: 10, flexShrink: 0 }}>Page</Typography>
        <Typography
          {...statusAttrs}
          title={pageControlStatus}
          sx={{
            ...typography.label,
            fontSize: 10,
            lineHeight: 1.25,
            color: themeColors.accent,
            minWidth: 0,
            whiteSpace: "normal",
            overflowWrap: "anywhere",
            fontVariantNumeric: "tabular-nums",
          }}
        >
          {pageControlStatus}
        </Typography>
      </Box>
      <Box sx={{ display: "flex", alignItems: "center", gap: "4px", flex: "0 1 auto", minWidth: 0 }}>
        <Slider
          value={pageControlIdx}
          min={0}
          max={Math.max(0, (nPages || 1) - 1)}
          step={1}
          onPointerDownCapture={() => {
            stopPagePlayback();
            setPageSliderPreviewIdx(currentPageIdx);
          }}
          onKeyDown={() => stopPagePlayback()}
          onChange={(_, value) => {
            const raw = Array.isArray(value) ? value[0] : value;
            const next = clampPageIdx(Number(raw));
            setPageSliderPreviewIdx(next);
            commitPageIdx(next);
          }}
          onChangeCommitted={(_, value) => {
            const raw = Array.isArray(value) ? value[0] : value;
            const next = clampPageIdx(Number(raw));
            stopPagePlayback();
            setPageSliderPreviewIdx(next);
            commitPageIdx(next, true);
          }}
          size="small"
          sx={{ ...sliderStyles.small, width: 150, flex: "0 1 150px", minWidth: 92, color: themeColors.accent }}
          aria-label="Page"
        />
        <PlayPauseButton
          playing={pagePlaying}
          onToggle={onTogglePagePlaying}
          color={themeColors.accent}
          iconSize={16}
          label={pagePlaying ? "Pause page playback" : "Play pages"}
          title={pagePlaying ? "Pause page playback" : "Play pages"}
          sx={{ width: 24, height: 24, p: 0 }}
        />
        <Select
          value={String(pagePlayFps)}
          onChange={(e) => onChangePagePlayFps(Number(e.target.value) || defaultFps)}
          size="small"
          sx={{ ...selectSx, minWidth: 48, fontSize: 10 }}
          MenuProps={menuProps}
          inputProps={{ "aria-label": "Page playback frames per second" }}
          title="Page playback speed"
        >
          {fpsOptions.map((fps) => (
            <MenuItem key={fps} value={String(fps)}>{fps} fps</MenuItem>
          ))}
        </Select>
        <IconButton
          size="small"
          onClick={() => {
            const next = Array.from({ length: Math.max(1, nPages || 1) }, (_, idx) => (pageStarred?.[idx] ? 1 : 0));
            next[pageControlIdx] = next[pageControlIdx] ? 0 : 1;
            onChangePageStarred(next);
          }}
          title={(starred ? "Unstar " : "Star ") + pageControlLabel}
          aria-label={(starred ? "Unstar " : "Star ") + pageControlLabel}
          sx={{
            width: 24,
            height: 24,
            p: 0,
            color: starred ? "#ffc107" : themeColors.textMuted,
            "&:hover": { color: starred ? "#ffc107" : themeColors.text },
          }}
        >
          {starred ? "★" : "☆"}
        </IconButton>
      </Box>
    </Box>
  );
}
