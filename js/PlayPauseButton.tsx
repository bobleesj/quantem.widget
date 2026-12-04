import { IconButton } from "@mui/material";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import PauseIcon from "@mui/icons-material/Pause";

/** Shared play/pause button with keyboard and accessible labels. */
export function PlayPauseButton({
  playing,
  onToggle,
  color,
  disabled = false,
  label,
  title,
  iconSize = 18,
  sx,
}: {
  playing: boolean;
  onToggle: () => void;
  color: string;
  disabled?: boolean;
  label?: string;
  title?: string;
  iconSize?: number;
  sx?: Record<string, unknown>;
}) {
  return (
    <IconButton
      size="small"
      onClick={onToggle}
      disabled={disabled}
      sx={{ color, p: 0.25, borderRadius: 0, ...sx }}
      aria-label={label ?? (playing ? "Pause playback" : "Play")}
      title={title ?? (playing ? "Pause (Space)" : "Play (Space)")}
    >
      {playing ? (
        <PauseIcon sx={{ fontSize: iconSize }} />
      ) : (
        <PlayArrowIcon sx={{ fontSize: iconSize }} />
      )}
    </IconButton>
  );
}
