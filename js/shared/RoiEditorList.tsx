/**
 * Shared selected-ROI controls + ROI list used by Show2D and Show3D.
 */
import Box from "@mui/material/Box";
import Button from "@mui/material/Button";
import MenuItem from "@mui/material/MenuItem";
import Select from "@mui/material/Select";
import Typography from "@mui/material/Typography";
import Slider from "./Slider";
import { sliderStyles, SPACING, typography } from "../controlStyles";
import type { ThemeColors } from "../theme";

export interface RoiEditorItem {
  row: number;
  col: number;
  shape: string;
  radius: number;
  radius_inner: number;
  width: number;
  height: number;
  color: string;
  line_width: number;
  highlight: boolean;
}

const ROI_SHAPES = ["square", "rectangle", "circle", "annular"] as const;

export interface RoiEditorListProps<T extends RoiEditorItem> {
  roiList: readonly T[];
  roiSelectedIdx: number;
  selectedRoi: T | null | undefined;
  width: number;
  height: number;
  palette: readonly string[];
  themeColors: ThemeColors & { accentGreen?: string };
  compactButtonSx: Record<string, unknown>;
  selectSx: Record<string, unknown>;
  menuProps: Record<string, unknown>;
  /** Show inline Focus toggle inside the selected-ROI detail row (Show2D). */
  showInlineFocus?: boolean;
  /** Round coordinates in the list label (Show3D). */
  roundCoords?: boolean;
  labelColor?: string;
  onSelectRoi: (index: number) => void;
  onUpdateSelected: (updates: Partial<T>) => void;
  onDeleteSelected: () => void;
  onSetRoiList: (next: T[]) => void;
}

export function RoiEditorList<T extends RoiEditorItem>({
  roiList,
  roiSelectedIdx,
  selectedRoi,
  width,
  height,
  palette,
  themeColors,
  compactButtonSx,
  selectSx,
  menuProps,
  showInlineFocus = false,
  roundCoords = false,
  labelColor,
  onSelectRoi,
  onUpdateSelected,
  onDeleteSelected,
  onSetRoiList,
}: RoiEditorListProps<T>) {
  const focusColor = themeColors.accentGreen ?? themeColors.accent;
  const labelSx = labelColor ? { ...typography.label, fontSize: 10, color: labelColor } : { ...typography.label, fontSize: 10 };
  return (
    <>
      {selectedRoi && (
        <Box sx={{ display: "flex", alignItems: "center", flexWrap: "wrap", gap: `${SPACING.SM}px`, borderTop: `1px solid ${themeColors.border}`, pt: `${SPACING.XS}px` }}>
          <Typography sx={{ ...typography.label, fontSize: 10, color: selectedRoi.color }}>
            #{roiSelectedIdx + 1}/{roiList.length}
          </Typography>
          <Select
            size="small"
            value={selectedRoi.shape || "circle"}
            onChange={(e) => onUpdateSelected({ shape: String(e.target.value) } as Partial<T>)}
            inputProps={{ "aria-label": "Selected ROI shape" }}
            MenuProps={menuProps}
            sx={{ ...selectSx, minWidth: 85, fontSize: 10 }}
          >
            {ROI_SHAPES.map((shape) => (
              <MenuItem key={shape} value={shape}>{shape.charAt(0).toUpperCase() + shape.slice(1)}</MenuItem>
            ))}
          </Select>
          {selectedRoi.shape === "rectangle" && (
            <>
              <Typography sx={labelSx}>W</Typography>
              <Slider aria-label="ROI width" value={selectedRoi.width} min={5} max={width} onChange={(_, v) => onUpdateSelected({ width: v as number } as Partial<T>)} size="small" sx={{ ...sliderStyles.small, width: 40 }} valueLabelDisplay="auto" />
              <Typography sx={labelSx}>H</Typography>
              <Slider aria-label="ROI height" value={selectedRoi.height} min={5} max={height} onChange={(_, v) => onUpdateSelected({ height: v as number } as Partial<T>)} size="small" sx={{ ...sliderStyles.small, width: 40 }} valueLabelDisplay="auto" />
            </>
          )}
          {selectedRoi.shape === "annular" && (
            <>
              <Typography sx={labelSx}>Inner</Typography>
              <Slider aria-label="Annular ROI inner radius" value={selectedRoi.radius_inner} min={1} max={Math.max(2, selectedRoi.radius - 1)} onChange={(_, v) => onUpdateSelected({ radius_inner: v as number } as Partial<T>)} size="small" sx={{ ...sliderStyles.small, width: 40 }} valueLabelDisplay="auto" />
              <Typography sx={labelSx}>Outer</Typography>
              <Slider aria-label="Annular ROI outer radius" value={selectedRoi.radius} min={selectedRoi.radius_inner + 1} max={Math.max(width, height)} onChange={(_, v) => onUpdateSelected({ radius: v as number } as Partial<T>)} size="small" sx={{ ...sliderStyles.small, width: 40 }} valueLabelDisplay="auto" />
            </>
          )}
          {selectedRoi.shape !== "rectangle" && selectedRoi.shape !== "annular" && (
            <>
              <Typography sx={labelSx}>Size</Typography>
              <Slider aria-label="ROI radius" value={selectedRoi.radius} min={5} max={Math.max(width, height)} onChange={(_, v) => onUpdateSelected({ radius: v as number } as Partial<T>)} size="small" sx={{ ...sliderStyles.small, width: 50 }} valueLabelDisplay="auto" />
            </>
          )}
          <Box sx={{ display: "flex", gap: "2px" }}>
            {palette.map((c) => (
              <Box
                key={c}
                onClick={() => onUpdateSelected({ color: c } as Partial<T>)}
                sx={{ width: 12, height: 12, bgcolor: c, cursor: "pointer", border: c === selectedRoi.color ? `2px solid ${themeColors.text}` : "1px solid transparent", "&:hover": { opacity: 0.8 } }}
              />
            ))}
          </Box>
          <Typography sx={labelSx}>Border</Typography>
          <Slider aria-label="ROI border line width" value={selectedRoi.line_width} min={1} max={6} step={1} onChange={(_, v) => onUpdateSelected({ line_width: v as number } as Partial<T>)} size="small" sx={{ ...sliderStyles.small, width: 30 }} valueLabelDisplay="auto" />
          {showInlineFocus && (
            <Box
              onClick={() => onUpdateSelected({ highlight: !selectedRoi.highlight } as Partial<T>)}
              sx={{ cursor: "pointer", fontSize: 10, color: selectedRoi.highlight ? focusColor : themeColors.textMuted, "&:hover": { opacity: 0.8 } }}
              title="Focus (dim outside)"
            >
              {selectedRoi.highlight ? "\u25C9 Focus" : "\u25CB Focus"}
            </Box>
          )}
          <Button size="small" sx={{ ...compactButtonSx, fontSize: 9, minWidth: 20, color: "#ef5350" }} onClick={onDeleteSelected} aria-label="Delete selected ROI">&times;</Button>
        </Box>
      )}
      {roiList.length > 0 && (
        <Box sx={{ display: "flex", flexDirection: "column", borderTop: `1px solid ${themeColors.border}`, pt: `${SPACING.XS}px` }}>
          {roiList.map((roi, i) => {
            const c = roi.color || palette[i % palette.length];
            const isSelected = i === roiSelectedIdx;
            const shapeLabel = roi.shape === "rectangle" ? `${roi.width}×${roi.height}` : roi.shape === "annular" ? `r${roi.radius_inner}-${roi.radius}` : `r${roi.radius}`;
            const rowVal = roundCoords ? Math.round(roi.row) : roi.row;
            const colVal = roundCoords ? Math.round(roi.col) : roi.col;
            return (
              <Box key={i} onClick={() => onSelectRoi(i)} sx={{ display: "flex", alignItems: "center", gap: "3px", lineHeight: 1.6, cursor: "pointer", "&:hover .roi-delete": { opacity: 1 } }}>
                <Box sx={{ width: 8, height: 8, borderRadius: roi.shape === "square" || roi.shape === "rectangle" ? 0 : "50%", bgcolor: c, border: isSelected ? "2px solid #fff" : "1px solid transparent", flexShrink: 0 }} />
                <Typography component="span" sx={{ fontSize: 10, fontVariantNumeric: "tabular-nums", color: isSelected ? themeColors.text : themeColors.textMuted, fontWeight: isSelected ? "bold" : "normal" }}>
                  <Box component="span" sx={{ color: c }}>{i + 1}</Box>{" "}
                  {roi.shape} ({rowVal}, {colVal}) {shapeLabel}
                </Typography>
                <Box
                  onClick={(e) => {
                    e.stopPropagation();
                    onSetRoiList(roiList.map((r, j) => ({ ...r, highlight: j === i ? !r.highlight : false })));
                  }}
                  sx={{ cursor: "pointer", fontSize: 10, color: roi.highlight ? focusColor : themeColors.textMuted, lineHeight: 1, opacity: roi.highlight ? 1 : 0.5, "&:hover": { opacity: 1 } }}
                  title="Focus (dim outside)"
                >
                  {roi.highlight ? "\u25C9" : "\u25CB"}
                </Box>
                <Box
                  className="roi-delete"
                  onClick={(e) => {
                    e.stopPropagation();
                    const next = roiList.filter((_, j) => j !== i);
                    onSetRoiList(next);
                    onSelectRoi(next.length > 0 ? Math.min(roiSelectedIdx, next.length - 1) : -1);
                  }}
                  sx={{ opacity: 0, cursor: "pointer", fontSize: 10, color: themeColors.textMuted, ml: 0.5, lineHeight: 1, "&:hover": { color: "#f44336" } }}
                >
                  &times;
                </Box>
              </Box>
            );
          })}
        </Box>
      )}
    </>
  );
}
