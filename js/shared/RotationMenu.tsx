/**
 * Shared Rotate toggle + Angle/Scope menu items for Show2D and Show3D View menus.
 * Returns a plain array (never a Fragment) so MUI `<Menu>` accepts it without warnings.
 */
import Box from "@mui/material/Box";
import MenuItem from "@mui/material/MenuItem";
import Select from "@mui/material/Select";
import Switch from "@mui/material/Switch";
import Typography from "@mui/material/Typography";
import { switchStyles } from "../controlStyles";
import type { ThemeColors } from "../theme";

export interface RotationMenuItemsOptions {
  rotationActive: boolean;
  showRotationSettings: boolean;
  onToggleRotationSettings: (open: boolean) => void;
  onClearRotations: () => void;
  angleDeg: number;
  onChangeAngleTurns: (turns: number) => void;
  showScope: boolean;
  scope: string;
  scopeOptions: readonly { value: string; label: string }[];
  onChangeScope: (scope: string) => void;
  scopeHint: string;
  themeColors: ThemeColors;
  selectSx: Record<string, unknown>;
  menuProps: Record<string, unknown>;
  minWidth?: number;
}

export function rotationMenuItems({
  rotationActive,
  showRotationSettings,
  onToggleRotationSettings,
  onClearRotations,
  angleDeg,
  onChangeAngleTurns,
  showScope,
  scope,
  scopeOptions,
  onChangeScope,
  scopeHint,
  themeColors,
  selectSx,
  menuProps,
  minWidth = 250,
}: RotationMenuItemsOptions) {
  const open = rotationActive || showRotationSettings;
  const items = [
    <MenuItem
      key="rotate-toggle"
      dense
      onClick={() => {
        if (rotationActive) onClearRotations();
        else onToggleRotationSettings(!showRotationSettings);
      }}
      sx={{ fontSize: 12, gap: 1, color: open ? themeColors.accent : themeColors.text }}
    >
      <Typography sx={{ flex: 1, fontSize: 12, color: "inherit" }} title="Display-only orientation review. Turn on to choose angle and scope.">
        Rotate
      </Typography>
      <Switch
        checked={open}
        onClick={(event) => event.stopPropagation()}
        onChange={(event) => {
          if (event.target.checked) onToggleRotationSettings(true);
          else onClearRotations();
        }}
        size="small"
        sx={switchStyles.small}
        slotProps={{ input: { "aria-label": "Toggle rotation settings" } }}
      />
    </MenuItem>,
  ];
  if (open) {
    items.push(
      <Box
        key="rotate-settings"
        onClick={(event) => event.stopPropagation()}
        sx={{
          px: 1.5,
          pb: 1,
          minWidth,
          display: "grid",
          gridTemplateColumns: "auto 1fr",
          gap: 0.75,
          alignItems: "center",
        }}
      >
        <Typography sx={{ fontSize: 12, color: themeColors.textMuted }}>Angle</Typography>
        <Select
          value={String(angleDeg)}
          onChange={(event) => onChangeAngleTurns(Number(event.target.value) / 90)}
          size="small"
          sx={{ ...selectSx, minWidth: 92 }}
          MenuProps={menuProps}
          inputProps={{ "aria-label": "Display rotation" }}
          title="Display-only rotation; raw data coordinates stay unchanged"
        >
          <MenuItem value="0">0°</MenuItem>
          <MenuItem value="90">90°</MenuItem>
          <MenuItem value="180">180°</MenuItem>
          <MenuItem value="270">270°</MenuItem>
        </Select>
        {showScope && (
          <>
            <Typography sx={{ fontSize: 12, color: themeColors.textMuted }}>Scope</Typography>
            <Select
              value={scope}
              onChange={(event) => onChangeScope(String(event.target.value))}
              size="small"
              sx={{ ...selectSx, minWidth: 92 }}
              MenuProps={menuProps}
              inputProps={{ "aria-label": "Rotation scope" }}
            >
              {scopeOptions.map((opt) => (
                <MenuItem key={opt.value} value={opt.value}>{opt.label}</MenuItem>
              ))}
            </Select>
          </>
        )}
        <Typography sx={{ gridColumn: "1 / -1", fontSize: 10, color: themeColors.textMuted }}>
          {scopeHint}
        </Typography>
      </Box>,
    );
  }
  return items;
}
