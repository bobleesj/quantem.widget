/**
 * Shared "Panels" visibility / selection / order menu used by Show2D and Show3D.
 */
import type * as React from "react";
import Button from "@mui/material/Button";
import Menu from "@mui/material/Menu";
import MenuItem from "@mui/material/MenuItem";
import Typography from "@mui/material/Typography";
import DragIndicatorIcon from "@mui/icons-material/DragIndicator";
import VisibilityIcon from "@mui/icons-material/Visibility";
import VisibilityOffIcon from "@mui/icons-material/VisibilityOff";
import type { ThemeColors } from "../theme";

export interface PanelVisibilityMenuProps {
  menuId: string;
  anchorEl: HTMLElement | null;
  onOpen: (el: HTMLElement) => void;
  onClose: () => void;
  allCurrentPanelsVisible: boolean;
  visiblePanelCount: number;
  panelMenuTotal: number;
  orderedPanels: readonly number[];
  hiddenPanelSet: ReadonlySet<number>;
  selectedVisiblePanels: readonly number[];
  showResetOrder: boolean;
  panelOrderLength: number;
  panelTitleContent: (panel: number) => React.ReactNode;
  onTogglePanelHidden: (panel: number, hidden: boolean) => void;
  onShowAllPanels: () => void;
  onHideSelectedPanels: () => void;
  onClearSelection: () => void;
  onResetOrder: () => void;
  themeColors: ThemeColors;
  compactButtonSx: Record<string, unknown>;
  menuProps: { sx?: Record<string, unknown>; slotProps?: Record<string, unknown>; [key: string]: unknown };
}

export function PanelVisibilityMenu({
  menuId,
  anchorEl,
  onOpen,
  onClose,
  allCurrentPanelsVisible,
  visiblePanelCount,
  panelMenuTotal,
  orderedPanels,
  hiddenPanelSet,
  selectedVisiblePanels,
  showResetOrder,
  panelOrderLength,
  panelTitleContent,
  onTogglePanelHidden,
  onShowAllPanels,
  onHideSelectedPanels,
  onClearSelection,
  onResetOrder,
  themeColors,
  compactButtonSx,
  menuProps,
}: PanelVisibilityMenuProps) {
  const selectedCount = selectedVisiblePanels.length;
  return (
    <>
      <Button
        size="small"
        sx={{ ...compactButtonSx, "& .MuiButton-startIcon": { mr: 0.4 } }}
        startIcon={<VisibilityIcon sx={{ fontSize: 14 }} />}
        onClick={(e) => onOpen(e.currentTarget)}
        aria-label="Choose visible panels"
        aria-controls={anchorEl ? menuId : undefined}
        aria-expanded={anchorEl ? "true" : undefined}
        aria-haspopup="menu"
      >
        {allCurrentPanelsVisible ? "Panels" : `Panels ${visiblePanelCount}/${panelMenuTotal}`}
      </Button>
      {selectedCount > 1 && selectedCount < visiblePanelCount && (
        <Button
          size="small"
          sx={compactButtonSx}
          onClick={onHideSelectedPanels}
          aria-label={`Hide ${selectedCount} selected panels`}
          title={`Hide ${selectedCount} selected panels`}
        >
          Hide {selectedCount}
        </Button>
      )}
      <Menu
        id={menuId}
        anchorEl={anchorEl}
        open={Boolean(anchorEl)}
        onClose={onClose}
        {...menuProps}
        slotProps={{ ...(menuProps.slotProps as Record<string, unknown>), list: { "aria-label": "Panel visibility options" } }}
      >
        {orderedPanels.map((panel) => {
          const hidden = hiddenPanelSet.has(panel);
          const disabled = !hidden && visiblePanelCount <= 1;
          return (
            <MenuItem
              key={`${menuId}-${panel}`}
              dense
              disabled={disabled}
              onClick={() => onTogglePanelHidden(panel, !hidden)}
              title={disabled ? "At least one panel must remain visible" : undefined}
            >
              {hidden
                ? <VisibilityOffIcon sx={{ fontSize: 16, mr: 1, color: themeColors.textMuted }} />
                : <VisibilityIcon sx={{ fontSize: 16, mr: 1, color: themeColors.accent }} />}
              <Typography sx={{ fontSize: 11, color: disabled ? themeColors.textMuted : themeColors.text }}>
                {panelTitleContent(panel)}
              </Typography>
            </MenuItem>
          );
        })}
        <MenuItem dense disabled={hiddenPanelSet.size === 0} onClick={onShowAllPanels}>
          <VisibilityIcon sx={{ fontSize: 16, mr: 1, color: themeColors.accent }} />
          <Typography sx={{ fontSize: 11 }}>Show all panels</Typography>
        </MenuItem>
        <MenuItem
          dense
          disabled={selectedCount <= 1 || selectedCount >= visiblePanelCount}
          onClick={onHideSelectedPanels}
          title={selectedCount >= visiblePanelCount ? "At least one panel must remain visible" : undefined}
        >
          <VisibilityOffIcon sx={{ fontSize: 16, mr: 1, color: themeColors.accent }} />
          <Typography sx={{ fontSize: 11 }}>Hide selected ({selectedCount})</Typography>
        </MenuItem>
        <MenuItem dense disabled={selectedCount <= 1} onClick={onClearSelection}>
          <VisibilityIcon sx={{ fontSize: 16, mr: 1, color: themeColors.textMuted }} />
          <Typography sx={{ fontSize: 11 }}>Clear selection</Typography>
        </MenuItem>
        {showResetOrder && (
          <MenuItem dense disabled={panelOrderLength === 0} onClick={onResetOrder}>
            <DragIndicatorIcon sx={{ fontSize: 16, mr: 1, color: themeColors.accent }} />
            <Typography sx={{ fontSize: 11 }}>Reset order</Typography>
          </MenuItem>
        )}
      </Menu>
    </>
  );
}
