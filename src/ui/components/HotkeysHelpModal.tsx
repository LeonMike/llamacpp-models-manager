import React, { createContext, useContext, useMemo, useState } from 'react';
import { Box, Text, useInput } from 'ink';
import { ModelListHotkeys } from '../../types/index.js';
import { resolveModelListHotkeys } from '../../core/model-tester.js';
import {
  computeScrollWindow,
  isNarrowTerminal,
  truncateMiddle,
} from '../hooks/useTerminalSize.js';

export type HelpContextId =
  | 'models-list'
  | 'model-editor'
  | 'model-editor-custom'
  | 'model-profiles'
  | 'common-config'
  | 'common-config-custom'
  | 'scan-organize'
  | 'app-settings'
  | 'llama-serve';

export interface HotkeyHelpItem {
  key: string;
  description: string;
}

export interface HotkeyHelpSection {
  heading: string;
  items: HotkeyHelpItem[];
}

export interface HotkeysHelpSpec {
  contextId: HelpContextId;
  title: string;
  subtitle: string;
  sections: HotkeyHelpSection[];
}

/**
 * Lightweight context so nested views can pause their `useInput` handlers
 * while the global `?` Hotkeys Help modal is open, and report sub-screen help context.
 */
export interface HelpOverlayContextValue {
  isHelpOpen: boolean;
  setSubHelpContext: (ctx: HelpContextId | null) => void;
}

export const HelpOverlayContext = createContext<HelpOverlayContextValue>({
  isHelpOpen: false,
  setSubHelpContext: () => {},
});

export function useIsHelpModalOpen(): boolean {
  return useContext(HelpOverlayContext).isHelpOpen;
}

export function useReportHelpContext(contextId: HelpContextId | null): void {
  const { setSubHelpContext } = useContext(HelpOverlayContext);
  React.useEffect(() => {
    setSubHelpContext(contextId);
    return () => {
      setSubHelpContext(null);
    };
  }, [contextId, setSubHelpContext]);
}

const GLOBAL_HOTKEYS_SECTION: HotkeyHelpSection = {
  heading: 'Global Navigation & Actions',
  items: [
    { key: '?', description: 'Open or close this context-sensitive Hotkeys Help modal' },
    { key: 'Tab / Shift+Tab', description: 'Switch to next / previous top-level tab' },
    { key: '1 – 5', description: 'Jump directly to tabs 1–5 (when at top-level view)' },
    { key: 'Ctrl+S', description: 'Save active preset INI, .all_configs_available.ini & app settings' },
    { key: 'q', description: 'Go back from sub-screen, or quit app from top-level view' },
  ],
};

/**
 * Returns the exact set of available hotkeys and short explanations
 * tailored to the specific view/sub-screen the user is currently in.
 */
export function getHotkeysHelpForContext(
  contextId: HelpContextId,
  customListHotkeys?: Partial<ModelListHotkeys>
): HotkeysHelpSpec {
  const hk = resolveModelListHotkeys(customListHotkeys);

  switch (contextId) {
    case 'models-list':
      return {
        contextId,
        title: 'Models Config (Tab 1)',
        subtitle: 'Browse models, toggle export, mix vision/MTP profiles, and run tests',
        sections: [
          {
            heading: 'Models List Controls',
            items: [
              { key: '↑ / ↓', description: 'Move selection up or down through models and configs' },
              { key: 'Space / ← / →', description: 'Expand or collapse a model group to view its configurations' },
              { key: hk.expandAll, description: 'Expand or collapse all model groups at once' },
              { key: `Enter / ${hk.edit}`, description: 'Open the parameter editor for the selected model/config' },
              { key: hk.mixProfiles, description: 'Open Mixture Profiles Builder (Base, +Vision, +MTP, custom)' },
              { key: hk.toggleExport, description: 'Toggle whether the selected model or config is exported to preset' },
              { key: 'I (Shift+I)', description: 'Open floating GGUF Model Info modal (context, layers, KV cache)' },
              { key: hk.cycleDetailMode, description: 'Cycle detail density (Names → Configs → Full with speed)' },
              { key: hk.testModel, description: 'Test selected model (all its configs) or single config via llama cli' },
              { key: hk.testChild, description: 'From a child config row, test all configs of its parent model' },
              { key: hk.testAll, description: 'Sequentially test ALL models and all configurations' },
              { key: hk.filter, description: 'Focus search filter bar (Esc/q clears active filter)' },
              { key: hk.deleteSection, description: 'Delete the selected configuration section from preset' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'model-editor':
      return {
        contextId,
        title: 'Model Configuration Editor',
        subtitle: 'Configure per-model parameters, override [*] defaults, or disable flags',
        sections: [
          {
            heading: 'Parameter Editor Controls',
            items: [
              { key: '← / → or [ / ]', description: 'Switch category tabs (Core, Hardware, MoE, Sampling, Chat, Draft, Custom)' },
              { key: '↑ / ↓', description: 'Select a parameter field' },
              { key: 'Enter / e', description: 'Edit the selected parameter value in the bottom bar' },
              { key: 'Space', description: 'Toggle boolean parameter (true / false)' },
              { key: 'x / Delete', description: 'Clear local override (revert to inheriting [*] global default)' },
              { key: 'd', description: 'Completely disable parameter (omits it even if set in [*])' },
              { key: 'i', description: 'Open floating GGUF Model Info modal (limits, KV cache, draft type)' },
              { key: 't', description: 'Test this exact configuration live using llama cli' },
              { key: 'Esc / q / b', description: 'Return to the Models Config list' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'model-editor-custom':
      return {
        contextId,
        title: 'Model Editor — Custom Flags',
        subtitle: 'Add, override, or disable arbitrary llama.cpp key=value and toggle flags',
        sections: [
          {
            heading: 'Custom Flags Controls',
            items: [
              { key: '← / → or [ / ]', description: 'Switch to another parameter category tab' },
              { key: '↑ / ↓', description: 'Select a custom flag (own or inherited from [*])' },
              { key: 'a', description: 'Add a new custom key=value or valueless toggle flag' },
              { key: 'Enter / e', description: 'Edit selected flag (or locally override an inherited [*] flag)' },
              { key: 'Space', description: 'Switch an own flag between key=value and valueless toggle flag' },
              { key: 'd / Delete', description: 'Delete an own flag, or toggle Disable on an inherited [*] flag' },
              { key: 'x', description: 'Completely disable flag (skips even if defined in [*])' },
              { key: 'i', description: 'Open floating GGUF Model Info modal' },
              { key: 't', description: 'Test this model configuration live using llama cli' },
              { key: 'Esc / q / b', description: 'Return to the Models Config list' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'model-profiles':
      return {
        contextId,
        title: 'Model Mixture Profiles Builder',
        subtitle: 'Enable/disable Base, +Vision (mmproj), +MTP (model-draft), or custom profiles',
        sections: [
          {
            heading: 'Profiles Builder Controls',
            items: [
              { key: '↑ / ↓', description: 'Navigate available combination slots and custom profiles' },
              { key: 'Space', description: 'Enable or disable the selected mixture slot' },
              { key: 'Enter / e', description: 'Open the parameter editor for the selected profile' },
              { key: 'n / a', description: 'Create a new custom-named profile for this model' },
              { key: 'r', description: 'Rename the selected configuration section' },
              { key: 't', description: 'Sequentially test all configurations of this model' },
              { key: 'Esc / q / b', description: 'Return to the Models Config list' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'common-config':
      return {
        contextId,
        title: '[*] Global Common Settings (Tab 2)',
        subtitle: 'Define shared defaults inherited by all model configurations',
        sections: [
          {
            heading: 'Common Settings Controls',
            items: [
              { key: '↑ / ↓', description: 'Select a global [*] parameter' },
              { key: 'Enter / e', description: 'Edit the selected parameter in the bottom bar' },
              { key: 'Space', description: 'Toggle boolean parameter (true / false)' },
              { key: 'x / Delete', description: 'Clear / unset the selected global parameter' },
              { key: 'c', description: 'Switch to [*] Custom Flags editor' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'common-config-custom':
      return {
        contextId,
        title: '[*] Common Settings — Custom Flags',
        subtitle: 'Manage arbitrary global flags inherited by all models',
        sections: [
          {
            heading: 'Global Custom Flags Controls',
            items: [
              { key: '↑ / ↓', description: 'Select a custom global flag' },
              { key: 'a', description: 'Add a new global key=value or valueless toggle flag' },
              { key: 'Enter / e', description: 'Edit the selected flag value or toggle flag name' },
              { key: 'Space', description: 'Switch flag between key=value and valueless toggle flag' },
              { key: 'd / Delete', description: 'Delete the selected global custom flag' },
              { key: 'c / Esc / q', description: 'Return to standard [*] Common Settings' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'scan-organize':
      return {
        contextId,
        title: 'Scan & Organize Models (Tab 3)',
        subtitle: 'Inspect GGUF files, preview folder moves, manage faulty files, and organize in-place',
        sections: [
          {
            heading: 'Scan & Organize Controls',
            items: [
              { key: '↑ / ↓', description: 'Navigate model groups, files, or planned move operations' },
              { key: 'Space / ← / →', description: 'Expand or collapse a model group to inspect quants, mmproj & mtp' },
              { key: 'a', description: 'Expand or collapse all model groups' },
              { key: 'p', description: 'Toggle between Model Groups and Organization Dry-Run Preview' },
              { key: 's / x', description: 'Skip or include selected model group, variant, file, or move step' },
              { key: 'S (Shift+S)', description: 'Skip all or include all pending organization moves' },
              { key: 'o', description: 'Execute in-place directory organization (with confirmation)' },
              { key: 'f', description: 'Toggle Faulty / Corrupted GGUF Files view' },
              { key: 'd / Delete', description: 'Delete selected model group, variant, or file from disk' },
              { key: 'D (Shift+D)', description: 'In Faulty Files view, delete all faulty/corrupted files at once' },
              { key: 'r', description: 'Rescan the models directory and refresh GGUF headers' },
              { key: 'p / c (running)', description: 'Pause/Continue (p) or Cancel (c) an active organization job' },
              { key: 'Esc / q / b', description: 'Return from Preview or Faulty Files sub-view to Model Groups' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'app-settings':
      return {
        contextId,
        title: 'Test & App Settings (Tab 4)',
        subtitle: 'Configure llama cli testing, llama serve host/port, visibility, and hotkeys',
        sections: [
          {
            heading: 'App Settings Controls',
            items: [
              { key: '↑ / ↓', description: 'Select a setting or hotkey entry' },
              { key: 'Enter / e', description: 'Edit the selected setting, or cycle visibility / toggle boolean' },
              { key: 'Space', description: 'Cycle detail visibility mode or toggle boolean setting' },
              { key: 'r', description: 'Reset all test, server, and hotkey settings to defaults' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };

    case 'llama-serve':
      return {
        contextId,
        title: 'llama serve Runner & Logs (Tab 5)',
        subtitle: 'Start, stop, restart, and monitor llama serve using the exported preset file',
        sections: [
          {
            heading: 'Server & Log Controls',
            items: [
              { key: 's / Enter', description: 'Start llama serve (or stop it if currently running)' },
              { key: 'r', description: 'Restart llama serve to reload saved preset changes' },
              { key: 'v', description: 'Toggle log verbosity between Minimal and All output' },
              { key: 'c', description: 'Clear the server log buffer' },
              { key: '↑ / ↓', description: 'Scroll server logs line by line (pauses auto-follow)' },
              { key: 'PgUp / PgDn', description: 'Scroll server logs by one page' },
              { key: 'g / G', description: 'Jump to top (g) or bottom with live auto-follow (G)' },
            ],
          },
          GLOBAL_HOTKEYS_SECTION,
        ],
      };
  }
}

export interface HotkeysHelpModalProps {
  contextId: HelpContextId;
  customListHotkeys?: Partial<ModelListHotkeys>;
  contentHeight: number;
  columns: number;
  onClose: () => void;
}

type FlatHelpRow =
  | { kind: 'section'; text: string }
  | { kind: 'item'; keyLabel: string; description: string };

export const HotkeysHelpModal: React.FC<HotkeysHelpModalProps> = ({
  contextId,
  customListHotkeys,
  contentHeight,
  columns,
  onClose,
}) => {
  const [scrollIndex, setScrollIndex] = useState(0);
  const spec = useMemo(
    () => getHotkeysHelpForContext(contextId, customListHotkeys),
    [contextId, customListHotkeys]
  );

  const flatRows = useMemo<FlatHelpRow[]>(() => {
    const out: FlatHelpRow[] = [];
    for (const sec of spec.sections) {
      out.push({ kind: 'section', text: sec.heading });
      for (const item of sec.items) {
        out.push({ kind: 'item', keyLabel: item.key, description: item.description });
      }
    }
    return out;
  }, [spec]);

  const modalWidth = Math.min(Math.max(48, columns - 6), 102);
  const modalInnerWidth = Math.max(36, modalWidth - 4);
  const modalMaxHeight = Math.max(8, contentHeight - 2);
  const maxBodyRows = Math.max(3, modalMaxHeight - 7);

  useInput((input, key) => {
    if (key.escape || input === '?' || input === 'q' || input === 'b' || key.return) {
      onClose();
      return;
    }
    if (key.upArrow) {
      setScrollIndex((prev) => Math.max(0, prev - 1));
    } else if (key.downArrow) {
      setScrollIndex((prev) => Math.min(Math.max(0, flatRows.length - 1), prev + 1));
    } else if (key.pageUp) {
      setScrollIndex((prev) => Math.max(0, prev - Math.max(3, Math.floor(maxBodyRows / 2))));
    } else if (key.pageDown) {
      setScrollIndex((prev) =>
        Math.min(Math.max(0, flatRows.length - 1), prev + Math.max(3, Math.floor(maxBodyRows / 2)))
      );
    } else if (input === 'g') {
      setScrollIndex(0);
    } else if (input === 'G') {
      setScrollIndex(Math.max(0, flatRows.length - 1));
    }
  });

  const safeScrollIdx = Math.min(scrollIndex, Math.max(0, flatRows.length - 1));
  const win = computeScrollWindow(flatRows.length, safeScrollIdx, maxBodyRows);
  const visibleRows = flatRows.slice(win.startIndex, win.endIndex);
  const keyColWidth = Math.min(20, Math.max(14, Math.floor(modalInnerWidth * 0.24)));

  return (
    <Box
      width={columns}
      height={contentHeight}
      alignItems="center"
      justifyContent="center"
      overflowY="hidden"
      overflowX="hidden"
    >
      <Box
        width={modalWidth}
        flexDirection="column"
        borderStyle="double"
        borderColor="yellow"
        paddingX={1}
        overflowY="hidden"
        overflowX="hidden"
      >
        {/* Modal Header */}
        <Box justifyContent="space-between" width={modalInnerWidth} overflowX="hidden">
          <Text bold color="yellow" wrap="truncate-end">
            ? Hotkeys Help — {truncateMiddle(spec.title, Math.max(16, modalInnerWidth - 32))}
          </Text>
          {!isNarrowTerminal(columns) && (
            <Box flexShrink={0}>
              <Text bold color="cyan">
                [?/Esc/q] Close
              </Text>
            </Box>
          )}
        </Box>

        <Box width={modalInnerWidth} overflowX="hidden">
          <Text color="gray" italic wrap="truncate-end">
            {spec.subtitle}
          </Text>
        </Box>

        <Box width={modalInnerWidth} overflowX="hidden">
          <Text color="gray" wrap="truncate-end">
            {'─'.repeat(modalInnerWidth)}
          </Text>
        </Box>

        {win.hasMoreAbove && (
          <Text color="gray" dimColor wrap="truncate-end">
            ↑ ({win.startIndex} more line(s) above)
          </Text>
        )}

        {/* Modal Body */}
        {visibleRows.map((row, idx) => {
          const globalIdx = win.startIndex + idx;
          if (row.kind === 'section') {
            return (
              <Box key={`hsec-${globalIdx}`} width={modalInnerWidth} overflowX="hidden">
                <Text bold underline color="cyan" wrap="truncate-end">
                  ▸ {row.text}
                </Text>
              </Box>
            );
          }

          const descMaxWidth = Math.max(14, modalInnerWidth - keyColWidth - 3);
          return (
            <Box key={`hrow-${globalIdx}`} width={modalInnerWidth} overflowX="hidden">
              <Box width={keyColWidth} flexShrink={0} overflowX="hidden">
                <Text bold color="yellow" wrap="truncate-end">
                  {'  '}[{row.keyLabel}]
                </Text>
              </Box>
              <Text color="gray"> </Text>
              <Box flexGrow={1} overflowX="hidden">
                <Text color="white" wrap="truncate-end">
                  {truncateMiddle(row.description, descMaxWidth)}
                </Text>
              </Box>
            </Box>
          );
        })}

        {win.hasMoreBelow && (
          <Text color="gray" dimColor wrap="truncate-end">
            ↓ ({flatRows.length - win.endIndex} more line(s) below)
          </Text>
        )}

        <Box width={modalInnerWidth} overflowX="hidden">
          <Text color="gray" wrap="truncate-end">
            {'─'.repeat(modalInnerWidth)}
          </Text>
        </Box>

        {/* Modal Footer */}
        <Box justifyContent="space-between" width={modalInnerWidth} overflowX="hidden">
          <Text color="gray" wrap="truncate-end">
            [↑/↓] Scroll ({safeScrollIdx + 1}/{flatRows.length}) │ [PgUp/PgDn] Page │ [g/G] Top/Bottom
          </Text>
          <Text color="cyan" bold wrap="truncate-end">
            [?/Esc/q] Close
          </Text>
        </Box>
      </Box>
    </Box>
  );
};
