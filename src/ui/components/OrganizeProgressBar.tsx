import React from 'react';
import { Box, Text } from 'ink';
import { OrganizationProgressState } from '../../types/index.js';
import { truncateMiddle } from '../hooks/useTerminalSize.js';

export const ORGANIZE_PROGRESS_BAR_HEIGHT = 4;

export interface OrganizeProgressBarProps {
  progress: OrganizationProgressState;
  columns: number;
}

/**
 * Renders an ASCII progress bar string of length `barWidth` for `completed / total`.
 */
export function formatAsciiProgressBar(
  completed: number,
  total: number,
  barWidth = 20
): { bar: string; percent: number } {
  const safeTotal = Math.max(1, total);
  const ratio = total <= 0 ? 1 : Math.max(0, Math.min(1, completed / safeTotal));
  const percent = Math.round(ratio * 100);
  const filled = Math.round(ratio * barWidth);
  const empty = Math.max(0, barWidth - filled);
  return {
    bar: `${'█'.repeat(filled)}${'░'.repeat(empty)}`,
    percent,
  };
}

export const OrganizeProgressBar: React.FC<OrganizeProgressBarProps> = ({
  progress,
  columns,
}) => {
  const innerWidth = Math.max(30, columns - 4);
  const barWidth = Math.min(24, Math.max(10, Math.floor(innerWidth * 0.22)));
  const { bar, percent } = formatAsciiProgressBar(
    progress.completedFiles,
    progress.totalFiles,
    barWidth
  );

  const isPaused = progress.status === 'paused';
  const isCleaning = progress.status === 'cleaning-dirs';
  const borderColor = isPaused ? 'yellow' : isCleaning ? 'magenta' : 'cyan';

  const statusLabel = isPaused
    ? '⏸ PAUSED (between files)'
    : isCleaning
    ? '🧹 Cleaning folders…'
    : '⏳ Organizing Files…';

  const detailLine = isCleaning
    ? 'Pruning empty source directories left after moving files...'
    : progress.currentFile && progress.currentDest
    ? `${isPaused ? 'Next / Paused at' : 'Moving'}: ${truncateMiddle(
        progress.currentFile,
        Math.max(14, Math.floor((innerWidth - 24) / 2))
      )} → ${truncateMiddle(
        progress.currentDest,
        Math.max(14, Math.floor((innerWidth - 24) / 2))
      )}`
    : `Moved ${progress.movedCount} of ${progress.totalFiles} file(s)...`;

  return (
    <Box
      borderStyle="round"
      borderColor={borderColor}
      paddingX={1}
      flexDirection="column"
      width={Math.max(36, columns - 2)}
      height={ORGANIZE_PROGRESS_BAR_HEIGHT}
      flexShrink={0}
      overflowX="hidden"
    >
      <Box justifyContent="space-between" width={innerWidth} overflowX="hidden">
        <Box gap={1} overflowX="hidden">
          <Text bold color={borderColor} wrap="truncate-end">
            {statusLabel}
          </Text>
          <Text color="green" bold wrap="truncate-end">
            [{bar}] {progress.completedFiles}/{progress.totalFiles} ({percent}%)
          </Text>
          {progress.errorCount > 0 && (
            <Text color="red" bold wrap="truncate-end">
              Errors: {progress.errorCount}
            </Text>
          )}
        </Box>
        <Box flexShrink={0}>
          <Text color="gray" wrap="truncate-end">
            [p] {isPaused ? 'Continue' : 'Pause'} │ [c] Cancel
          </Text>
        </Box>
      </Box>

      <Box width={innerWidth} overflowX="hidden">
        <Text color={isPaused ? 'yellow' : 'white'} wrap="truncate-end">
          {detailLine}
        </Text>
      </Box>
    </Box>
  );
};
