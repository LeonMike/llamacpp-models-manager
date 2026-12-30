import * as path from 'node:path';
import React, { useEffect, useMemo, useState } from 'react';
import { Box, Text, useInput } from 'ink';
import {
  ModelDeletionResult,
  ModelGroup,
  OrganizationPlan,
  OrganizationProgressState,
  OrganizationResult,
  QuantizedModelVariant,
  ScannedGgufFile,
  ScanResult,
} from '../../types/index.js';
import {
  applySkippedSourcePaths,
  collectGroupFilePaths,
  getPlanSourcePathsForToggle,
} from '../../core/organizer.js';
import { computeScrollWindow, truncateMiddle } from '../hooks/useTerminalSize.js';
import {
  ORGANIZE_PROGRESS_BAR_HEIGHT,
  OrganizeProgressBar,
} from './OrganizeProgressBar.js';
import { useIsHelpModalOpen } from './HotkeysHelpModal.js';

export interface ScanOrganizeViewProps {
  scanResult: ScanResult;
  plan: OrganizationPlan;
  isBusy: boolean;
  confirmBeforeDelete?: boolean;
  organizeProgress?: OrganizationProgressState | null;
  lastResult?: OrganizationResult | null;
  onClearLastResult?: () => void;
  onRescan: () => Promise<void>;
  onStartOrganize: (skippedSourcePaths: ReadonlySet<string>) => void;
  onDeleteModelFiles?: (filePaths: string[], label: string) => Promise<ModelDeletionResult>;
  onSubScreenChange?: (inSubScreen: boolean) => void;
  contentHeight: number;
  columns: number;
}

type SubView =
  | 'groups'
  | 'preview-plan'
  | 'faulty-files'
  | 'confirm-organize'
  | 'confirm-delete';

export interface PendingDeleteTarget {
  label: string;
  filePaths: string[];
  returnSubView: 'groups' | 'preview-plan' | 'faulty-files';
}

export type GroupNavRow =
  | {
      type: 'group-header';
      groupKey: string;
      group: ModelGroup;
      isExpanded: boolean;
      childCount: number;
    }
  | {
      type: 'variant';
      groupKey: string;
      group: ModelGroup;
      variant: QuantizedModelVariant;
      siblingIndex: number;
      siblingCount: number;
    }
  | {
      type: 'engram';
      groupKey: string;
      group: ModelGroup;
      variant: QuantizedModelVariant;
      file: ScannedGgufFile;
      siblingIndex: number;
      siblingCount: number;
    }
  | {
      type: 'mmproj';
      groupKey: string;
      group: ModelGroup;
      file: ScannedGgufFile;
      siblingIndex: number;
      siblingCount: number;
    }
  | {
      type: 'mtp';
      groupKey: string;
      group: ModelGroup;
      file: ScannedGgufFile;
      siblingIndex: number;
      siblingCount: number;
    };

export function getGroupKey(group: Pick<ModelGroup, 'family' | 'modelName'>): string {
  return `${group.family}::${group.modelName}`;
}

export function buildGroupNavRows(
  groups: ModelGroup[],
  expandedGroupKeys: ReadonlySet<string>
): GroupNavRow[] {
  const rows: GroupNavRow[] = [];
  for (const group of groups) {
    const groupKey = getGroupKey(group);
    const engramCount = group.variants.reduce(
      (sum, v) => sum + (v.engramFiles?.length ?? 0),
      0
    );
    const childCount =
      group.variants.length + engramCount + group.mmprojFiles.length + group.mtpFiles.length;
    const isExpanded = expandedGroupKeys.has(groupKey);

    rows.push({
      type: 'group-header',
      groupKey,
      group,
      isExpanded,
      childCount,
    });

    if (isExpanded && childCount > 0) {
      let siblingIndex = 0;
      for (const variant of group.variants) {
        rows.push({
          type: 'variant',
          groupKey,
          group,
          variant,
          siblingIndex: siblingIndex++,
          siblingCount: childCount,
        });
        for (const engram of variant.engramFiles ?? []) {
          rows.push({
            type: 'engram',
            groupKey,
            group,
            variant,
            file: engram,
            siblingIndex: siblingIndex++,
            siblingCount: childCount,
          });
        }
      }
      for (const file of group.mmprojFiles) {
        rows.push({
          type: 'mmproj',
          groupKey,
          group,
          file,
          siblingIndex: siblingIndex++,
          siblingCount: childCount,
        });
      }
      for (const file of group.mtpFiles) {
        rows.push({
          type: 'mtp',
          groupKey,
          group,
          file,
          siblingIndex: siblingIndex++,
          siblingCount: childCount,
        });
      }
    }
  }
  return rows;
}

export function buildDeleteTargetForGroupRow(row: GroupNavRow): PendingDeleteTarget | null {
  if (row.type === 'group-header') {
    const paths = collectGroupFilePaths(row.group);
    if (paths.length === 0) return null;
    return {
      label: `[${row.group.family}] ${row.group.modelName} (${paths.length} file${paths.length === 1 ? '' : 's'})`,
      filePaths: paths,
      returnSubView: 'groups',
    };
  }
  if (row.type === 'variant') {
    const paths = [
      ...row.variant.allShardFiles.map((s) => s.filePath),
      ...(row.variant.engramFiles ?? []).map((e) => e.filePath),
    ];
    if (paths.length === 0) return null;
    const shardSuffix =
      row.variant.allShardFiles.length > 1 ? `, ${row.variant.allShardFiles.length} shards` : '';
    const engramSuffix =
      (row.variant.engramFiles?.length ?? 0) > 0
        ? `, +${row.variant.engramFiles!.length} engram`
        : '';
    return {
      label: `[${row.group.family}] ${row.group.modelName} (${row.variant.quantization}${shardSuffix}${engramSuffix})`,
      filePaths: paths,
      returnSubView: 'groups',
    };
  }
  if (row.type === 'engram') {
    return {
      label: `engram ${row.file.fileName}`,
      filePaths: [row.file.filePath],
      returnSubView: 'groups',
    };
  }
  if (row.type === 'mmproj') {
    return {
      label: `mmproj ${row.file.fileName}`,
      filePaths: [row.file.filePath],
      returnSubView: 'groups',
    };
  }
  return {
    label: `model-draft ${row.file.fileName}`,
    filePaths: [row.file.filePath],
    returnSubView: 'groups',
  };
}

function formatByteSize(bytes: number): string {
  if (bytes === 0) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export const ScanOrganizeView: React.FC<ScanOrganizeViewProps> = ({
  scanResult,
  plan,
  isBusy,
  confirmBeforeDelete = true,
  organizeProgress = null,
  lastResult = null,
  onClearLastResult,
  onRescan,
  onStartOrganize,
  onDeleteModelFiles,
  onSubScreenChange,
  contentHeight,
  columns,
}) => {
  const [subView, setSubViewState] = useState<SubView>('groups');
  const [selectedIndex, setSelectedIndex] = useState(0);
  // Collapsed by default so families/groups are not expanded automatically
  const [expandedGroupKeys, setExpandedGroupKeys] = useState<Set<string>>(() => new Set());
  const [skippedSourcePaths, setSkippedSourcePaths] = useState<Set<string>>(() => new Set());
  const [pendingDelete, setPendingDelete] = useState<PendingDeleteTarget | null>(null);
  const [lastDeleteResult, setLastDeleteResult] = useState<{
    label: string;
    result: ModelDeletionResult;
  } | null>(null);

  const isOrganizing =
    organizeProgress !== null &&
    (organizeProgress.status === 'running' ||
      organizeProgress.status === 'paused' ||
      organizeProgress.status === 'cleaning-dirs');

  const setSubView = (next: SubView) => {
    setSubViewState(next);
    onSubScreenChange?.(next !== 'groups');
  };

  // Prune stale skipped paths whenever a fresh plan is generated (e.g. after rescan/organize)
  useEffect(() => {
    const validSources = new Set(
      plan.operations
        .filter((op) => op.status === 'pending' || op.status === 'skipped')
        .map((op) => path.resolve(op.sourcePath))
    );
    setSkippedSourcePaths((prev) => {
      if (prev.size === 0) return prev;
      const next = new Set<string>();
      for (const p of prev) {
        if (validSources.has(p)) {
          next.add(p);
        }
      }
      return next.size === prev.size ? prev : next;
    });
  }, [plan]);

  const effectivePlan = useMemo(
    () => (isOrganizing ? plan : applySkippedSourcePaths(plan, skippedSourcePaths)),
    [plan, skippedSourcePaths, isOrganizing]
  );

  const actionablePlanPaths = useMemo(() => {
    const set = new Set<string>();
    for (const op of plan.operations) {
      if (op.status === 'pending' || op.status === 'skipped') {
        set.add(path.resolve(op.sourcePath));
      }
    }
    return set;
  }, [plan.operations]);

  const pendingMoves = effectivePlan.operations.filter((op) => op.status === 'pending');
  const skippedMoves = effectivePlan.operations.filter((op) => op.status === 'skipped');
  const alreadyOrganized = effectivePlan.operations.filter(
    (op) => op.status === 'already-organized' || op.status === 'moved'
  );
  const faultyFiles = scanResult.faultyFiles ?? scanResult.files.filter((f) => Boolean(f.isFaulty));

  const toggleSkipPaths = (rawPaths: string[]) => {
    const targetPaths = rawPaths
      .map((p) => path.resolve(p))
      .filter((p) => actionablePlanPaths.has(p));
    if (targetPaths.length === 0) return;

    setSkippedSourcePaths((prev) => {
      const next = new Set(prev);
      const allSkipped = targetPaths.every((p) => next.has(p));
      for (const p of targetPaths) {
        if (allSkipped) {
          next.delete(p);
        } else {
          next.add(p);
        }
      }
      return next;
    });
  };

  const toggleSkipAllPending = () => {
    const allActionable = Array.from(actionablePlanPaths);
    if (allActionable.length === 0) return;
    setSkippedSourcePaths((prev) => {
      const allSkipped = allActionable.every((p) => prev.has(p));
      return allSkipped ? new Set() : new Set(allActionable);
    });
  };

  const getSkipSummaryForPaths = (rawPaths: string[]): { skipped: number; total: number } => {
    let total = 0;
    let skipped = 0;
    for (const rp of rawPaths) {
      const resolved = path.resolve(rp);
      if (actionablePlanPaths.has(resolved)) {
        total++;
        if (skippedSourcePaths.has(resolved)) {
          skipped++;
        }
      }
    }
    return { skipped, total };
  };

  const groupNavRows = useMemo(
    () => buildGroupNavRows(scanResult.groups, expandedGroupKeys),
    [scanResult.groups, expandedGroupKeys]
  );

  const activeListLength =
    subView === 'groups'
      ? groupNavRows.length
      : subView === 'faulty-files'
      ? faultyFiles.length
      : effectivePlan.operations.length;

  useEffect(() => {
    setSelectedIndex((prev) => Math.min(prev, Math.max(0, activeListLength - 1)));
  }, [activeListLength]);

  const toggleGroupExpand = (groupKey: string) => {
    setExpandedGroupKeys((prev) => {
      const next = new Set(prev);
      if (next.has(groupKey)) {
        next.delete(groupKey);
      } else {
        next.add(groupKey);
      }
      return next;
    });
  };

  const expandGroup = (groupKey: string) => {
    setExpandedGroupKeys((prev) => {
      if (prev.has(groupKey)) return prev;
      const next = new Set(prev);
      next.add(groupKey);
      return next;
    });
  };

  const collapseGroup = (groupKey: string) => {
    setExpandedGroupKeys((prev) => {
      if (!prev.has(groupKey)) return prev;
      const next = new Set(prev);
      next.delete(groupKey);
      return next;
    });
  };

  const toggleExpandAllGroups = () => {
    setExpandedGroupKeys((prev) => {
      if (scanResult.groups.length > 0 && prev.size >= scanResult.groups.length) {
        return new Set();
      }
      return new Set(scanResult.groups.map((g) => getGroupKey(g)));
    });
  };

  const collapseParentFromChild = (groupKey: string) => {
    const parentIdx = groupNavRows.findIndex(
      (r) => r.type === 'group-header' && r.groupKey === groupKey
    );
    collapseGroup(groupKey);
    if (parentIdx !== -1) {
      setSelectedIndex(parentIdx);
    }
  };

  const safeSelectedIndex = Math.min(selectedIndex, Math.max(0, activeListLength - 1));
  const isHelpOpen = useIsHelpModalOpen();

  useInput(
    (input, key) => {
      if (isBusy) return;

      if (isOrganizing) {
        const maxItems =
          subView === 'groups'
            ? Math.max(0, groupNavRows.length - 1)
            : Math.max(0, plan.operations.length - 1);
        if (key.upArrow) {
          setSelectedIndex((prev) => Math.max(0, prev - 1));
        } else if (key.downArrow) {
          setSelectedIndex((prev) => Math.min(maxItems, prev + 1));
        } else if (subView === 'groups' && (input === ' ' || key.return)) {
          const row = groupNavRows[safeSelectedIndex];
          if (row?.type === 'group-header') {
            toggleGroupExpand(row.groupKey);
          } else if (row && input === ' ') {
            collapseParentFromChild(row.groupKey);
          }
        } else if (subView === 'groups' && key.rightArrow) {
          const row = groupNavRows[safeSelectedIndex];
          if (row?.type === 'group-header') {
            expandGroup(row.groupKey);
          }
        } else if (subView === 'groups' && key.leftArrow) {
          const row = groupNavRows[safeSelectedIndex];
          if (row?.type === 'group-header') {
            collapseGroup(row.groupKey);
          } else if (row) {
            collapseParentFromChild(row.groupKey);
          }
        } else if (subView === 'groups' && input === 'a') {
          toggleExpandAllGroups();
        } else if (input === 'v') {
          setSubView(subView === 'groups' ? 'preview-plan' : 'groups');
          setSelectedIndex(0);
        }
        return;
      }

      if (subView === 'confirm-delete' && pendingDelete) {
        if (input === 'y' || input === 'Y' || key.return) {
          const target = pendingDelete;
          setPendingDelete(null);
          setSubView(target.returnSubView);
          setSelectedIndex((prev) => Math.max(0, prev - 1));
          if (onDeleteModelFiles) {
            void onDeleteModelFiles(target.filePaths, target.label).then((res) => {
              setLastDeleteResult({ label: target.label, result: res });
            });
          }
        } else if (input === 'n' || input === 'N' || input === 'q' || key.escape) {
          const returnView = pendingDelete.returnSubView;
          setPendingDelete(null);
          setSubView(returnView);
        }
        return;
      }

      if (subView === 'confirm-organize') {
        if (input === 'y' || input === 'Y' || key.return) {
          setSubView('preview-plan');
          setSelectedIndex(0);
          onStartOrganize(skippedSourcePaths);
        } else if (input === 'n' || input === 'N' || input === 'q' || key.escape) {
          setSubView('preview-plan');
        }
        return;
      }

      if (
        (subView === 'preview-plan' || subView === 'faulty-files') &&
        (key.escape || input === 'q' || input === 'b')
      ) {
        setSubView('groups');
        setSelectedIndex(0);
        return;
      }

      const maxItems = Math.max(0, activeListLength - 1);

      if (key.upArrow) {
        setSelectedIndex((prev) => Math.max(0, prev - 1));
      } else if (key.downArrow) {
        setSelectedIndex((prev) => Math.min(maxItems, prev + 1));
      } else if (subView === 'groups' && (input === ' ' || key.return)) {
        const row = groupNavRows[safeSelectedIndex];
        if (!row) return;
        if (row.type === 'group-header') {
          toggleGroupExpand(row.groupKey);
        } else if (input === ' ') {
          collapseParentFromChild(row.groupKey);
        }
      } else if (subView === 'groups' && key.rightArrow) {
        const row = groupNavRows[safeSelectedIndex];
        if (row?.type === 'group-header') {
          expandGroup(row.groupKey);
        }
      } else if (subView === 'groups' && key.leftArrow) {
        const row = groupNavRows[safeSelectedIndex];
        if (row?.type === 'group-header') {
          collapseGroup(row.groupKey);
        } else if (row) {
          collapseParentFromChild(row.groupKey);
        }
      } else if (subView === 'groups' && input === 'a') {
        toggleExpandAllGroups();
      } else if ((input === 's' || input === 'x') && (subView === 'groups' || subView === 'preview-plan')) {
        if (subView === 'groups') {
          const row = groupNavRows[safeSelectedIndex];
          if (row?.type === 'group-header') {
            toggleSkipPaths(collectGroupFilePaths(row.group));
          } else if (row?.type === 'variant') {
            toggleSkipPaths([
              ...row.variant.allShardFiles.map((s) => s.filePath),
              ...(row.variant.engramFiles ?? []).map((e) => e.filePath),
            ]);
          } else if (row?.type === 'engram') {
            toggleSkipPaths([
              ...row.variant.allShardFiles.map((s) => s.filePath),
              ...(row.variant.engramFiles ?? []).map((e) => e.filePath),
            ]);
          } else if (row?.type === 'mmproj' || row?.type === 'mtp') {
            toggleSkipPaths([row.file.filePath]);
          }
        } else if (subView === 'preview-plan') {
          const op = effectivePlan.operations[safeSelectedIndex];
          if (op && (op.status === 'pending' || op.status === 'skipped')) {
            toggleSkipPaths(getPlanSourcePathsForToggle(effectivePlan, op));
          }
        }
      } else if (input === 'S' && (subView === 'groups' || subView === 'preview-plan')) {
        toggleSkipAllPending();
      } else if (input === 'p') {
        setSubView(subView === 'groups' ? 'preview-plan' : 'groups');
        setSelectedIndex(0);
      } else if (input === 'f') {
        setSubView(subView === 'faulty-files' ? 'groups' : 'faulty-files');
        setSelectedIndex(0);
      } else if (input === 'r') {
        onClearLastResult?.();
        setLastDeleteResult(null);
        void onRescan();
      } else if (input === 'D' && subView === 'faulty-files' && faultyFiles.length > 0) {
        if (!onDeleteModelFiles) return;
        const allFaultyPaths = faultyFiles.map((f) => f.filePath);
        const target: PendingDeleteTarget = {
          label: `ALL ${faultyFiles.length} faulty/corrupted file(s)`,
          filePaths: allFaultyPaths,
          returnSubView: 'groups',
        };
        if (confirmBeforeDelete) {
          setPendingDelete(target);
          setSubView('confirm-delete');
        } else {
          setSelectedIndex(0);
          setSubView('groups');
          void onDeleteModelFiles(target.filePaths, target.label).then((res) => {
            setLastDeleteResult({ label: target.label, result: res });
          });
        }
      } else if (input === 'd' || key.delete) {
        if (!onDeleteModelFiles) return;
        let target: PendingDeleteTarget | null = null;
        if (subView === 'groups') {
          const row = groupNavRows[safeSelectedIndex];
          if (row) {
            target = buildDeleteTargetForGroupRow(row);
          }
        } else if (subView === 'faulty-files') {
          const ff = faultyFiles[safeSelectedIndex];
          if (ff) {
            target = {
              label: `${ff.fileName} (${ff.faultReason ?? 'faulty'})`,
              filePaths: [ff.filePath],
              returnSubView: faultyFiles.length > 1 ? 'faulty-files' : 'groups',
            };
          }
        } else if (subView === 'preview-plan') {
          const op = plan.operations[safeSelectedIndex];
          if (op) {
            target = {
              label: `${path.basename(op.sourcePath)} (${op.role})`,
              filePaths: [op.sourcePath],
              returnSubView: 'preview-plan',
            };
          }
        }

        if (target) {
          if (confirmBeforeDelete) {
            setPendingDelete(target);
            setSubView('confirm-delete');
          } else {
            const immediateTarget = target;
            setSelectedIndex((prev) => Math.max(0, prev - 1));
            void onDeleteModelFiles(immediateTarget.filePaths, immediateTarget.label).then((res) => {
              setLastDeleteResult({ label: immediateTarget.label, result: res });
            });
          }
        }
      } else if (input === 'o') {
        if (pendingMoves.length > 0) {
          setSubView('confirm-organize');
        }
      }
    },
    { isActive: !isHelpOpen }
  );

  const innerWidth = Math.max(40, columns - 2);

  // Calculate how many rows are available for the scrollable list (each row is 1 line tall)
  const progressBarRows = isOrganizing ? ORGANIZE_PROGRESS_BAR_HEIGHT : 0;

  const reservedRows =
    4 + // Summary bar + section header
    (lastResult && !isOrganizing ? 3 : 0) +
    (lastDeleteResult && !isOrganizing ? 3 : 0) +
    (faultyFiles.length > 0 && subView === 'groups' ? 3 : 0) +
    (subView === 'confirm-organize' || subView === 'confirm-delete' ? 6 : 0) +
    (scanResult.orphanAuxFiles.length > 0 && subView === 'groups' ? 4 : 0) +
    progressBarRows +
    2; // Scroll indicators

  const maxVisibleListItems = Math.max(2, contentHeight - reservedRows);

  const groupsWindow = computeScrollWindow(
    groupNavRows.length,
    safeSelectedIndex,
    maxVisibleListItems
  );
  const visibleGroupRows = groupNavRows.slice(groupsWindow.startIndex, groupsWindow.endIndex);

  const planWindow = computeScrollWindow(
    effectivePlan.operations.length,
    safeSelectedIndex,
    Math.max(3, contentHeight - 7 - progressBarRows)
  );
  const visibleOps = effectivePlan.operations.slice(planWindow.startIndex, planWindow.endIndex);

  const faultyWindow = computeScrollWindow(
    faultyFiles.length,
    safeSelectedIndex,
    Math.max(2, Math.floor((contentHeight - 7 - progressBarRows) / 2))
  );
  const visibleFaultyFiles = faultyFiles.slice(faultyWindow.startIndex, faultyWindow.endIndex);

  return (
    <Box
      flexDirection="column"
      paddingX={1}
      width={columns}
      height={contentHeight}
      justifyContent="space-between"
      overflowY="hidden"
      overflowX="hidden"
    >
      <Box flexDirection="column" width={innerWidth} overflowY="hidden" overflowX="hidden">
      {/* Summary Bar */}
      <Box
        borderStyle="single"
        borderColor="gray"
        paddingX={1}
        justifyContent="space-between"
        width={innerWidth}
        flexShrink={0}
      >
        <Box gap={2} overflowX="hidden">
          <Text wrap="truncate-end">
            GGUFs: <Text bold>{scanResult.files.length}</Text>
          </Text>
          <Text wrap="truncate-end">
            Groups: <Text bold color="cyan">{scanResult.groups.length}</Text>
          </Text>
          <Text wrap="truncate-end">
            Pending:{' '}
            <Text bold color={pendingMoves.length > 0 ? 'yellow' : 'green'}>
              {pendingMoves.length}
            </Text>
          </Text>
          {skippedMoves.length > 0 && (
            <Text wrap="truncate-end">
              Skipped:{' '}
              <Text bold color="magenta">
                {skippedMoves.length}
              </Text>
            </Text>
          )}
          <Text wrap="truncate-end">
            Organized: <Text bold color="green">{alreadyOrganized.length}</Text>
          </Text>
          {plan.conflicts.length > 0 && (
            <Text color="red" bold wrap="truncate-end">
              Conflicts: {plan.conflicts.length}
            </Text>
          )}
          {scanResult.orphanAuxFiles.length > 0 && (
            <Text color="magenta" bold wrap="truncate-end">
              Unpaired: {scanResult.orphanAuxFiles.length}
            </Text>
          )}
          {faultyFiles.length > 0 && (
            <Text color="red" bold wrap="truncate-end">
              ⚠ Faulty: {faultyFiles.length}
            </Text>
          )}
        </Box>

        <Box flexShrink={0}>
          <Text color="gray" wrap="truncate-end">
            {isOrganizing
              ? `[Space/Enter] Expand │ [v] ${subView === 'groups' ? 'Live Plan' : 'Groups'} │ [p] ${
                  organizeProgress?.status === 'paused' ? 'Continue' : 'Pause'
                } │ [c] Cancel`
              : subView === 'groups'
              ? `[Space] Expand │ [s] Skip │ [S] Skip All │ [d] Del │ [p] Plan │ [f] Faulty (${faultyFiles.length}) │ [r] Rescan │ [o] Organize`
              : `[s] Skip │ [S] Skip All │ [p] Groups │ [f] Faulty (${faultyFiles.length}) │ [d] Del │ [r] Rescan │ [o] Organize`}
          </Text>
        </Box>
      </Box>

      {faultyFiles.length > 0 && subView === 'groups' && !isOrganizing && (
        <Box
          borderStyle="round"
          borderColor="red"
          paddingX={1}
          width={innerWidth}
          flexShrink={0}
        >
          <Text color="red" bold wrap="truncate-end">
            ⚠ Detected {faultyFiles.length} faulty/corrupted model file(s) (e.g. 0-byte empty or invalid header) — re-download or press [f] to inspect & delete.
          </Text>
        </Box>
      )}

      {lastDeleteResult && !isOrganizing && (
        <Box
          borderStyle="round"
          borderColor={lastDeleteResult.result.errors.length > 0 ? 'red' : 'yellow'}
          paddingX={1}
          width={innerWidth}
          flexShrink={0}
        >
          <Text
            color={lastDeleteResult.result.errors.length > 0 ? 'red' : 'yellow'}
            wrap="truncate-end"
          >
            🗑 Deleted {lastDeleteResult.label}: {lastDeleteResult.result.deletedCount} file(s) removed,{' '}
            {lastDeleteResult.result.removedDirsCount} empty dirs cleaned up
            {lastDeleteResult.result.errors.length > 0
              ? `, ${lastDeleteResult.result.errors.length} error(s)`
              : ''}
            .
          </Text>
        </Box>
      )}

      {lastResult && !isOrganizing && (
        <Box
          borderStyle="round"
          borderColor={
            lastResult.cancelled
              ? 'yellow'
              : lastResult.errors.length > 0
              ? 'red'
              : 'green'
          }
          paddingX={1}
          width={innerWidth}
          flexShrink={0}
        >
          <Text
            color={
              lastResult.cancelled
                ? 'yellow'
                : lastResult.errors.length > 0
                ? 'red'
                : 'green'
            }
            wrap="truncate-end"
          >
            {lastResult.cancelled ? '⚠ Organization cancelled' : '✓ Organization complete'}:{' '}
            {lastResult.movedCount} moved, {lastResult.skippedCount} skipped,{' '}
            {lastResult.removedDirsCount} empty dirs cleaned up
            {lastResult.errors.length > 0 ? `, ${lastResult.errors.length} errors` : ''}.
          </Text>
        </Box>
      )}

      {subView === 'confirm-delete' && pendingDelete && (
        <Box
          borderStyle="double"
          borderColor="red"
          paddingX={1}
          flexDirection="column"
          width={innerWidth}
          flexShrink={0}
        >
          <Text bold color="red" wrap="truncate-end">
            ⚠ Confirm Permanent Deletion of {pendingDelete.label}
          </Text>
          <Text wrap="truncate-end">
            Files:{' '}
            <Text color="yellow">
              {truncateMiddle(
                pendingDelete.filePaths.map((p) => path.basename(p)).join(', '),
                Math.max(20, innerWidth - 12)
              )}
            </Text>
          </Text>
          <Box>
            <Text bold color="red" wrap="truncate-end">
              [Y / Enter] Confirm Delete
            </Text>
            <Text color="gray"> │ </Text>
            <Text bold color="green" wrap="truncate-end">
              [N / Esc] Cancel
            </Text>
          </Box>
        </Box>
      )}

      {subView === 'confirm-organize' && (
        <Box
          borderStyle="double"
          borderColor="yellow"
          paddingX={1}
          flexDirection="column"
          width={innerWidth}
          flexShrink={0}
        >
          <Text bold color="yellow" wrap="truncate-end">
            ⚠ Confirm In-Place Directory Organization ({pendingMoves.length} file move
            {pendingMoves.length === 1 ? '' : 's'}
            {skippedMoves.length > 0 ? `, ${skippedMoves.length} skipped` : ''})
          </Text>
          <Text wrap="truncate-end">
            Target tree: <Text color="cyan">{`<family>/<model-name>/<quantization>/`}</Text> (shared{' '}
            <Text color="magenta">mmproj</Text> & <Text color="blue">mtp</Text> at{' '}
            <Text color="cyan">{`<family>/<model-name>/`}</Text>).
          </Text>
          <Box>
            <Text bold color="green" wrap="truncate-end">
              [Y / Enter] Confirm & Move Files
            </Text>
            <Text color="gray"> │ </Text>
            <Text bold color="red" wrap="truncate-end">
              [N / Esc] Cancel
            </Text>
          </Box>
        </Box>
      )}

      {subView === 'groups' && (
        <Box flexDirection="column" width={innerWidth} overflowY="hidden" overflowX="hidden">
          <Box justifyContent="space-between" width={innerWidth}>
            <Text bold underline wrap="truncate-end">
              Discovered Model Families & Paired Auxiliary Files (mmproj / mtp):
            </Text>
            {groupNavRows.length > 0 && (
              <Text color="gray" wrap="truncate-end">
                [{safeSelectedIndex + 1}/{groupNavRows.length}] [↑/↓] Move │ [Space/Enter] Toggle │ [d] Delete
              </Text>
            )}
          </Box>

          {groupsWindow.hasMoreAbove && (
            <Text color="gray" dimColor wrap="truncate-end">
              ↑ ({groupsWindow.startIndex} more row(s) above)
            </Text>
          )}

          {groupNavRows.length === 0 ? (
            <Text color="gray" italic wrap="truncate-end">
              No GGUF models found in {scanResult.rootDir}.
            </Text>
          ) : (
            visibleGroupRows.map((row, localIdx) => {
              const idx = groupsWindow.startIndex + localIdx;
              const isSelected = idx === safeSelectedIndex;

              if (row.type === 'group-header') {
                const { group, isExpanded } = row;
                const groupSkip = getSkipSummaryForPaths(collectGroupFilePaths(group));
                return (
                  <Box
                    key={`group::${row.groupKey}`}
                    gap={1}
                    paddingX={1}
                    width={innerWidth}
                    overflowX="hidden"
                  >
                    <Text
                      color={isSelected ? 'cyan' : groupSkip.total > 0 && groupSkip.skipped === groupSkip.total ? 'gray' : 'white'}
                      bold
                      dimColor={groupSkip.total > 0 && groupSkip.skipped === groupSkip.total}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      {isSelected ? '❯' : ' '} {isExpanded ? '▼' : '▶'} [{group.family}] {group.modelName}
                    </Text>
                    {groupSkip.skipped > 0 && (
                      <Text color="magenta" bold underline={isSelected} wrap="truncate-end">
                        {groupSkip.skipped === groupSkip.total
                          ? '[SKIPPED]'
                          : `[~SKIP ${groupSkip.skipped}/${groupSkip.total}]`}
                      </Text>
                    )}
                    <Text color="gray" underline={isSelected} wrap="truncate-end">
                      ({group.variants.length} quant{group.variants.length === 1 ? '' : 's'})
                    </Text>
                    {group.variants.some((v) => (v.engramFiles?.length ?? 0) > 0) && (
                      <Text color="yellow" bold underline={isSelected} wrap="truncate-end">
                        [+engram]
                      </Text>
                    )}
                    {group.mmprojFiles.length > 0 && (
                      <Text color="magenta" bold underline={isSelected} wrap="truncate-end">
                        [+mmproj]
                      </Text>
                    )}
                    {group.mtpFiles.length > 0 && (
                      <Text color="blue" bold underline={isSelected} wrap="truncate-end">
                        [+model-draft/mtp]
                      </Text>
                    )}
                    {group.hasFaultyFiles && (
                      <Text color="red" bold underline={isSelected} wrap="truncate-end">
                        [⚠ FAULTY: {group.faultyFileCount} file{group.faultyFileCount === 1 ? '' : 's'} — re-download or delete]
                      </Text>
                    )}
                  </Box>
                );
              }

              const branch = row.siblingIndex === row.siblingCount - 1 ? '└─' : '├─';

              if (row.type === 'variant') {
                const v = row.variant;
                const varSkip = getSkipSummaryForPaths(v.allShardFiles.map((s) => s.filePath));
                const isVarSkipped = varSkip.total > 0 && varSkip.skipped === varSkip.total;
                return (
                  <Box
                    key={`variant::${row.groupKey}::${v.id}`}
                    gap={1}
                    paddingLeft={3}
                    paddingRight={1}
                    width={innerWidth}
                    overflowX="hidden"
                  >
                    <Text color={isSelected ? 'cyan' : 'gray'} bold={isSelected}>
                      {isSelected ? '❯' : ' '} {branch}
                    </Text>
                    {isVarSkipped && (
                      <Text color="magenta" bold underline={isSelected} wrap="truncate-end">
                        [SKIPPED]
                      </Text>
                    )}
                    <Text
                      color={v.isFaulty ? 'red' : isSelected ? 'cyan' : 'green'}
                      bold={isSelected || v.isFaulty}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      Quant {v.quantization}:
                    </Text>
                    <Text
                      color={isSelected ? 'cyan' : 'white'}
                      bold={isSelected}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      {truncateMiddle(v.primaryFile.fileName, Math.max(20, innerWidth - 54))}
                    </Text>
                    <Text
                      color={
                        (v.totalFileSize ?? v.primaryFile.fileSize) === 0 ? 'red' : 'gray'
                      }
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      ({formatByteSize(v.totalFileSize ?? v.primaryFile.fileSize)})
                    </Text>
                    {(v.allShardFiles.length > 1 || (v.primaryFile.shard?.total ?? 1) > 1) && (
                      <Text
                        color={v.isFaulty || v.shardsScattered ? 'red' : 'yellow'}
                        bold={Boolean(v.isFaulty || v.shardsScattered)}
                        underline={isSelected}
                        wrap="truncate-end"
                      >
                        ({v.allShardFiles.length}/
                        {Math.max(1, ...v.allShardFiles.map((s) => s.shard?.total ?? 1))} shards
                        {v.shardsScattered ? ' · scattered' : ''})
                      </Text>
                    )}
                    {v.isFaulty ? (
                      <Text color="red" bold underline={isSelected} wrap="truncate-end">
                        ⚠ {v.primaryFile.faultMessage ?? v.faultMessages?.[0] ?? 'Faulty/corrupted file'}
                      </Text>
                    ) : (
                      <Text color="gray" underline={isSelected} wrap="truncate-end">
                        → [{v.id}]
                      </Text>
                    )}
                  </Box>
                );
              }

              if (row.type === 'engram') {
                const ef = row.file;
                const efSkip = getSkipSummaryForPaths([ef.filePath]);
                const isEfSkipped = efSkip.total > 0 && efSkip.skipped === efSkip.total;
                return (
                  <Box
                    key={`engram::${row.groupKey}::${ef.filePath}`}
                    gap={1}
                    paddingLeft={3}
                    paddingRight={1}
                    width={innerWidth}
                    overflowX="hidden"
                  >
                    <Text color={isSelected ? 'cyan' : 'gray'} bold={isSelected}>
                      {isSelected ? '❯' : ' '} {branch}
                    </Text>
                    {isEfSkipped && (
                      <Text color="magenta" bold underline={isSelected} wrap="truncate-end">
                        [SKIPPED]
                      </Text>
                    )}
                    <Text
                      color={ef.isFaulty ? 'red' : isSelected ? 'cyan' : 'yellow'}
                      bold={isSelected || ef.isFaulty}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      Engram ({row.variant.quantization}):
                    </Text>
                    <Text
                      color={isSelected ? 'cyan' : 'white'}
                      bold={isSelected}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      {truncateMiddle(ef.fileName, Math.max(20, innerWidth - 45))}
                    </Text>
                    <Text
                      color={ef.fileSize === 0 ? 'red' : 'gray'}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      ({formatByteSize(ef.fileSize)})
                    </Text>
                    {ef.isFaulty && (
                      <Text color="red" bold underline={isSelected} wrap="truncate-end">
                        ⚠ {ef.faultMessage}
                      </Text>
                    )}
                  </Box>
                );
              }

              if (row.type === 'mmproj') {
                const mm = row.file;
                const mmSkip = getSkipSummaryForPaths([mm.filePath]);
                const isMmSkipped = mmSkip.total > 0 && mmSkip.skipped === mmSkip.total;
                return (
                  <Box
                    key={`mmproj::${row.groupKey}::${mm.filePath}`}
                    gap={1}
                    paddingLeft={3}
                    paddingRight={1}
                    width={innerWidth}
                    overflowX="hidden"
                  >
                    <Text color={isSelected ? 'cyan' : 'gray'} bold={isSelected}>
                      {isSelected ? '❯' : ' '} {branch}
                    </Text>
                    {isMmSkipped && (
                      <Text color="magenta" bold underline={isSelected} wrap="truncate-end">
                        [SKIPPED]
                      </Text>
                    )}
                    <Text
                      color={mm.isFaulty ? 'red' : isSelected ? 'cyan' : 'magenta'}
                      bold={isSelected || mm.isFaulty}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      Shared mmproj:
                    </Text>
                    <Text
                      color={isSelected ? 'cyan' : 'white'}
                      bold={isSelected}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      {truncateMiddle(mm.fileName, Math.max(20, innerWidth - 42))}
                    </Text>
                    <Text
                      color={mm.fileSize === 0 ? 'red' : 'gray'}
                      underline={isSelected}
                      wrap="truncate-end"
                    >
                      ({formatByteSize(mm.fileSize)})
                    </Text>
                    {mm.isFaulty && (
                      <Text color="red" bold underline={isSelected} wrap="truncate-end">
                        ⚠ {mm.faultMessage}
                      </Text>
                    )}
                  </Box>
                );
              }

              const mtp = row.file;
              const mtpSkip = getSkipSummaryForPaths([mtp.filePath]);
              const isMtpSkipped = mtpSkip.total > 0 && mtpSkip.skipped === mtpSkip.total;
              return (
                <Box
                  key={`mtp::${row.groupKey}::${mtp.filePath}`}
                  gap={1}
                  paddingLeft={3}
                  paddingRight={1}
                  width={innerWidth}
                  overflowX="hidden"
                >
                  <Text color={isSelected ? 'cyan' : 'gray'} bold={isSelected}>
                    {isSelected ? '❯' : ' '} {branch}
                  </Text>
                  {isMtpSkipped && (
                    <Text color="magenta" bold underline={isSelected} wrap="truncate-end">
                      [SKIPPED]
                    </Text>
                  )}
                  <Text
                    color={mtp.isFaulty ? 'red' : isSelected ? 'cyan' : 'blue'}
                    bold={isSelected || mtp.isFaulty}
                    underline={isSelected}
                    wrap="truncate-end"
                  >
                    Shared model-draft (MTP):
                  </Text>
                  <Text
                    color={isSelected ? 'cyan' : 'white'}
                    bold={isSelected}
                    underline={isSelected}
                    wrap="truncate-end"
                  >
                    {truncateMiddle(mtp.fileName, Math.max(20, innerWidth - 47))}
                  </Text>
                  <Text
                    color={mtp.fileSize === 0 ? 'red' : 'gray'}
                    underline={isSelected}
                    wrap="truncate-end"
                  >
                    ({formatByteSize(mtp.fileSize)})
                  </Text>
                  {mtp.isFaulty && (
                    <Text color="red" bold underline={isSelected} wrap="truncate-end">
                      ⚠ {mtp.faultMessage}
                    </Text>
                  )}
                </Box>
              );
            })
          )}

          {groupsWindow.hasMoreBelow && (
            <Text color="gray" dimColor wrap="truncate-end">
              ↓ ({groupNavRows.length - groupsWindow.endIndex} more row(s) below)
            </Text>
          )}

          {scanResult.orphanAuxFiles.length > 0 && (
            <Box
              flexDirection="column"
              borderStyle="single"
              borderColor="magenta"
              paddingX={1}
              width={innerWidth}
              flexShrink={0}
            >
              <Text bold color="magenta" wrap="truncate-end">
                Unpaired Auxiliary Files ({scanResult.orphanAuxFiles.length}):
              </Text>
              {scanResult.orphanAuxFiles.slice(0, 2).map((orf) => (
                <Text key={orf.filePath} color="gray" wrap="truncate-end">
                  • [{orf.role}] {orf.fileName}
                </Text>
              ))}
            </Box>
          )}
        </Box>
      )}

      {subView === 'faulty-files' && (
        <Box flexDirection="column" width={innerWidth} overflowY="hidden" overflowX="hidden">
          <Box justifyContent="space-between" width={innerWidth}>
            <Text bold underline color="red" wrap="truncate-end">
              ⚠ Faulty / Corrupted Model Files ({faultyFiles.length}) — Re-download or Delete:
            </Text>
            <Text color="yellow" bold wrap="truncate-end">
              [d] Delete Selected │ [D] Delete All Faulty │ [f/Esc] Back
            </Text>
          </Box>

          {faultyWindow.hasMoreAbove && (
            <Text color="gray" dimColor wrap="truncate-end">
              ↑ ({faultyWindow.startIndex} more above)
            </Text>
          )}

          {faultyFiles.length === 0 ? (
            <Text color="green" wrap="truncate-end">
              ✓ No faulty or corrupted GGUF files detected in {scanResult.rootDir}.
            </Text>
          ) : (
            visibleFaultyFiles.map((ff, localIdx) => {
              const idx = faultyWindow.startIndex + localIdx;
              const isSelected = idx === safeSelectedIndex;
              const relPath = path.relative(scanResult.rootDir, ff.filePath);

              return (
                <Box
                  key={ff.filePath}
                  flexDirection="column"
                  paddingX={1}
                  width={innerWidth}
                  overflowX="hidden"
                >
                  <Box gap={1} width={innerWidth - 2} overflowX="hidden">
                    <Text color={isSelected ? 'cyan' : 'white'} bold={isSelected}>
                      {isSelected ? '❯' : ' '}
                    </Text>
                    <Text color="red" bold wrap="truncate-end">
                      [⚠ {(ff.faultReason ?? 'FAULTY').toUpperCase()}]
                    </Text>
                    <Text color="gray" wrap="truncate-end">
                      ({ff.role}, {formatByteSize(ff.fileSize)})
                    </Text>
                    <Text color={isSelected ? 'cyan' : 'yellow'} bold={isSelected} wrap="truncate-end">
                      {truncateMiddle(relPath, Math.max(24, innerWidth - 42))}
                    </Text>
                  </Box>
                  <Box paddingLeft={3} width={innerWidth - 2} overflowX="hidden">
                    <Text color="red" wrap="truncate-end">
                      ↳ {ff.faultMessage ?? 'Corrupted or incomplete file — re-download or delete'}
                    </Text>
                  </Box>
                </Box>
              );
            })
          )}

          {faultyWindow.hasMoreBelow && (
            <Text color="gray" dimColor wrap="truncate-end">
              ↓ ({faultyFiles.length - faultyWindow.endIndex} more below)
            </Text>
          )}
        </Box>
      )}

      {subView === 'preview-plan' && (
        <Box flexDirection="column" width={innerWidth} overflowY="hidden" overflowX="hidden">
          <Box justifyContent="space-between" width={innerWidth}>
            <Text bold underline wrap="truncate-end">
              Dry-Run Directory Organization Plan ({`<family>/<model-name>/<quantization>/`}):
            </Text>
            <Text color="yellow" bold wrap="truncate-end">
              [{safeSelectedIndex + 1}/{Math.max(1, effectivePlan.operations.length)}]{' '}
              {pendingMoves.length > 0
                ? `[s] Skip │ [S] All │ [o] Execute (${pendingMoves.length})`
                : skippedMoves.length > 0
                ? `All pending skipped (${skippedMoves.length}) — [s/S] to include`
                : 'All organized'}
            </Text>
          </Box>

          {planWindow.hasMoreAbove && (
            <Text color="gray" dimColor wrap="truncate-end">
              ↑ ({planWindow.startIndex} more above)
            </Text>
          )}

          {effectivePlan.operations.length === 0 ? (
            <Text color="gray" wrap="truncate-end">
              No operations planned.
            </Text>
          ) : (
            visibleOps.map((op, localIdx) => {
              const idx = planWindow.startIndex + localIdx;
              const isSelected = idx === safeSelectedIndex;
              const relSrc = path.relative(scanResult.rootDir, op.sourcePath);
              const relDest = path.relative(scanResult.rootDir, op.destinationPath);
              const isSkipped = op.status === 'skipped';
              const statusColor =
                op.status === 'already-organized' || op.status === 'moved'
                  ? 'green'
                  : op.status === 'conflict' || op.status === 'error'
                  ? 'red'
                  : isSkipped
                  ? 'magenta'
                  : 'yellow';
              const pathBudget = Math.max(18, Math.floor((innerWidth - 32) / 2));

              return (
                <Box
                  key={`${op.sourcePath}->${op.destinationPath}`}
                  flexDirection="column"
                  width={innerWidth}
                  overflowX="hidden"
                >
                  <Box gap={1} width={innerWidth} overflowX="hidden">
                    <Text color={isSelected ? 'cyan' : 'white'} bold={isSelected}>
                      {isSelected ? '❯' : ' '}
                    </Text>
                    <Text color={statusColor} bold wrap="truncate-end">
                      [{op.status.toUpperCase()}]
                    </Text>
                    <Text color="gray" wrap="truncate-end">
                      ({op.role})
                    </Text>
                    <Text dimColor={isSkipped} wrap="truncate-end">
                      {truncateMiddle(relSrc, pathBudget)}
                    </Text>
                    <Text color={isSkipped ? 'gray' : 'cyan'}>→</Text>
                    <Text color={isSkipped ? 'gray' : 'green'} dimColor={isSkipped} wrap="truncate-end">
                      {truncateMiddle(relDest, pathBudget)}
                    </Text>
                  </Box>
                  {isSelected && op.errorMessage && (
                    <Box paddingLeft={4}>
                      <Text color="red" wrap="truncate-end">
                        ⚠ {op.errorMessage}
                      </Text>
                    </Box>
                  )}
                </Box>
              );
            })
          )}

          {planWindow.hasMoreBelow && (
            <Text color="gray" dimColor wrap="truncate-end">
              ↓ ({effectivePlan.operations.length - planWindow.endIndex} more below)
            </Text>
          )}
        </Box>
      )}
      </Box>

      {isOrganizing && organizeProgress && (
        <OrganizeProgressBar progress={organizeProgress} columns={columns} />
      )}
    </Box>
  );
};
