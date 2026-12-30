import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {
  FileMoveOperation,
  ModelDeletionResult,
  ModelGroup,
  OrganizationExecutionController,
  OrganizationPlan,
  OrganizationProgressState,
  OrganizationResult,
  ScanResult,
} from '../types/index.js';

/**
 * Computes the target directory path for a main model file (`<root>/<family>/<modelName>/<quantization>/<fileName>`)
 * or an auxiliary file (`<root>/<family>/<modelName>/<fileName>`).
 */
export function computeTargetFilePath(
  rootDir: string,
  family: string,
  modelName: string,
  fileName: string,
  quantization?: string
): string {
  const resolvedRoot = path.resolve(rootDir);
  if (quantization) {
    return path.join(resolvedRoot, family, modelName, quantization, fileName);
  }
  return path.join(resolvedRoot, family, modelName, fileName);
}

async function pathExists(filePath: string): Promise<boolean> {
  try {
    await fs.access(filePath);
    return true;
  } catch {
    return false;
  }
}

/**
 * Generates a dry-run `OrganizationPlan` from a `ScanResult`.
 * - Main model shards are placed in `<rootDir>/<family>/<modelName>/<quantization>/<fileName>`.
 * - Shared `mmproj` and `mtp` files are placed in `<rootDir>/<family>/<modelName>/<fileName>`.
 */
export async function createOrganizationPlan(scanResult: ScanResult): Promise<OrganizationPlan> {
  const operations: FileMoveOperation[] = [];
  const conflicts: FileMoveOperation[] = [];
  const plannedDestinations = new Set<string>();

  for (const group of scanResult.groups) {
    // 1. Plan main model quantization variants (all shards + paired engram `.gguf_file` in the exact same folder)
    for (const variant of group.variants) {
      const variantOps: FileMoveOperation[] = [];
      for (const shardFile of variant.allShardFiles) {
        const destPath = computeTargetFilePath(
          scanResult.rootDir,
          group.family,
          group.modelName,
          shardFile.fileName,
          variant.quantization
        );
        const op = await buildMoveOperation(
          shardFile.filePath,
          destPath,
          'model',
          group.family,
          group.modelName,
          plannedDestinations,
          variant.quantization,
          variant.id
        );
        variantOps.push(op);
      }

      // Paired engram `.gguf_file` MUST be moved into the exact same `<quantization>/` folder as its `.gguf` shards
      for (const engramFile of variant.engramFiles ?? []) {
        const destPath = computeTargetFilePath(
          scanResult.rootDir,
          group.family,
          group.modelName,
          engramFile.fileName,
          variant.quantization
        );
        const op = await buildMoveOperation(
          engramFile.filePath,
          destPath,
          'engram',
          group.family,
          group.modelName,
          plannedDestinations,
          variant.quantization,
          variant.id
        );
        variantOps.push(op);
      }

      // Atomic co-location conflict protection: if any shard or paired engram file hits a conflict,
      // prevent moving sibling pending files so we never split a model from its shards or engram file.
      const hasShardConflict =
        variantOps.length > 1 && variantOps.some((op) => op.status === 'conflict');
      if (hasShardConflict) {
        for (const op of variantOps) {
          if (op.status === 'pending') {
            plannedDestinations.delete(op.destinationPath);
            op.status = 'conflict';
            op.errorMessage =
              'Skipped to avoid splitting co-located model files (shards / engram) due to conflict on a sibling file';
          }
        }
      }

      for (const op of variantOps) {
        operations.push(op);
        if (op.status === 'conflict') {
          conflicts.push(op);
        }
      }
    }

    // 2. Plan shared mmproj files at `<rootDir>/<family>/<modelName>/<fileName>`
    for (const mmproj of group.mmprojFiles) {
      const destPath = computeTargetFilePath(
        scanResult.rootDir,
        group.family,
        group.modelName,
        mmproj.fileName
      );
      const op = await buildMoveOperation(
        mmproj.filePath,
        destPath,
        'mmproj',
        group.family,
        group.modelName,
        plannedDestinations
      );
      operations.push(op);
      if (op.status === 'conflict') {
        conflicts.push(op);
      }
    }

    // 3. Plan shared mtp (`model-draft`) files at `<rootDir>/<family>/<modelName>/<fileName>`
    for (const mtp of group.mtpFiles) {
      const destPath = computeTargetFilePath(
        scanResult.rootDir,
        group.family,
        group.modelName,
        mtp.fileName
      );
      const op = await buildMoveOperation(
        mtp.filePath,
        destPath,
        'mtp',
        group.family,
        group.modelName,
        plannedDestinations
      );
      operations.push(op);
      if (op.status === 'conflict') {
        conflicts.push(op);
      }
    }
  }

  return {
    rootDir: scanResult.rootDir,
    operations,
    orphanFiles: scanResult.orphanAuxFiles,
    conflicts,
  };
}

async function buildMoveOperation(
  sourcePath: string,
  destinationPath: string,
  role: 'model' | 'mmproj' | 'mtp' | 'engram',
  family: string,
  modelName: string,
  plannedDestinations: Set<string>,
  quantization?: string,
  variantId?: string
): Promise<FileMoveOperation> {
  const resolvedSrc = path.resolve(sourcePath);
  const resolvedDest = path.resolve(destinationPath);

  if (resolvedSrc === resolvedDest) {
    plannedDestinations.add(resolvedDest);
    return {
      sourcePath: resolvedSrc,
      destinationPath: resolvedDest,
      role,
      family,
      modelName,
      quantization,
      variantId,
      status: 'already-organized',
    };
  }

  // Check if another file in this plan is already targeting the same destination
  if (plannedDestinations.has(resolvedDest)) {
    return {
      sourcePath: resolvedSrc,
      destinationPath: resolvedDest,
      role,
      family,
      modelName,
      quantization,
      variantId,
      status: 'conflict',
      errorMessage: 'Multiple source files map to the same destination path',
    };
  }

  // Check if a different file already exists on disk at destinationPath
  if (await pathExists(resolvedDest)) {
    return {
      sourcePath: resolvedSrc,
      destinationPath: resolvedDest,
      role,
      family,
      modelName,
      quantization,
      variantId,
      status: 'conflict',
      errorMessage: 'Destination file already exists on disk',
    };
  }

  plannedDestinations.add(resolvedDest);
  return {
    sourcePath: resolvedSrc,
    destinationPath: resolvedDest,
    role,
    family,
    modelName,
    quantization,
    variantId,
    status: 'pending',
  };
}

/**
 * Creates a file-boundary controller for pausing, resuming, or cancelling
 * an in-progress `executeOrganizationPlan` run between file moves.
 */
export function createOrganizationController(): OrganizationExecutionController {
  let paused = false;
  let cancelled = false;
  let resumeWaiters: Array<() => void> = [];

  const flushWaiters = () => {
    const waiters = resumeWaiters;
    resumeWaiters = [];
    for (const resolve of waiters) {
      resolve();
    }
  };

  return {
    get isPaused() {
      return paused;
    },
    get isCancelled() {
      return cancelled;
    },
    pause() {
      if (!cancelled) {
        paused = true;
      }
    },
    resume() {
      if (paused) {
        paused = false;
        flushWaiters();
      }
    },
    togglePause() {
      if (paused) {
        this.resume();
      } else {
        this.pause();
      }
    },
    cancel() {
      cancelled = true;
      paused = false;
      flushWaiters();
    },
    waitIfPaused(): Promise<void> {
      if (!paused || cancelled) {
        return Promise.resolve();
      }
      return new Promise<void>((resolve) => {
        resumeWaiters.push(resolve);
      });
    },
  };
}

export interface ExecuteOrganizationOptions {
  controller?: OrganizationExecutionController;
  onProgress?: (progress: OrganizationProgressState) => void;
  /** Optional delay (ms) between file moves so UI can render and accept pause/cancel keys */
  interFileDelayMs?: number;
  /** Optional set of resolved source file paths the user chose to skip during organization */
  skippedSourcePaths?: ReadonlySet<string>;
}

/**
 * Returns the resolved source path(s) to toggle when skipping/unskipping a single
 * planned operation. For multi-part sharded models (`variantId` shared by multiple ops),
 * returns all sibling shard paths so shards are never accidentally split across folders.
 */
export function getPlanSourcePathsForToggle(
  plan: OrganizationPlan,
  op: FileMoveOperation
): string[] {
  if (op.variantId) {
    const siblings = plan.operations.filter(
      (candidate) =>
        candidate.variantId === op.variantId &&
        (candidate.status === 'pending' || candidate.status === 'skipped')
    );
    if (siblings.length > 1) {
      return siblings.map((s) => path.resolve(s.sourcePath));
    }
  }
  return [path.resolve(op.sourcePath)];
}

/**
 * Returns a new `OrganizationPlan` where any `'pending'` operation whose resolved
 * `sourcePath` is in `skippedSourcePaths` is marked as `'skipped'`.
 * Does not mutate the original plan.
 */
export function applySkippedSourcePaths(
  plan: OrganizationPlan,
  skippedSourcePaths: ReadonlySet<string>
): OrganizationPlan {
  if (skippedSourcePaths.size === 0) {
    return {
      ...plan,
      operations: plan.operations.map((op) => ({ ...op })),
    };
  }

  const normalizedSkipped = new Set(
    Array.from(skippedSourcePaths).map((p) => path.resolve(p))
  );

  // If any shard of a multi-part variant is skipped, skip all sibling pending shards too
  const skippedVariantIds = new Set<string>();
  for (const op of plan.operations) {
    if (op.variantId && normalizedSkipped.has(path.resolve(op.sourcePath))) {
      skippedVariantIds.add(op.variantId);
    }
  }

  const operations = plan.operations.map((op) => {
    const resolvedSrc = path.resolve(op.sourcePath);
    if (
      op.status === 'pending' &&
      (normalizedSkipped.has(resolvedSrc) ||
        (op.variantId !== undefined && skippedVariantIds.has(op.variantId)))
    ) {
      return { ...op, status: 'skipped' as const };
    }
    return { ...op };
  });

  return {
    ...plan,
    operations,
  };
}

/**
 * Matches planned operations against user-provided skip patterns (glob `*` or case-insensitive substring
 * matched against relative path, filename, modelName, or family) and returns matching resolved source paths.
 */
export function matchSkipPatterns(
  plan: OrganizationPlan,
  patterns: string[]
): Set<string> {
  const matched = new Set<string>();
  const cleanedPatterns = patterns.map((p) => p.trim()).filter(Boolean);
  if (cleanedPatterns.length === 0) return matched;

  const regexes = cleanedPatterns.map((pat) => {
    if (pat.includes('*') || pat.includes('?')) {
      const escaped = pat
        .replace(/[.+^${}()|[\]\\]/g, '\\$&')
        .replace(/\*/g, '.*')
        .replace(/\?/g, '.');
      return new RegExp(`^${escaped}$`, 'i');
    }
    const escaped = pat.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    return new RegExp(escaped, 'i');
  });

  for (const op of plan.operations) {
    if (op.status !== 'pending') continue;
    const relSrc = path.relative(plan.rootDir, op.sourcePath);
    const fileName = path.basename(op.sourcePath);
    const candidates = [relSrc, fileName, op.modelName, op.family, op.variantId ?? ''];
    if (regexes.some((rx) => candidates.some((c) => c && rx.test(c)))) {
      for (const p of getPlanSourcePathsForToggle(plan, op)) {
        matched.add(p);
      }
    }
  }

  return matched;
}

/**
 * Executes a planned `OrganizationPlan` by moving files in-place (`fs.rename`)
 * one file at a time (supporting pause/continue and cancel between files)
 * and pruning any empty directories left behind under `plan.rootDir`.
 */
export async function executeOrganizationPlan(
  plan: OrganizationPlan,
  options?: ExecuteOrganizationOptions
): Promise<OrganizationResult> {
  const controller = options?.controller;
  const onProgress = options?.onProgress;
  const interFileDelayMs = options?.interFileDelayMs ?? 0;

  // Apply any user-selected skips before computing progress totals
  if (options?.skippedSourcePaths && options.skippedSourcePaths.size > 0) {
    const normalizedSkipped = new Set(
      Array.from(options.skippedSourcePaths).map((p) => path.resolve(p))
    );
    const skippedVariantIds = new Set<string>();
    for (const op of plan.operations) {
      if (op.variantId && normalizedSkipped.has(path.resolve(op.sourcePath))) {
        skippedVariantIds.add(op.variantId);
      }
    }
    for (const op of plan.operations) {
      if (
        op.status === 'pending' &&
        (normalizedSkipped.has(path.resolve(op.sourcePath)) ||
          (op.variantId !== undefined && skippedVariantIds.has(op.variantId)))
      ) {
        op.status = 'skipped';
      }
    }
  }

  let movedCount = 0;
  let skippedCount = 0;
  let completedFiles = 0;
  const errors: Array<{ operation: FileMoveOperation; error: string }> = [];
  const sourceDirs = new Set<string>();

  const pendingTotal = plan.operations.filter((op) => op.status === 'pending').length;
  const totalFiles = pendingTotal;

  const emitProgress = (
    status: OrganizationProgressState['status'],
    currentFile?: string,
    currentDest?: string,
    removedDirsCount = 0
  ) => {
    onProgress?.({
      status,
      completedFiles,
      totalFiles,
      movedCount,
      skippedCount,
      removedDirsCount,
      errorCount: errors.length,
      currentFile,
      currentDest,
    });
  };

  emitProgress(controller?.isPaused ? 'paused' : 'running');

  let activeShardVariantId: string | undefined;

  for (let opIdx = 0; opIdx < plan.operations.length; opIdx++) {
    const op = plan.operations[opIdx]!;
    if (op.status === 'already-organized' || op.status === 'skipped') {
      skippedCount++;
      continue;
    }
    if (op.status === 'conflict') {
      skippedCount++;
      errors.push({
        operation: op,
        error: op.errorMessage ?? 'Conflict prevented moving file',
      });
      continue;
    }

    // Only honor pause/cancel boundaries between distinct variants so we don't leave
    // a multi-part sharded model half-moved across two directories.
    const continuingSameShardSet =
      Boolean(activeShardVariantId) && op.variantId === activeShardVariantId;

    if (!continuingSameShardSet) {
      if (controller?.isCancelled) {
        break;
      }
      if (controller?.isPaused) {
        emitProgress(
          'paused',
          path.relative(plan.rootDir, op.sourcePath),
          path.relative(plan.rootDir, op.destinationPath)
        );
        await controller.waitIfPaused();
        if (controller.isCancelled) {
          break;
        }
      }
    }

    activeShardVariantId = op.variantId;

    const relSrc = path.relative(plan.rootDir, op.sourcePath);
    const relDest = path.relative(plan.rootDir, op.destinationPath);
    emitProgress('running', relSrc, relDest);

    try {
      const destDir = path.dirname(op.destinationPath);
      await fs.mkdir(destDir, { recursive: true });
      await fs.rename(op.sourcePath, op.destinationPath);
      op.status = 'moved';
      movedCount++;
      completedFiles++;
      sourceDirs.add(path.dirname(op.sourcePath));
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      op.status = 'error';
      op.errorMessage = message;
      completedFiles++;
      errors.push({ operation: op, error: message });
    }

    emitProgress(controller?.isPaused ? 'paused' : 'running', relSrc, relDest);

    if (interFileDelayMs > 0 && !controller?.isCancelled) {
      await new Promise((resolve) => setTimeout(resolve, interFileDelayMs));
    }

    // Check whether the next pending operation belongs to the same multi-part shard set
    const nextPendingOp = plan.operations
      .slice(opIdx + 1)
      .find((candidate) => candidate.status === 'pending');
    const moreShardsInSameSet =
      Boolean(op.variantId) && nextPendingOp?.variantId === op.variantId;

    if (!moreShardsInSameSet) {
      activeShardVariantId = undefined;
      if (controller?.isPaused && !controller?.isCancelled) {
        emitProgress('paused', relSrc, relDest);
        await controller.waitIfPaused();
      }
      if (controller?.isCancelled) {
        break;
      }
    }
  }

  emitProgress('cleaning-dirs');
  const removedDirsCount = await pruneEmptyDirectories(plan.rootDir, sourceDirs);
  const cancelled = Boolean(controller?.isCancelled);

  emitProgress(cancelled ? 'cancelled' : 'completed', undefined, undefined, removedDirsCount);

  return {
    movedCount,
    skippedCount,
    removedDirsCount,
    errors,
    cancelled,
  };
}

/**
 * Removes empty directories starting from the deepest moved source directories up to (but not including) `rootDir`.
 */
async function pruneEmptyDirectories(rootDir: string, candidateDirs: Set<string>): Promise<number> {
  const resolvedRoot = path.resolve(rootDir);
  let removed = 0;

  // Sort deepest paths first
  const sortedDirs = Array.from(candidateDirs).sort((a, b) => b.length - a.length);

  for (const startDir of sortedDirs) {
    let current = path.resolve(startDir);
    while (current.startsWith(resolvedRoot) && current !== resolvedRoot) {
      try {
        const entries = await fs.readdir(current);
        if (entries.length === 0) {
          await fs.rmdir(current);
          removed++;
          current = path.dirname(current);
        } else {
          break;
        }
      } catch {
        break;
      }
    }
  }

  return removed;
}

/**
 * Collects all unique GGUF file paths belonging to a `ModelGroup`
 * (all variant shards, shared `mmproj` files, and shared `mtp` files).
 */
export function collectGroupFilePaths(group: ModelGroup): string[] {
  const paths = new Set<string>();
  for (const variant of group.variants) {
    for (const shard of variant.allShardFiles) {
      paths.add(shard.filePath);
    }
    for (const engram of variant.engramFiles ?? []) {
      paths.add(engram.filePath);
    }
  }
  for (const mm of group.mmprojFiles) {
    paths.add(mm.filePath);
  }
  for (const mtp of group.mtpFiles) {
    paths.add(mtp.filePath);
  }
  return Array.from(paths);
}

/**
 * Permanently deletes the specified model file paths from disk (`fs.unlink`)
 * and prunes any empty directories left behind under `rootDir`.
 */
export async function deleteModelFiles(
  rootDir: string,
  filePaths: string[]
): Promise<ModelDeletionResult> {
  const uniquePaths = Array.from(new Set(filePaths.map((p) => path.resolve(p))));
  let deletedCount = 0;
  const errors: Array<{ filePath: string; error: string }> = [];
  const sourceDirs = new Set<string>();

  for (const filePath of uniquePaths) {
    try {
      await fs.unlink(filePath);
      deletedCount++;
      sourceDirs.add(path.dirname(filePath));
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      errors.push({ filePath, error: message });
    }
  }

  const removedDirsCount = await pruneEmptyDirectories(rootDir, sourceDirs);

  return {
    deletedCount,
    removedDirsCount,
    errors,
  };
}

