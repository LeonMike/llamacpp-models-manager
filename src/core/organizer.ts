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
    // 1. Plan main model quantization variants (including all shards)
    for (const variant of group.variants) {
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
          variant.quantization
        );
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
  role: 'model' | 'mmproj' | 'mtp',
  family: string,
  modelName: string,
  plannedDestinations: Set<string>,
  quantization?: string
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

  for (const op of plan.operations) {
    if (op.status === 'already-organized') {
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

    // Check cancel/pause boundary BEFORE starting the next file move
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

    // Check pause boundary right AFTER finishing the file move
    if (controller?.isPaused && !controller?.isCancelled) {
      emitProgress('paused', relSrc, relDest);
      await controller.waitIfPaused();
    }
    if (controller?.isCancelled) {
      break;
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

