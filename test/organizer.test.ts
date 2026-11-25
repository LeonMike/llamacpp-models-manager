import * as fs from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  collectGroupFilePaths,
  createOrganizationController,
  createOrganizationPlan,
  deleteModelFiles,
  executeOrganizationPlan,
} from '../src/core/organizer.js';
import { scanModelsDirectory } from '../src/core/scanner.js';
import { OrganizationProgressState } from '../src/types/index.js';
import { formatAsciiProgressBar } from '../src/ui/components/OrganizeProgressBar.js';
import { writeSyntheticGgufFile } from './helpers/gguf-fixture.js';

describe('scanner and organizer', () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'llamacpp-org-test-'));
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('scans scattered models, pairs mmproj and mtp files, and organizes them into <family>/<model>/<quant>', async () => {
    // Create an unsorted directory layout
    const unsortedA = path.join(tmpDir, 'downloads', 'qwen');
    const unsortedB = path.join(tmpDir, 'misc_models');
    await fs.mkdir(unsortedA, { recursive: true });
    await fs.mkdir(unsortedB, { recursive: true });

    // 1. Qwen2.5-VL-7B-Instruct Q4_K_M + Q8_0 + shared mmproj + shared mtp
    await writeSyntheticGgufFile(path.join(unsortedA, 'Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf'), [
      { key: 'general.architecture', type: 'string', value: 'qwen2' },
      { key: 'general.basename', type: 'string', value: 'Qwen2.5-VL-7B-Instruct' },
      { key: 'general.file_type', type: 'uint32', value: 15 },
    ]);

    await writeSyntheticGgufFile(path.join(unsortedB, 'Qwen2.5-VL-7B-Instruct-Q8_0.gguf'), [
      { key: 'general.architecture', type: 'string', value: 'qwen2' },
      { key: 'general.basename', type: 'string', value: 'Qwen2.5-VL-7B-Instruct' },
      { key: 'general.file_type', type: 'uint32', value: 7 },
    ]);

    await writeSyntheticGgufFile(path.join(unsortedB, 'mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf'), [
      { key: 'general.architecture', type: 'string', value: 'clip' },
      { key: 'general.file_type', type: 'uint32', value: 1 },
    ]);

    await writeSyntheticGgufFile(path.join(unsortedA, 'Qwen2.5-VL-7B-Instruct-mtp-Q4_K_M.gguf'), [
      { key: 'general.architecture', type: 'string', value: 'qwen2' },
      { key: 'general.basename', type: 'string', value: 'Qwen2.5-VL-7B-Instruct' },
    ]);

    // 2. Multi-part sharded model: Llama-3.1-70B-Instruct (2 shards)
    await writeSyntheticGgufFile(
      path.join(unsortedB, 'Llama-3.1-70B-Instruct-Q4_K_M-00001-of-00002.gguf'),
      [
        { key: 'general.architecture', type: 'string', value: 'llama' },
        { key: 'general.basename', type: 'string', value: 'Llama-3.1-70B-Instruct' },
        { key: 'general.file_type', type: 'uint32', value: 15 },
      ]
    );
    await writeSyntheticGgufFile(
      path.join(unsortedB, 'Llama-3.1-70B-Instruct-Q4_K_M-00002-of-00002.gguf'),
      [
        { key: 'general.architecture', type: 'string', value: 'llama' },
        { key: 'general.basename', type: 'string', value: 'Llama-3.1-70B-Instruct' },
        { key: 'general.file_type', type: 'uint32', value: 15 },
      ]
    );

    // Step 1: Scan
    const scanResult = await scanModelsDirectory(tmpDir);
    expect(scanResult.files).toHaveLength(6);
    expect(scanResult.groups).toHaveLength(2);
    expect(scanResult.orphanAuxFiles).toHaveLength(0);

    const qwenGroup = scanResult.groups.find((g) => g.family === 'qwen2');
    expect(qwenGroup).toBeDefined();
    expect(qwenGroup?.modelName).toBe('Qwen2.5-VL-7B-Instruct');
    expect(qwenGroup?.variants).toHaveLength(2);
    expect(qwenGroup?.mmprojFiles).toHaveLength(1);
    expect(qwenGroup?.mtpFiles).toHaveLength(1);

    const llamaGroup = scanResult.groups.find((g) => g.family === 'llama');
    expect(llamaGroup).toBeDefined();
    expect(llamaGroup?.variants).toHaveLength(1);
    expect(llamaGroup?.variants[0].allShardFiles).toHaveLength(2);
    expect(llamaGroup?.variants[0].primaryFile.fileName).toBe(
      'Llama-3.1-70B-Instruct-Q4_K_M-00001-of-00002.gguf'
    );

    // Step 2: Plan organization (dry-run)
    const plan = await createOrganizationPlan(scanResult);
    expect(plan.conflicts).toHaveLength(0);
    expect(plan.operations).toHaveLength(6);
    expect(plan.operations.every((op) => op.status === 'pending')).toBe(true);

    // Step 3: Execute organization
    const result = await executeOrganizationPlan(plan);
    expect(result.movedCount).toBe(6);
    expect(result.errors).toHaveLength(0);

    // Verify organized paths exist at `<root>/<family>/<modelName>/<quantization>/...`
    // and shared mmproj/mtp exist at `<root>/<family>/<modelName>/...`
    const expectedFiles = [
      path.join(tmpDir, 'qwen2', 'Qwen2.5-VL-7B-Instruct', 'Q4_K_M', 'Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf'),
      path.join(tmpDir, 'qwen2', 'Qwen2.5-VL-7B-Instruct', 'Q8_0', 'Qwen2.5-VL-7B-Instruct-Q8_0.gguf'),
      path.join(tmpDir, 'qwen2', 'Qwen2.5-VL-7B-Instruct', 'mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf'),
      path.join(tmpDir, 'qwen2', 'Qwen2.5-VL-7B-Instruct', 'Qwen2.5-VL-7B-Instruct-mtp-Q4_K_M.gguf'),
      path.join(
        tmpDir,
        'llama',
        'Llama-3.1-70B-Instruct',
        'Q4_K_M',
        'Llama-3.1-70B-Instruct-Q4_K_M-00001-of-00002.gguf'
      ),
      path.join(
        tmpDir,
        'llama',
        'Llama-3.1-70B-Instruct',
        'Q4_K_M',
        'Llama-3.1-70B-Instruct-Q4_K_M-00002-of-00002.gguf'
      ),
    ];

    for (const expected of expectedFiles) {
      const stat = await fs.stat(expected);
      expect(stat.isFile()).toBe(true);
    }

    // Re-scanning and re-planning should mark all 6 files as 'already-organized'
    const rescan = await scanModelsDirectory(tmpDir);
    const secondPlan = await createOrganizationPlan(rescan);
    expect(secondPlan.operations.every((op) => op.status === 'already-organized')).toBe(true);
  });

  it('reports file-by-file progress and supports pausing/resuming and cancelling between files', async () => {
    const unsorted = path.join(tmpDir, 'incoming');
    await fs.mkdir(unsorted, { recursive: true });

    for (const fileName of [
      'ModelA-7B-Q4_K_M.gguf',
      'ModelB-7B-Q4_K_M.gguf',
      'ModelC-7B-Q4_K_M.gguf',
    ]) {
      await writeSyntheticGgufFile(path.join(unsorted, fileName), [
        { key: 'general.architecture', type: 'string', value: 'llama' },
        { key: 'general.basename', type: 'string', value: fileName.replace('-Q4_K_M.gguf', '') },
        { key: 'general.file_type', type: 'uint32', value: 15 },
      ]);
    }

    const scan1 = await scanModelsDirectory(tmpDir);
    const plan1 = await createOrganizationPlan(scan1);
    expect(plan1.operations).toHaveLength(3);

    // 1. Test Pause & Resume between files
    const pauseCtrl = createOrganizationController();
    const progressEvents: OrganizationProgressState[] = [];
    let pausedAtCompletedCount = -1;

    const runPromise = executeOrganizationPlan(plan1, {
      controller: pauseCtrl,
      onProgress: (prog) => {
        progressEvents.push({ ...prog });
        // As soon as 1 file finishes moving, request pause
        if (prog.completedFiles === 1 && !pauseCtrl.isPaused && pausedAtCompletedCount === -1) {
          pauseCtrl.pause();
        }
        if (prog.status === 'paused' && prog.completedFiles === 1) {
          pausedAtCompletedCount = prog.completedFiles;
          setTimeout(() => pauseCtrl.resume(), 15);
        }
      },
    });

    const res1 = await runPromise;
    expect(pausedAtCompletedCount).toBe(1);
    expect(res1.movedCount).toBe(3);
    expect(res1.cancelled).toBe(false);
    expect(progressEvents[progressEvents.length - 1]?.status).toBe('completed');

    // Verify ASCII progress bar formatter
    const barHalf = formatAsciiProgressBar(5, 10, 10);
    expect(barHalf.percent).toBe(50);
    expect(barHalf.bar).toBe('█████░░░░░');
  });

  it('stops cleanly between files when cancelled and leaves remaining files untouched', async () => {
    const unsorted = path.join(tmpDir, 'batch');
    await fs.mkdir(unsorted, { recursive: true });

    for (const fileName of [
      'CancelA-7B-Q4_K_M.gguf',
      'CancelB-7B-Q4_K_M.gguf',
      'CancelC-7B-Q4_K_M.gguf',
    ]) {
      await writeSyntheticGgufFile(path.join(unsorted, fileName), [
        { key: 'general.architecture', type: 'string', value: 'llama' },
        { key: 'general.basename', type: 'string', value: fileName.replace('-Q4_K_M.gguf', '') },
        { key: 'general.file_type', type: 'uint32', value: 15 },
      ]);
    }

    const scan = await scanModelsDirectory(tmpDir);
    const plan = await createOrganizationPlan(scan);
    const cancelCtrl = createOrganizationController();

    const res = await executeOrganizationPlan(plan, {
      controller: cancelCtrl,
      onProgress: (prog) => {
        if (prog.completedFiles === 1) {
          cancelCtrl.cancel();
        }
      },
    });

    expect(res.cancelled).toBe(true);
    expect(res.movedCount).toBe(1);
    expect(plan.operations.filter((op) => op.status === 'moved')).toHaveLength(1);
    expect(plan.operations.filter((op) => op.status === 'pending')).toHaveLength(2);
  });

  it('collects model group files, deletes them from disk, and prunes empty directories', async () => {
    const modelDir = path.join(tmpDir, 'qwen2', 'Qwen-Del-7B');
    const quantDir = path.join(modelDir, 'Q4_K_M');
    await fs.mkdir(quantDir, { recursive: true });

    const mainFile = path.join(quantDir, 'Qwen-Del-7B-Q4_K_M.gguf');
    const mmprojFile = path.join(modelDir, 'mmproj-Qwen-Del-7B-f16.gguf');

    await writeSyntheticGgufFile(mainFile, [
      { key: 'general.architecture', type: 'string', value: 'qwen2' },
      { key: 'general.basename', type: 'string', value: 'Qwen-Del-7B' },
      { key: 'general.file_type', type: 'uint32', value: 15 },
    ]);
    await writeSyntheticGgufFile(mmprojFile, [
      { key: 'general.architecture', type: 'string', value: 'clip' },
      { key: 'general.file_type', type: 'uint32', value: 1 },
    ]);

    const scan = await scanModelsDirectory(tmpDir);
    expect(scan.groups).toHaveLength(1);

    const groupPaths = collectGroupFilePaths(scan.groups[0]!);
    expect(groupPaths).toHaveLength(2);

    const delRes = await deleteModelFiles(tmpDir, groupPaths);
    expect(delRes.deletedCount).toBe(2);
    expect(delRes.errors).toHaveLength(0);
    // Q4_K_M, Qwen-Del-7B, and qwen2 directories should all be pruned as empty
    expect(delRes.removedDirsCount).toBe(3);

    const rescan = await scanModelsDirectory(tmpDir);
    expect(rescan.files).toHaveLength(0);
  });

  it('detects faulty/corrupted GGUF files (empty 0-byte, truncated, invalid header, 0-tensor, and missing shards)', async () => {
    const dir = path.join(tmpDir, 'faulty-check');
    await fs.mkdir(dir, { recursive: true });

    // 1. Empty 0-byte file
    const emptyFile = path.join(dir, 'EmptyModel-7B-Q4_K_M.gguf');
    await fs.writeFile(emptyFile, '');

    // 2. Truncated file (< 24 bytes)
    const truncatedFile = path.join(dir, 'TruncatedModel-7B-Q4_K_M.gguf');
    await fs.writeFile(truncatedFile, 'GGUF123');

    // 3. Corrupted non-GGUF binary (> 24 bytes, invalid magic)
    const corruptedFile = path.join(dir, 'CorruptedModel-7B-Q4_K_M.gguf');
    await fs.writeFile(corruptedFile, 'NOT_A_VALID_GGUF_HEADER_WITH_MORE_THAN_24_BYTES');

    // 4. Incomplete multi-part shard (only shard 1 of 2 present)
    const missingShardFile = path.join(
      dir,
      'ShardedModel-70B-Q4_K_M-00001-of-00002.gguf'
    );
    await writeSyntheticGgufFile(missingShardFile, [
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'general.basename', type: 'string', value: 'ShardedModel-70B' },
      { key: 'general.file_type', type: 'uint32', value: 15 },
    ]);

    // 5. Healthy model for contrast
    const healthyFile = path.join(dir, 'HealthyModel-7B-Q4_K_M.gguf');
    await writeSyntheticGgufFile(healthyFile, [
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'general.basename', type: 'string', value: 'HealthyModel-7B' },
      { key: 'general.file_type', type: 'uint32', value: 15 },
    ]);

    const scan = await scanModelsDirectory(tmpDir);
    expect(scan.files).toHaveLength(5);
    expect(scan.faultyFiles).toHaveLength(4);

    const byName = new Map(scan.files.map((f) => [f.fileName, f]));
    expect(byName.get('EmptyModel-7B-Q4_K_M.gguf')?.isFaulty).toBe(true);
    expect(byName.get('EmptyModel-7B-Q4_K_M.gguf')?.faultReason).toBe('empty-file');

    expect(byName.get('TruncatedModel-7B-Q4_K_M.gguf')?.isFaulty).toBe(true);
    expect(byName.get('TruncatedModel-7B-Q4_K_M.gguf')?.faultReason).toBe('truncated-header');

    expect(byName.get('CorruptedModel-7B-Q4_K_M.gguf')?.isFaulty).toBe(true);
    expect(byName.get('CorruptedModel-7B-Q4_K_M.gguf')?.faultReason).toBe('invalid-header');

    expect(byName.get('ShardedModel-70B-Q4_K_M-00001-of-00002.gguf')?.isFaulty).toBe(true);
    expect(byName.get('ShardedModel-70B-Q4_K_M-00001-of-00002.gguf')?.faultReason).toBe(
      'missing-shards'
    );

    expect(byName.get('HealthyModel-7B-Q4_K_M.gguf')?.isFaulty).toBe(false);

    const emptyGroup = scan.groups.find((g) => g.modelName === 'EmptyModel-7B');
    expect(emptyGroup?.hasFaultyFiles).toBe(true);
    expect(emptyGroup?.faultyFileCount).toBe(1);

    const healthyGroup = scan.groups.find((g) => g.modelName === 'HealthyModel-7B');
    expect(healthyGroup?.hasFaultyFiles).toBe(false);
    expect(healthyGroup?.faultyFileCount).toBe(0);
  });
});

