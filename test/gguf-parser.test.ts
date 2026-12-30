import * as fs from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import {
  computeMaxMoeCpuLayers,
  detectModelFamily,
  detectModelRole,
  detectMoeModel,
  detectQuantization,
  detectSpecDraftType,
  estimateKvCacheBytesPerToken,
  inspectGgufFile,
  parseShardInfo,
  readGgufHeader,
} from '../src/core/gguf-parser.js';
import { buildModelInfoLines } from '../src/ui/components/ModelInfoModal.js';
import { writeSyntheticGgufFile } from './helpers/gguf-fixture.js';

describe('gguf-parser', () => {
  let tmpDir: string;

  beforeEach(async () => {
    tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'llamacpp-gguf-test-'));
  });

  afterEach(async () => {
    await fs.rm(tmpDir, { recursive: true, force: true });
  });

  it('reads binary GGUF v3 header metadata including arrays and general.* keys', async () => {
    const filePath = path.join(tmpDir, 'Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf');
    await writeSyntheticGgufFile(filePath, [
      { key: 'general.architecture', type: 'string', value: 'qwen2vl' },
      { key: 'general.basename', type: 'string', value: 'Qwen2.5-VL-7B-Instruct' },
      { key: 'general.name', type: 'string', value: 'Qwen2.5 VL 7B Instruct' },
      { key: 'general.size_label', type: 'string', value: '7B' },
      { key: 'general.file_type', type: 'uint32', value: 15 }, // 15 -> Q4_K_M
      { key: 'tokenizer.ggml.tokens', type: 'string_array', value: ['<unk>', '<s>', '</s>'] },
      { key: 'general.quantization_version', type: 'uint32', value: 2 },
    ]);

    const header = await readGgufHeader(filePath);
    expect(header).not.toBeNull();
    expect(header?.version).toBe(3);
    expect(header?.architecture).toBe('qwen2vl');
    expect(header?.basename).toBe('Qwen2.5-VL-7B-Instruct');
    expect(header?.fileType).toBe(15);
    expect(header?.quantizationVersion).toBe(2);
  });

  it('returns null when reading a non-GGUF file and falls back to filename heuristics', async () => {
    const fakeFile = path.join(tmpDir, 'Llama-3.3-70B-Instruct-Q8_0.gguf');
    await fs.writeFile(fakeFile, 'NOT_A_GGUF_HEADER_AT_ALL');

    const header = await readGgufHeader(fakeFile);
    expect(header).toBeNull();

    const inspected = await inspectGgufFile(fakeFile);
    expect(inspected.headerParsed).toBe(false);
    expect(inspected.role).toBe('model');
    expect(inspected.family).toBe('llama');
    expect(inspected.modelName).toBe('Llama-3.3-70B-Instruct');
    expect(inspected.quantization).toBe('Q8_0');
  });

  it('detects mmproj files from both CLIP header architecture and filename', async () => {
    const clipFile = path.join(tmpDir, 'vision-encoder-f16.gguf');
    await writeSyntheticGgufFile(clipFile, [
      { key: 'general.architecture', type: 'string', value: 'clip' },
      { key: 'clip.has_vision_encoder', type: 'bool', value: true },
      { key: 'general.file_type', type: 'uint32', value: 1 }, // F16
    ]);

    const inspectedClip = await inspectGgufFile(clipFile);
    expect(inspectedClip.role).toBe('mmproj');
    expect(inspectedClip.quantization).toBe('F16');

    expect(detectModelRole('mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf', null)).toBe('mmproj');
  });

  it('detects mtp / draft models from filename and header', async () => {
    const mtpFile = path.join(tmpDir, 'DeepSeek-V3-mtp-Q4_K_M.gguf');
    await writeSyntheticGgufFile(mtpFile, [
      { key: 'general.architecture', type: 'string', value: 'deepseek2' },
      { key: 'general.basename', type: 'string', value: 'DeepSeek-V3' },
      { key: 'general.file_type', type: 'uint32', value: 15 },
    ]);

    const inspectedMtp = await inspectGgufFile(mtpFile);
    expect(inspectedMtp.role).toBe('mtp');
    expect(inspectedMtp.family).toBe('deepseek2');
    expect(inspectedMtp.modelName).toBe('DeepSeek-V3');
    expect(inspectedMtp.quantization).toBe('Q4_K_M');
  });

  it('parses multi-part shard filenames accurately', () => {
    const shard = parseShardInfo('Llama-3.1-405B-Q4_K_M-00001-of-00005.gguf');
    expect(shard).toEqual({
      baseFilename: 'Llama-3.1-405B-Q4_K_M.gguf',
      index: 1,
      total: 5,
    });

    expect(detectQuantization('Llama-3.1-405B-Q4_K_M-00001-of-00005.gguf', null)).toBe('Q4_K_M');
    expect(detectModelFamily('Gemma-3-27B-it-BF16.gguf', null)).toBe('gemma3');
  });

  it('parses Qwen4 Unsloth Dynamic (UD-*) multi-part shards and falls back to GGUF split.* header keys', async () => {
    const shard1 = parseShardInfo('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
    const shard2 = parseShardInfo('Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf');
    expect(shard1).toEqual({
      baseFilename: 'Qwen4-35B-A3B-UD-Q4_K_M.gguf',
      index: 1,
      total: 2,
    });
    expect(shard2).toEqual({
      baseFilename: 'Qwen4-35B-A3B-UD-Q4_K_M.gguf',
      index: 2,
      total: 2,
    });

    const f1 = path.join(tmpDir, 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
    await writeSyntheticGgufFile(f1, [
      { key: 'general.architecture', type: 'string', value: 'qwen4moe' },
      { key: 'general.basename', type: 'string', value: 'Qwen4-35B-A3B' },
      { key: 'qwen4moe.expert_count', type: 'uint32', value: 128 },
      { key: 'split.no', type: 'uint16', value: 0 },
      { key: 'split.count', type: 'uint16', value: 2 },
    ]);

    const inspected = await inspectGgufFile(f1);
    expect(inspected.family).toBe('qwen4moe');
    expect(inspected.modelName).toBe('Qwen4-35B-A3B');
    expect(inspected.quantization).toBe('UD-Q4_K_M');
    expect(inspected.isMoe).toBe(true);
    expect(inspected.shard).toEqual(shard1);

    // Filename-only fallback for Qwen4 family and UD-* quant
    expect(detectModelFamily('Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', null)).toBe('qwen4');
    expect(detectQuantization('Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf', null)).toBe('UD-Q4_K_M');

    // Header split.no / split.count fallback when filename lacks -00001-of-00002 suffix
    const nonStandardSplit = path.join(tmpDir, 'CustomSplitModel-Q4_K_M.gguf');
    await writeSyntheticGgufFile(nonStandardSplit, [
      { key: 'general.architecture', type: 'string', value: 'llama' },
      { key: 'split.no', type: 'uint16', value: 1 },
      { key: 'split.count', type: 'uint16', value: 3 },
    ]);
    const inspectedSplit = await inspectGgufFile(nonStandardSplit);
    expect(inspectedSplit.shard).toEqual({
      index: 2,
      total: 3,
      baseFilename: 'CustomSplitModel-Q4_K_M.gguf',
    });
  });

  it('detects engram .gguf_file sidecars (both raw binary and GGUF-header) and extracts referencedFiles from model metadata', async () => {
    // 1. Raw binary .gguf_file (no GGUF header) should NOT be flagged as invalid-header faulty
    const rawEngram = path.join(tmpDir, 'Qwen4-35B-A3B-engram-Q8_0.gguf_file');
    await fs.writeFile(rawEngram, Buffer.alloc(64, 0xab));

    const inspectedRaw = await inspectGgufFile(rawEngram);
    expect(inspectedRaw.role).toBe('engram');
    expect(inspectedRaw.family).toBe('qwen4');
    expect(inspectedRaw.modelName).toBe('Qwen4-35B-A3B');
    expect(inspectedRaw.quantization).toBe('Q8_0');
    expect(inspectedRaw.isFaulty).toBe(false);

    // 2. Main GGUF referencing an engram .gguf_file in its header KV metadata
    const mainModel = path.join(tmpDir, 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');
    await writeSyntheticGgufFile(mainModel, [
      { key: 'general.architecture', type: 'string', value: 'qwen4moe' },
      { key: 'general.basename', type: 'string', value: 'Qwen4-35B-A3B' },
      { key: 'qwen4moe.engram.file', type: 'string', value: 'Qwen4-35B-A3B-engram-Q8_0.gguf_file' },
    ]);

    const inspectedMain = await inspectGgufFile(mainModel);
    expect(inspectedMain.metadata.referencedFiles).toEqual([
      'Qwen4-35B-A3B-engram-Q8_0.gguf_file',
    ]);
  });

  it('detects Mixture-of-Experts (MoE) models via GGUF expert_count header or filename heuristics', async () => {
    const moeFile = path.join(tmpDir, 'Qwen3-30B-A3B-Q4_K_M.gguf');
    await writeSyntheticGgufFile(moeFile, [
      { key: 'general.architecture', type: 'string', value: 'qwen3moe' },
      { key: 'general.basename', type: 'string', value: 'Qwen3-30B-A3B' },
      { key: 'qwen3moe.expert_count', type: 'uint32', value: 128 },
      { key: 'qwen3moe.expert_used_count', type: 'uint32', value: 8 },
      { key: 'general.file_type', type: 'uint32', value: 15 },
    ]);

    const inspected = await inspectGgufFile(moeFile);
    expect(inspected.isMoe).toBe(true);
    expect(inspected.metadata.expertCount).toBe(128);
    expect(inspected.metadata.expertUsedCount).toBe(8);

    // Filename heuristics when header is not present
    expect(detectMoeModel('Mixtral-8x7B-Instruct-v0.1-Q4_K_M.gguf', null)).toBe(true);
    expect(detectMoeModel('Qwen3-30B-A3B-Q8_0.gguf', null)).toBe(true);
    expect(detectMoeModel('Llama-3.1-8B-Instruct-Q4_K_M.gguf', null)).toBe(false);
  });

  it('extracts extended GGUF metadata (context_length, block_count, attention, RoPE, chat template) and estimates KV cache', async () => {
    const filePath = path.join(tmpDir, 'Qwen3-30B-A3B-Q4_K_M.gguf');
    await writeSyntheticGgufFile(filePath, [
      { key: 'general.architecture', type: 'string', value: 'qwen3moe' },
      { key: 'general.name', type: 'string', value: 'Qwen3 30B A3B' },
      { key: 'general.author', type: 'string', value: 'Qwen' },
      { key: 'general.license', type: 'string', value: 'apache-2.0' },
      { key: 'qwen3moe.context_length', type: 'uint32', value: 131072 },
      { key: 'qwen3moe.block_count', type: 'uint32', value: 48 },
      { key: 'qwen3moe.leading_dense_block_count', type: 'uint32', value: 2 },
      { key: 'qwen3moe.embedding_length', type: 'uint32', value: 2048 },
      { key: 'qwen3moe.feed_forward_length', type: 'uint32', value: 6144 },
      { key: 'qwen3moe.attention.head_count', type: 'uint32', value: 32 },
      { key: 'qwen3moe.attention.head_count_kv', type: 'uint32', value: 4 },
      { key: 'qwen3moe.attention.key_length', type: 'uint32', value: 128 },
      { key: 'qwen3moe.attention.value_length', type: 'uint32', value: 128 },
      { key: 'qwen3moe.expert_count', type: 'uint32', value: 128 },
      { key: 'qwen3moe.expert_used_count', type: 'uint32', value: 8 },
      { key: 'tokenizer.ggml.model', type: 'string', value: 'gpt2' },
      {
        key: 'tokenizer.chat_template',
        type: 'string',
        value: '{% if enable_thinking %}<think>{{ content }}</think>{% endif %}',
      },
    ]);

    const header = await readGgufHeader(filePath);
    expect(header).not.toBeNull();
    expect(header?.contextLength).toBe(131072);
    expect(header?.blockCount).toBe(48);
    expect(header?.leadingDenseBlockCount).toBe(2);
    expect(header?.embeddingLength).toBe(2048);
    expect(header?.feedForwardLength).toBe(6144);
    expect(header?.attentionHeadCount).toBe(32);
    expect(header?.attentionHeadCountKv).toBe(4);
    expect(header?.attentionKeyLength).toBe(128);
    expect(header?.attentionValueLength).toBe(128);
    expect(header?.tokenizerModel).toBe('gpt2');
    expect(header?.hasChatTemplate).toBe(true);
    expect(header?.hasThinkingTemplate).toBe(true);
    expect(header?.author).toBe('Qwen');
    expect(header?.license).toBe('apache-2.0');

    // 48 total blocks - 2 leading dense blocks = 46 MoE layers
    expect(computeMaxMoeCpuLayers(header)).toBe(46);

    // KV cache per token @ f16/f16: 48 * 4 * (128*2 + 128*2) = 98,304 bytes/token
    expect(estimateKvCacheBytesPerToken(header, 'f16', 'f16')).toBe(98304);
  });

  it('auto-detects speculative draft spec-type from filename and header metadata', () => {
    expect(detectSpecDraftType(undefined, null)).toBeNull();
    expect(detectSpecDraftType('/models/DeepSeek-V3-mtp-Q4_K_M.gguf', null)?.specType).toBe(
      'draft-mtp'
    );
    expect(detectSpecDraftType('/models/Llama-3.3-eagle3-Q8_0.gguf', null)?.specType).toBe(
      'eagle3'
    );
    expect(detectSpecDraftType('/models/Qwen2.5-eagle-Q8_0.gguf', null)?.specType).toBe('eagle');
    expect(detectSpecDraftType('/models/Llama-3.2-1B-draft-Q4_K_M.gguf', null)?.specType).toBe(
      'draft'
    );
    expect(
      detectSpecDraftType('/models/Llama-3.2-1B-Q4_K_M.gguf', {
        architecture: 'llama',
        rawKv: {},
      })?.specType
    ).toBe('draft');
  });

  it('builds ModelInfoModal lines showing only limits for available configurations', () => {
    const denseLines = buildModelInfoLines({
      title: '[Llama-3.1-8B-Q4_K_M]',
      section: {
        sectionId: 'Llama-3.1-8B-Q4_K_M',
        model: '/models/Llama-3.1-8B-Q4_K_M.gguf',
        custom: {},
      },
      isMoe: false,
      ffnEnabled: true,
      modelMetadata: {
        architecture: 'llama',
        contextLength: 131072,
        blockCount: 32,
        rawKv: {},
      },
    });

    const denseLabels = denseLines.map((l) => l.label ?? l.text ?? '');
    expect(denseLabels).toContain('Max ctx-size');
    expect(denseLabels).toContain('Max n-gpu-layers');
    expect(denseLabels).toContain('Max n-cpu-ffn');
    expect(denseLabels).not.toContain('Max n-cpu-moe');
    expect(denseLabels).not.toContain('Max n-gpu-layers-draft');
    expect(denseLabels).not.toContain('Suggested spec-type');
    expect(denseLabels).not.toContain('Multimodal Projector (mmproj)');
    expect(denseLabels).not.toContain('Speculative Draft / MTP (model-draft)');

    const moeWithDraftLines = buildModelInfoLines({
      title: '[DeepSeek-V3-Q4_K_M-mtp]',
      section: {
        sectionId: 'DeepSeek-V3-Q4_K_M-mtp',
        model: '/models/DeepSeek-V3-Q4_K_M.gguf',
        'model-draft': '/models/DeepSeek-V3-mtp-Q4_K_M.gguf',
        custom: {},
      },
      isMoe: true,
      ffnEnabled: false,
      modelMetadata: {
        architecture: 'deepseek2',
        contextLength: 163840,
        blockCount: 61,
        leadingDenseBlockCount: 3,
        expertCount: 256,
        expertUsedCount: 8,
        rawKv: {},
      },
      draftMetadata: {
        architecture: 'deepseek2',
        blockCount: 4,
        rawKv: { 'general.type': 'mtp' },
      },
    });

    const moeLabels = moeWithDraftLines.map((l) => l.label ?? l.text ?? '');
    expect(moeLabels).toContain('Max n-cpu-moe');
    expect(moeLabels).not.toContain('Max n-cpu-ffn');
    expect(moeLabels).toContain('Max n-gpu-layers-draft');
    expect(moeLabels).toContain('Suggested spec-type');
    expect(moeLabels).toContain('Speculative Draft / MTP (model-draft)');
    const draftLayersRow = moeWithDraftLines.find((l) => l.label === 'Max n-gpu-layers-draft');
    expect(draftLayersRow?.value).toContain('0–4');
    const specRow = moeWithDraftLines.find((l) => l.label === 'Suggested spec-type');
    expect(specRow?.value).toContain('draft-mtp');
  });
});

