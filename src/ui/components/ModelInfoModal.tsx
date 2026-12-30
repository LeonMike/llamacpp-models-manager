import * as path from 'node:path';
import React, { useMemo, useState } from 'react';
import { Box, Text, useInput } from 'ink';
import {
  CommonPresetConfig,
  GgufHeaderMetadata,
  ModelPresetSection,
  ScannedGgufFile,
  SpecDraftTypeSuggestion,
} from '../../types/index.js';
import {
  computeMaxMoeCpuLayers,
  detectSpecDraftType,
  estimateKvCacheBytesPerToken,
  GGUF_FILE_TYPE_MAP,
} from '../../core/gguf-parser.js';
import { hasMmproj, hasModelDraft, isKeyDisabled } from '../../core/preset-config.js';
import {
  computeScrollWindow,
  isNarrowTerminal,
  truncateMiddle,
} from '../hooks/useTerminalSize.js';
import { useIsHelpModalOpen } from './HotkeysHelpModal.js';

export interface ModelInfoLine {
  kind: 'section' | 'kv' | 'note' | 'warn';
  label?: string;
  value?: string;
  text?: string;
  valueColor?: string;
}

export interface ModelInfoModalData {
  title: string;
  section?: ModelPresetSection;
  common?: CommonPresetConfig;
  isMoe: boolean;
  ffnEnabled: boolean;
  modelFile?: ScannedGgufFile;
  shardFiles?: ScannedGgufFile[];
  engramFiles?: ScannedGgufFile[];
  modelMetadata?: GgufHeaderMetadata | null;
  mmprojFile?: ScannedGgufFile;
  mmprojMetadata?: GgufHeaderMetadata | null;
  draftFile?: ScannedGgufFile;
  draftMetadata?: GgufHeaderMetadata | null;
}

export function formatBytesCompact(bytes: number | undefined): string {
  if (bytes === undefined || !Number.isFinite(bytes) || bytes < 0) return 'unknown';
  if (bytes >= 1024 ** 3) return `${(bytes / 1024 ** 3).toFixed(2)} GiB`;
  if (bytes >= 1024 ** 2) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${bytes} B`;
}

export function formatNumberInt(n: number | undefined): string {
  if (n === undefined || !Number.isFinite(n)) return 'unknown';
  return Math.round(n).toLocaleString('en-US');
}

function resolveEffectiveNumber(
  section: ModelPresetSection | undefined,
  common: CommonPresetConfig | undefined,
  key: keyof ModelPresetSection
): number | undefined {
  if (section && isKeyDisabled(section, String(key))) return undefined;
  const secVal = section?.[key];
  const raw = secVal !== undefined && secVal !== ''
    ? secVal
    : (common as unknown as Record<string, unknown> | undefined)?.[String(key)];
  if (raw === undefined || raw === '') return undefined;
  const num = Number(raw);
  return Number.isFinite(num) ? num : undefined;
}

function resolveEffectiveString(
  section: ModelPresetSection | undefined,
  common: CommonPresetConfig | undefined,
  key: keyof ModelPresetSection
): string | undefined {
  if (section && isKeyDisabled(section, String(key))) return undefined;
  const secVal = section?.[key];
  if (secVal !== undefined && secVal !== '') return String(secVal);
  const comVal = (common as unknown as Record<string, unknown> | undefined)?.[String(key)];
  if (comVal !== undefined && comVal !== '') return String(comVal);
  return undefined;
}

/**
 * Builds the structured lines shown in the floating Model Info modal.
 * Strictly respects available configurations:
 * - Only shows `n-cpu-moe` & MoE details when the model is MoE.
 * - Only shows `n-cpu-ffn` when dense FFN offload applies.
 * - Only shows `mmproj` details when `mmproj` is configured/available.
 * - Only shows `n-gpu-layers-draft`, `spec-type` suggestion, and Draft details when `model-draft` is configured/available.
 */
export function buildModelInfoLines(data: ModelInfoModalData): ModelInfoLine[] {
  const lines: ModelInfoLine[] = [];
  const {
    section,
    common,
    isMoe,
    ffnEnabled,
    modelFile,
    shardFiles,
    engramFiles,
    mmprojFile,
    draftFile,
  } = data;

  const meta = data.modelMetadata ?? modelFile?.metadata ?? null;
  const mmprojMeta = data.mmprojMetadata ?? mmprojFile?.metadata ?? null;
  const draftMeta = data.draftMetadata ?? draftFile?.metadata ?? null;

  const draftPath = section ? (hasModelDraft(section) ? section['model-draft'] : undefined) : draftFile?.filePath;
  const mmprojPath = section ? (hasMmproj(section) ? section.mmproj : undefined) : mmprojFile?.filePath;
  const hasDraft = Boolean(draftPath);
  const hasVision = Boolean(mmprojPath);

  const specSuggestion: SpecDraftTypeSuggestion | null = hasDraft
    ? detectSpecDraftType(draftPath, draftMeta)
    : null;

  // 1. Configuration Limits & Guidance (most actionable info at the top)
  lines.push({ kind: 'section', text: 'Configuration Limits & Guidance' });

  const maxCtx = meta?.contextLength;
  const configuredCtx = resolveEffectiveNumber(section, common, 'ctx-size');
  if (maxCtx !== undefined) {
    const ctxNote =
      configuredCtx !== undefined && configuredCtx > maxCtx
        ? `${formatNumberInt(maxCtx)} tokens (⚠ current ctx-size=${formatNumberInt(configuredCtx)} exceeds native max)`
        : `${formatNumberInt(maxCtx)} tokens`;
    lines.push({
      kind: configuredCtx !== undefined && configuredCtx > maxCtx ? 'warn' : 'kv',
      label: 'Max ctx-size',
      value: ctxNote,
      valueColor: configuredCtx !== undefined && configuredCtx > maxCtx ? 'yellow' : 'green',
    });
  } else {
    lines.push({
      kind: 'kv',
      label: 'Max ctx-size',
      value: 'Not declared in GGUF header',
      valueColor: 'gray',
    });
  }

  if (meta?.blockCount !== undefined) {
    lines.push({
      kind: 'kv',
      label: 'Max n-gpu-layers',
      value: `0–${meta.blockCount} layers (use ${meta.blockCount} or 99 / -1 for all)`,
      valueColor: 'green',
    });
  } else {
    lines.push({
      kind: 'kv',
      label: 'Max n-gpu-layers',
      value: 'Layer count not declared in header',
      valueColor: 'gray',
    });
  }

  if (isMoe) {
    const maxMoe = computeMaxMoeCpuLayers(meta);
    const expertSummary =
      meta?.expertCount !== undefined
        ? meta.expertUsedCount !== undefined
          ? ` (${meta.expertCount} experts, ${meta.expertUsedCount} active/tok)`
          : ` (${meta.expertCount} experts)`
        : '';
    const densePrefix =
      meta?.leadingDenseBlockCount !== undefined && meta.leadingDenseBlockCount > 0
        ? `, ${meta.leadingDenseBlockCount} leading dense`
        : '';
    lines.push({
      kind: 'kv',
      label: 'Max n-cpu-moe',
      value:
        maxMoe !== undefined
          ? `0–${maxMoe} MoE layers${expertSummary}${densePrefix}`
          : `MoE model${expertSummary}`,
      valueColor: 'yellow',
    });
  }

  if (ffnEnabled) {
    lines.push({
      kind: 'kv',
      label: 'Max n-cpu-ffn',
      value:
        meta?.blockCount !== undefined
          ? `0–${meta.blockCount} dense FFN layers`
          : 'Layer count not declared in header',
      valueColor: 'cyan',
    });
  }

  if (hasDraft) {
    if (draftMeta?.blockCount !== undefined) {
      lines.push({
        kind: 'kv',
        label: 'Max n-gpu-layers-draft',
        value: `0–${draftMeta.blockCount} draft layers (use ${draftMeta.blockCount} or 99 / -1 for all)`,
        valueColor: 'blue',
      });
    } else {
      lines.push({
        kind: 'kv',
        label: 'Max n-gpu-layers-draft',
        value: 'Draft layer count not declared in header',
        valueColor: 'gray',
      });
    }

    if (specSuggestion) {
      const currentSpec = section?.['spec-type'];
      const mismatchNote =
        currentSpec && currentSpec !== specSuggestion.specType
          ? ` (current: ${currentSpec})`
          : '';
      lines.push({
        kind: 'kv',
        label: 'Suggested spec-type',
        value: `${specSuggestion.specType}${mismatchNote} — ${specSuggestion.reason}`,
        valueColor: 'blue',
      });
    }
  }

  // 2. General Identity & File Info
  lines.push({ kind: 'section', text: 'General Model Identity' });
  const quantLabel =
    meta?.fileType !== undefined && GGUF_FILE_TYPE_MAP[meta.fileType]
      ? GGUF_FILE_TYPE_MAP[meta.fileType]
      : modelFile?.quantization ?? 'unknown';

  lines.push({
    kind: 'kv',
    label: 'Architecture',
    value: meta?.architecture ?? modelFile?.family ?? 'unknown',
    valueColor: 'cyan',
  });
  if (meta?.name || meta?.basename) {
    lines.push({
      kind: 'kv',
      label: 'Model Name',
      value: meta.name ?? meta.basename,
      valueColor: 'white',
    });
  }
  if (meta?.sizeLabel || meta?.finetune) {
    const parts = [meta.sizeLabel, meta.finetune].filter(Boolean).join(' · ');
    lines.push({ kind: 'kv', label: 'Size / Finetune', value: parts, valueColor: 'white' });
  }
  lines.push({
    kind: 'kv',
    label: 'Quantization',
    value: quantLabel,
    valueColor: 'green',
  });
  const effectiveShards =
    shardFiles && shardFiles.length > 0 ? shardFiles : modelFile ? [modelFile] : [];
  const expectedShardTotal = Math.max(
    1,
    meta?.splitCount ?? 1,
    ...effectiveShards.map((s) => s.shard?.total ?? 1)
  );
  const isMultiShard = effectiveShards.length > 1 || expectedShardTotal > 1;

  if (isMultiShard && effectiveShards.length > 0) {
    const totalBytes = effectiveShards.reduce((sum, s) => sum + s.fileSize, 0);
    lines.push({
      kind: 'kv',
      label: 'Total Size',
      value: `${formatBytesCompact(totalBytes)} (${effectiveShards.length}/${expectedShardTotal} shards)`,
      valueColor: effectiveShards.length < expectedShardTotal ? 'red' : 'white',
    });

    const uniqueDirs = Array.from(new Set(effectiveShards.map((s) => path.dirname(s.filePath))));
    if (uniqueDirs.length > 1) {
      lines.push({
        kind: 'warn',
        label: 'Shard Co-location',
        value: `⚠ Scattered across ${uniqueDirs.length} folders — run Organize in Tab 3`,
        valueColor: 'red',
      });
    } else {
      lines.push({
        kind: 'kv',
        label: 'Shard Co-location',
        value: `All ${effectiveShards.length} shard(s) in same folder ✓`,
        valueColor: 'green',
      });
    }

    for (const sf of effectiveShards) {
      const idx = sf.shard?.index ?? 1;
      const total = sf.shard?.total ?? expectedShardTotal;
      lines.push({
        kind: 'kv',
        label: `Shard ${idx}/${total}`,
        value: `${sf.fileName} (${formatBytesCompact(sf.fileSize)})`,
        valueColor: sf.isFaulty ? 'red' : 'gray',
      });
    }
  } else if (modelFile?.fileSize !== undefined) {
    lines.push({
      kind: 'kv',
      label: 'File Size',
      value: formatBytesCompact(modelFile.fileSize),
      valueColor: 'white',
    });
  }
  if (meta?.version !== undefined || meta?.tensorCount !== undefined) {
    const parts: string[] = [];
    if (meta.version !== undefined) parts.push(`GGUF v${meta.version}`);
    if (meta.tensorCount !== undefined) parts.push(`${meta.tensorCount.toString()} tensors`);
    if (meta.splitCount !== undefined && meta.splitCount > 1) {
      parts.push(`shard ${(meta.splitNo ?? 0) + 1}/${meta.splitCount}`);
    } else if (modelFile?.shard) {
      parts.push(`shard ${modelFile.shard.index}/${modelFile.shard.total}`);
    }
    lines.push({ kind: 'kv', label: 'Format / Tensors', value: parts.join(' · '), valueColor: 'gray' });
  }
  if (meta?.author || meta?.organization) {
    lines.push({
      kind: 'kv',
      label: 'Author / Org',
      value: [meta.author, meta.organization].filter(Boolean).join(' / '),
      valueColor: 'gray',
    });
  }
  if (meta?.license) {
    lines.push({ kind: 'kv', label: 'License', value: meta.license, valueColor: 'gray' });
  }

  // 3. Architecture, Attention, RoPE & KV Cache Estimate
  const hasArchDetails =
    meta?.embeddingLength !== undefined ||
    meta?.feedForwardLength !== undefined ||
    meta?.attentionHeadCount !== undefined ||
    meta?.attentionHeadCountKv !== undefined ||
    meta?.ropeFreqBase !== undefined ||
    meta?.slidingWindow !== undefined;

  if (hasArchDetails) {
    lines.push({ kind: 'section', text: 'Architecture, Attention & KV Cache' });
    if (meta?.embeddingLength !== undefined || meta?.feedForwardLength !== undefined) {
      const dims = [
        meta.embeddingLength !== undefined ? `emb=${formatNumberInt(meta.embeddingLength)}` : null,
        meta.feedForwardLength !== undefined ? `ffn=${formatNumberInt(meta.feedForwardLength)}` : null,
      ]
        .filter(Boolean)
        .join(' · ');
      lines.push({ kind: 'kv', label: 'Dimensions', value: dims, valueColor: 'white' });
    }
    if (meta?.attentionHeadCount !== undefined || meta?.attentionHeadCountKv !== undefined) {
      const q = meta.attentionHeadCount;
      const kv = meta.attentionHeadCountKv;
      const gqa =
        q && kv ? (kv === 1 ? 'MQA' : kv === q ? 'MHA' : `GQA ${Math.round(q / kv)}:1`) : '';
      const headDims =
        meta.attentionKeyLength !== undefined
          ? meta.attentionValueLength !== undefined &&
            meta.attentionValueLength !== meta.attentionKeyLength
            ? ` (K=${meta.attentionKeyLength}, V=${meta.attentionValueLength})`
            : ` (dim=${meta.attentionKeyLength})`
          : '';
      lines.push({
        kind: 'kv',
        label: 'Attention Heads',
        value: `Q=${q ?? '?'} / KV=${kv ?? '?'}${gqa ? ` [${gqa}]` : ''}${headDims}`,
        valueColor: 'white',
      });
    }
    if (meta?.slidingWindow !== undefined && meta.slidingWindow > 0) {
      lines.push({
        kind: 'kv',
        label: 'Sliding Window',
        value: `${formatNumberInt(meta.slidingWindow)} tokens`,
        valueColor: 'cyan',
      });
    }
    if (meta?.ropeFreqBase !== undefined || meta?.ropeScalingType !== undefined) {
      const ropeParts = [
        meta.ropeFreqBase !== undefined ? `theta=${formatNumberInt(meta.ropeFreqBase)}` : null,
        meta.ropeScalingType ? `scaling=${meta.ropeScalingType}` : null,
        meta.ropeScalingFactor !== undefined ? `factor=${meta.ropeScalingFactor}` : null,
        meta.ropeOriginalContextLength !== undefined
          ? `orig_ctx=${formatNumberInt(meta.ropeOriginalContextLength)}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ');
      lines.push({ kind: 'kv', label: 'RoPE Config', value: ropeParts, valueColor: 'gray' });
    }

    const cacheK = resolveEffectiveString(section, common, 'cache-type-k') ?? 'f16';
    const cacheV = resolveEffectiveString(section, common, 'cache-type-v') ?? 'f16';
    const bytesPerTok = estimateKvCacheBytesPerToken(meta, cacheK, cacheV);
    if (bytesPerTok !== null) {
      const per1k = formatBytesCompact(bytesPerTok * 1024);
      const parallelSlots = Math.max(1, resolveEffectiveNumber(section, common, 'parallel') ?? 1);
      const targetCtx = configuredCtx ?? (maxCtx ? Math.min(maxCtx, 8192) : 8192);
      const totalKv = formatBytesCompact(bytesPerTok * targetCtx * parallelSlots);
      lines.push({
        kind: 'kv',
        label: `KV Cache (${cacheK}/${cacheV})`,
        value: `~${per1k} / 1k tok · ~${totalKv} @ ctx=${formatNumberInt(targetCtx)}${parallelSlots > 1 ? ` × ${parallelSlots} slots` : ''}`,
        valueColor: 'yellow',
      });
    }
  }

  // 4. Tokenizer & Chat Template
  const hasTokenizerDetails =
    meta?.tokenizerModel !== undefined ||
    meta?.vocabSize !== undefined ||
    meta?.hasChatTemplate !== undefined;

  if (hasTokenizerDetails) {
    lines.push({ kind: 'section', text: 'Tokenizer & Chat Template' });
    if (meta?.tokenizerModel || meta?.vocabSize !== undefined) {
      const tokParts = [
        meta.tokenizerModel ? `type=${meta.tokenizerModel}` : null,
        meta.vocabSize !== undefined ? `vocab=${formatNumberInt(meta.vocabSize)}` : null,
      ]
        .filter(Boolean)
        .join(' · ');
      lines.push({ kind: 'kv', label: 'Tokenizer', value: tokParts, valueColor: 'white' });
    }
    if (meta?.hasChatTemplate !== undefined) {
      const tplText = meta.hasChatTemplate
        ? meta.hasThinkingTemplate
          ? 'Embedded Jinja template ✓ (reasoning / <think> tags detected)'
          : 'Embedded Jinja template ✓'
        : 'No embedded template (configure custom chat-template if needed)';
      lines.push({
        kind: 'kv',
        label: 'Chat Template',
        value: tplText,
        valueColor: meta.hasChatTemplate ? 'green' : 'yellow',
      });
    }
  }

  // 5a. External Engram / PLE Sidecar Files (`.gguf_file`)
  if (engramFiles && engramFiles.length > 0) {
    lines.push({ kind: 'section', text: 'External Engram / Sidecar Files (.gguf_file)' });
    const modelDir = modelFile ? path.dirname(modelFile.filePath) : undefined;
    for (const ef of engramFiles) {
      const sameFolder = !modelDir || path.dirname(ef.filePath) === modelDir;
      lines.push({
        kind: sameFolder ? 'kv' : 'warn',
        label: 'Engram File',
        value: `${ef.fileName} (${formatBytesCompact(ef.fileSize)})${
          sameFolder ? ' — same folder ✓' : ' — ⚠ different folder (run Organize)'
        }`,
        valueColor: sameFolder ? 'yellow' : 'red',
      });
    }
  }

  // 5. Multimodal Projector (ONLY when mmproj is configured/available)
  if (hasVision && mmprojPath) {
    lines.push({ kind: 'section', text: 'Multimodal Projector (mmproj)' });
    lines.push({
      kind: 'kv',
      label: 'File',
      value: path.basename(mmprojPath),
      valueColor: 'magenta',
    });
    if (mmprojFile?.fileSize !== undefined) {
      lines.push({
        kind: 'kv',
        label: 'Size',
        value: formatBytesCompact(mmprojFile.fileSize),
        valueColor: 'white',
      });
    }
    const caps: string[] = [];
    if (mmprojMeta?.clipHasVisionEncoder) caps.push('Vision');
    if (mmprojMeta?.clipHasAudioEncoder) caps.push('Audio');
    if (mmprojMeta?.clipProjectorType) caps.push(`projector=${mmprojMeta.clipProjectorType}`);
    if (mmprojMeta?.clipImageSize !== undefined) caps.push(`image=${mmprojMeta.clipImageSize}px`);
    if (caps.length > 0) {
      lines.push({ kind: 'kv', label: 'Capabilities', value: caps.join(' · '), valueColor: 'magenta' });
    }
  }

  // 6. Speculative Draft / MTP Model (ONLY when model-draft is configured/available)
  if (hasDraft && draftPath) {
    lines.push({ kind: 'section', text: 'Speculative Draft / MTP (model-draft)' });
    lines.push({
      kind: 'kv',
      label: 'File',
      value: path.basename(draftPath),
      valueColor: 'blue',
    });
    if (draftFile?.fileSize !== undefined) {
      lines.push({
        kind: 'kv',
        label: 'Size',
        value: formatBytesCompact(draftFile.fileSize),
        valueColor: 'white',
      });
    }
    if (draftMeta?.architecture || draftMeta?.contextLength !== undefined) {
      const parts = [
        draftMeta.architecture ? `arch=${draftMeta.architecture}` : null,
        draftMeta.blockCount !== undefined ? `layers=${draftMeta.blockCount}` : null,
        draftMeta.contextLength !== undefined
          ? `ctx=${formatNumberInt(draftMeta.contextLength)}`
          : null,
      ]
        .filter(Boolean)
        .join(' · ');
      lines.push({ kind: 'kv', label: 'Draft Details', value: parts, valueColor: 'white' });
    }
    if (specSuggestion) {
      lines.push({
        kind: 'kv',
        label: 'Auto-detected Type',
        value: `${specSuggestion.specType} (${specSuggestion.reason})`,
        valueColor: 'blue',
      });
    }
    if (
      meta?.tokenizerModel &&
      draftMeta?.tokenizerModel &&
      meta.tokenizerModel !== draftMeta.tokenizerModel
    ) {
      lines.push({
        kind: 'warn',
        label: 'Tokenizer Check',
        value: `⚠ Mismatch: main=${meta.tokenizerModel} vs draft=${draftMeta.tokenizerModel}`,
        valueColor: 'red',
      });
    } else if (
      meta?.vocabSize !== undefined &&
      draftMeta?.vocabSize !== undefined &&
      meta.vocabSize !== draftMeta.vocabSize
    ) {
      lines.push({
        kind: 'warn',
        label: 'Vocab Check',
        value: `⚠ Vocab size differs: main=${formatNumberInt(meta.vocabSize)} vs draft=${formatNumberInt(draftMeta.vocabSize)}`,
        valueColor: 'yellow',
      });
    }
  }

  return lines;
}

export interface ModelInfoModalProps {
  data: ModelInfoModalData;
  contentHeight: number;
  columns: number;
  onClose: () => void;
}

export const ModelInfoModal: React.FC<ModelInfoModalProps> = ({
  data,
  contentHeight,
  columns,
  onClose,
}) => {
  const [scrollIndex, setScrollIndex] = useState(0);
  const isHelpOpen = useIsHelpModalOpen();
  const lines = useMemo(() => buildModelInfoLines(data), [data]);

  const modalWidth = Math.min(Math.max(46, columns - 6), 104);
  const modalInnerWidth = Math.max(36, modalWidth - 4);
  const modalMaxHeight = Math.max(8, contentHeight - 2);
  const maxBodyRows = Math.max(3, modalMaxHeight - 6);

  useInput((input, key) => {
    if (key.escape || input === 'q' || input === 'i' || input === 'I' || input === 'b') {
      onClose();
      return;
    }
    if (key.upArrow) {
      setScrollIndex((prev) => Math.max(0, prev - 1));
    } else if (key.downArrow) {
      setScrollIndex((prev) => Math.min(Math.max(0, lines.length - 1), prev + 1));
    } else if (key.pageUp) {
      setScrollIndex((prev) => Math.max(0, prev - Math.max(3, Math.floor(maxBodyRows / 2))));
    } else if (key.pageDown) {
      setScrollIndex((prev) =>
        Math.min(Math.max(0, lines.length - 1), prev + Math.max(3, Math.floor(maxBodyRows / 2)))
      );
    } else if (input === 'g') {
      setScrollIndex(0);
    } else if (input === 'G') {
      setScrollIndex(Math.max(0, lines.length - 1));
    }
  }, { isActive: !isHelpOpen });

  const safeScrollIdx = Math.min(scrollIndex, Math.max(0, lines.length - 1));
  const win = computeScrollWindow(lines.length, safeScrollIdx, maxBodyRows);
  const visibleLines = lines.slice(win.startIndex, win.endIndex);
  const labelColWidth = Math.min(24, Math.max(16, Math.floor(modalInnerWidth * 0.3)));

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
        borderColor="cyan"
        paddingX={1}
        overflowY="hidden"
        overflowX="hidden"
      >
        {/* Modal Header */}
        <Box justifyContent="space-between" width={modalInnerWidth} overflowX="hidden">
          <Text bold color="cyan" wrap="truncate-end">
            ℹ GGUF Model Info: {truncateMiddle(data.title, Math.max(16, modalInnerWidth - 24))}
          </Text>
          {!isNarrowTerminal(columns) && (
            <Box flexShrink={0}>
              <Text bold color="yellow">
                [i/Esc/q] Close
              </Text>
            </Box>
          )}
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
        {visibleLines.map((line, idx) => {
          const globalIdx = win.startIndex + idx;
          if (line.kind === 'section') {
            return (
              <Box key={`sec-${globalIdx}`} width={modalInnerWidth} overflowX="hidden" marginTop={idx === 0 ? 0 : 0}>
                <Text bold underline color="cyan" wrap="truncate-end">
                  ▸ {line.text}
                </Text>
              </Box>
            );
          }

          const valText = line.value ?? line.text ?? '';
          const valMaxWidth = Math.max(12, modalInnerWidth - labelColWidth - 3);
          return (
            <Box key={`row-${globalIdx}`} width={modalInnerWidth} overflowX="hidden">
              <Box width={labelColWidth} flexShrink={0} overflowX="hidden">
                <Text color={line.kind === 'warn' ? 'yellow' : 'gray'} bold={line.kind === 'warn'} wrap="truncate-end">
                  {'  '}{line.label ?? ''}
                </Text>
              </Box>
              <Text color="gray">: </Text>
              <Box flexGrow={1} overflowX="hidden">
                <Text
                  color={line.valueColor ?? (line.kind === 'warn' ? 'yellow' : 'white')}
                  bold={line.kind === 'warn'}
                  wrap="truncate-end"
                >
                  {truncateMiddle(valText, valMaxWidth)}
                </Text>
              </Box>
            </Box>
          );
        })}

        {win.hasMoreBelow && (
          <Text color="gray" dimColor wrap="truncate-end">
            ↓ ({lines.length - win.endIndex} more line(s) below)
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
            [↑/↓] Scroll ({safeScrollIdx + 1}/{lines.length}) │ [PgUp/PgDn] Page │ [g/G] Top/Bottom
          </Text>
          <Text color="yellow" bold wrap="truncate-end">
            [i/Esc/q] Close
          </Text>
        </Box>
      </Box>
    </Box>
  );
};
