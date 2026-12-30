import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {
  CommonPresetConfig,
  DRAFT_DEPENDENT_KEYS,
  DraftDependentKey,
  isValuelessFlag,
  ModelCatalogEntry,
  ModelCombinationSlot,
  ModelPresetSection,
  PresetConfigDocument,
  ScanResult,
  VALUELESS_FLAG_MARKER,
} from '../types/index.js';
import { computeTargetFilePath } from './organizer.js';
import { detectMoeModel, detectSpecDraftType, parseShardInfo } from './gguf-parser.js';

export const KNOWN_COMMON_KEYS = [
  'jinja',
  'device',
  'mmproj-device',
  'split-mode',
  'main-gpu',
  'reasoning',
  'parallel',
  'n-gpu-layers',
  'ctx-size',
  'fit',
  'fit-target',
  'fit-ctx',
  'batch-size',
  'ubatch-size',
  'flash-attn',
  'temp',
  'top-p',
  'top-k',
  'min-p',
  'repeat-penalty',
  'presence-penalty',
  'frequency-penalty',
  'cache-type-k',
  'cache-type-v',
  'load-mode',
  'chat-template',
  'reasoning-format',
  'system-prompt',
] as const;

export const KNOWN_MODEL_KEYS = [
  'model',
  'mmproj',
  'alias',
  'device',
  'mmproj-device',
  'split-mode',
  'main-gpu',
  'parallel',
  'n-gpu-layers',
  'n-cpu-moe',
  'n-cpu-ffn',
  'ctx-size',
  'fit',
  'fit-target',
  'fit-ctx',
  'batch-size',
  'ubatch-size',
  'flash-attn',
  'tensor-split',
  'cache-type-k',
  'cache-type-v',
  'load-mode',
  'temp',
  'top-p',
  'top-k',
  'min-p',
  'repeat-penalty',
  'presence-penalty',
  'frequency-penalty',
  'seed',
  'chat-template',
  'jinja',
  'reasoning',
  'reasoning-format',
  'system-prompt',
  'model-draft',
  ...DRAFT_DEPENDENT_KEYS,
] as const;

const KNOWN_COMMON_SET = new Set<string>(KNOWN_COMMON_KEYS);
const KNOWN_MODEL_SET = new Set<string>(KNOWN_MODEL_KEYS);
const DRAFT_DEPENDENT_SET = new Set<string>(DRAFT_DEPENDENT_KEYS);

/**
 * Normalize common CLI alias flags (`ngl` -> `n-gpu-layers`, `c` -> `ctx-size`, etc.)
 */
function normalizeFlagKey(rawKey: string): string {
  const k = rawKey.trim().replace(/^--+/, '');
  switch (k) {
    case 'ngl':
      return 'n-gpu-layers';
    case 'ngld':
      return 'n-gpu-layers-draft';
    case 'c':
      return 'ctx-size';
    case 'b':
      return 'batch-size';
    case 'ub':
      return 'ubatch-size';
    case 'fa':
      return 'flash-attn';
    case 'ctk':
      return 'cache-type-k';
    case 'ctv':
      return 'cache-type-v';
    case 'ctkd':
      return 'cache-type-k-draft';
    case 'ctvd':
      return 'cache-type-v-draft';
    case 'md':
      return 'model-draft';
    case 'sm':
      return 'split-mode';
    case 'mg':
      return 'main-gpu';
    case 'np':
      return 'parallel';
    case 'dev':
      return 'device';
    case 'ncmoe':
      return 'n-cpu-moe';
    case 'ncffn':
      return 'n-cpu-ffn';
    case 'fitt':
      return 'fit-target';
    case 'fitc':
      return 'fit-ctx';
    case 'lm':
      return 'load-mode';
    default:
      return k;
  }
}

export function createEmptyPresetDocument(): PresetConfigDocument {
  return {
    common: {
      jinja: true,
      custom: {},
    },
    models: {},
  };
}

/**
 * Checks whether a model section currently has a non-empty `model-draft` configured.
 */
export function hasModelDraft(section: Pick<ModelPresetSection, 'model-draft'>): boolean {
  return typeof section['model-draft'] === 'string' && section['model-draft'].trim().length > 0;
}

/**
 * Checks whether a model section currently has a non-empty `mmproj` configured.
 */
export function hasMmproj(section: Pick<ModelPresetSection, 'mmproj'>): boolean {
  return typeof section.mmproj === 'string' && section.mmproj.trim().length > 0;
}

/**
 * Checks whether a parameter key is explicitly disabled on a `ModelPresetSection`.
 */
export function isKeyDisabled(
  section: Pick<ModelPresetSection, 'disabledKeys'>,
  key: string
): boolean {
  if (!section.disabledKeys || section.disabledKeys.length === 0) return false;
  const normalized = normalizeFlagKey(key);
  return section.disabledKeys.some((k) => normalizeFlagKey(k) === normalized);
}

/**
 * Removes a key from `section.disabledKeys` (re-enabling inheritance / explicit setting).
 */
export function clearDisabledKey(
  section: ModelPresetSection,
  key: string
): ModelPresetSection {
  if (!section.disabledKeys || section.disabledKeys.length === 0) return section;
  const normalized = normalizeFlagKey(key);
  const nextDisabled = section.disabledKeys.filter((k) => normalizeFlagKey(k) !== normalized);
  const copy: ModelPresetSection = {
    ...section,
    custom: { ...section.custom },
  };
  if (nextDisabled.length > 0) {
    copy.disabledKeys = nextDisabled;
  } else {
    delete copy.disabledKeys;
  }
  return copy;
}

/**
 * Toggles whether a parameter key is completely disabled for a `ModelPresetSection`.
 * Disabling a key clears any local value and suppresses inheriting the global `[*]` default.
 */
export function toggleDisabledKey(
  section: ModelPresetSection,
  key: string
): ModelPresetSection {
  const normalized = normalizeFlagKey(key);
  if (!normalized || normalized === 'sectionId' || normalized === 'model') {
    return section;
  }

  const copy: ModelPresetSection = {
    ...section,
    custom: { ...section.custom },
    disabledKeys: section.disabledKeys ? [...section.disabledKeys] : [],
  };

  const existingIdx = copy.disabledKeys!.findIndex((k) => normalizeFlagKey(k) === normalized);
  if (existingIdx !== -1) {
    copy.disabledKeys!.splice(existingIdx, 1);
    if (copy.disabledKeys!.length === 0) {
      delete copy.disabledKeys;
    }
    return copy;
  }

  copy.disabledKeys!.push(normalized);

  // Clear any explicit local value when disabling
  if (KNOWN_MODEL_SET.has(normalized)) {
    delete (copy as unknown as Record<string, unknown>)[normalized];
  }
  for (const customK of Object.keys(copy.custom)) {
    if (normalizeFlagKey(customK) === normalized) {
      delete copy.custom[customK];
    }
  }

  return sanitizeDraftOptions(copy);
}

/**
 * Parses an INI-formatted `llama serve --models-preset` string into a `PresetConfigDocument`.
 * Supports `[*]` (as well as top-level keys before any section) as the common section.
 * Enforces the rule that draft-dependent keys are only retained if `model-draft` is present.
 * Restores per-model disabled parameters (`# !disabled-params: ...`) and promoted common defaults.
 */
export function parsePresetIni(content: string): PresetConfigDocument {
  const doc = createEmptyPresetDocument();
  doc.common = { custom: {} }; // Start clean when parsing an existing file

  let currentSection = '*';
  const lines = content.split(/\r?\n/);
  const legacyLoadFlags = new Map<string, { noMmap?: boolean; mlock?: boolean }>();
  const promotedCommonValues = new Map<string, string>();
  const inheritedMarkersBySection = new Map<string, Set<string>>();

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line) {
      continue;
    }

    // Parse metadata directives stored in harmless INI comments
    if (line.startsWith('#') || line.startsWith(';')) {
      const commentBody = line.replace(/^[#;]\s*/, '');
      if (currentSection === '*' && commentBody.startsWith('!promoted-common:')) {
        const rest = commentBody.slice('!promoted-common:'.length).trim();
        const eqIdx = rest.indexOf('=');
        if (eqIdx !== -1) {
          const rawK = rest.slice(0, eqIdx).trim();
          const rawV = stripWrappingQuotes(rest.slice(eqIdx + 1).trim());
          const key = normalizeFlagKey(rawK);
          if (key) {
            const isToggle = rawV === VALUELESS_FLAG_MARKER;
            assignCommonProperty(doc.common, key, isToggle ? 'true' : rawV, isToggle);
            promotedCommonValues.set(key, isToggle ? 'true' : rawV);
          }
        }
      } else if (currentSection !== '*' && commentBody.startsWith('!disabled-params:')) {
        const rest = commentBody.slice('!disabled-params:'.length).trim();
        const section = doc.models[currentSection];
        if (section && rest) {
          const keys = rest
            .split(',')
            .map((k) => normalizeFlagKey(k))
            .filter((k) => k && k !== 'sectionId' && k !== 'model');
          if (keys.length > 0) {
            const merged = new Set(section.disabledKeys ?? []);
            for (const k of keys) merged.add(k);
            section.disabledKeys = Array.from(merged);
          }
        }
      } else if (currentSection !== '*' && commentBody.startsWith('!inherited-from-common:')) {
        const rest = commentBody.slice('!inherited-from-common:'.length).trim();
        if (rest) {
          let set = inheritedMarkersBySection.get(currentSection);
          if (!set) {
            set = new Set<string>();
            inheritedMarkersBySection.set(currentSection, set);
          }
          for (const k of rest.split(',')) {
            const normalized = normalizeFlagKey(k);
            if (normalized) set.add(normalized);
          }
        }
      }
      continue;
    }

    const sectionMatch = line.match(/^\[([^\]]+)\]$/);
    if (sectionMatch) {
      currentSection = sectionMatch[1].trim();
      if (currentSection !== '*' && !doc.models[currentSection]) {
        doc.models[currentSection] = {
          sectionId: currentSection,
          model: '',
          custom: {},
        };
      }
      continue;
    }

    const eqIdx = line.indexOf('=');
    let rawKey: string;
    let rawVal: string;
    let isValuelessLine = false;
    if (eqIdx === -1) {
      rawKey = line;
      rawVal = 'true';
      isValuelessLine = true;
    } else {
      rawKey = line.slice(0, eqIdx).trim();
      rawVal = stripWrappingQuotes(line.slice(eqIdx + 1).trim());
    }

    const key = normalizeFlagKey(rawKey);
    if (!key) continue;

    // Skip materialized promoted-common lines on model sections when the value still matches [*]
    if (currentSection !== '*') {
      const inheritedSet = inheritedMarkersBySection.get(currentSection);
      if (inheritedSet?.has(key)) {
        const promotedVal = promotedCommonValues.get(key);
        if (promotedVal === undefined || promotedVal === rawVal) {
          continue;
        }
      }
    }

    // Migrate deprecated `no-mmap` and `mlock` keys into `load-mode`
    if (key === 'no-mmap' || key === 'mlock') {
      const parsedBool = parseTypedScalar(rawVal);
      const entry = legacyLoadFlags.get(currentSection) ?? {};
      if (key === 'no-mmap') {
        entry.noMmap = parsedBool === true;
      } else {
        entry.mlock = parsedBool === true;
      }
      legacyLoadFlags.set(currentSection, entry);
      continue;
    }

    if (currentSection === '*') {
      assignCommonProperty(doc.common, key, rawVal, isValuelessLine);
    } else {
      const section = doc.models[currentSection];
      assignModelProperty(section, key, rawVal, isValuelessLine);
    }
  }

  // Apply migrated legacy `no-mmap` / `mlock` -> `load-mode` when `load-mode` was not explicitly set
  for (const [secName, flags] of legacyLoadFlags.entries()) {
    const derivedLoadMode =
      flags.noMmap && flags.mlock
        ? 'mlock'
        : flags.noMmap
        ? 'none'
        : flags.mlock
        ? 'mmap+mlock'
        : undefined;
    if (!derivedLoadMode) continue;
    if (secName === '*') {
      if (doc.common['load-mode'] === undefined) {
        doc.common['load-mode'] = derivedLoadMode;
      }
    } else {
      const section = doc.models[secName];
      if (section && section['load-mode'] === undefined) {
        section['load-mode'] = derivedLoadMode;
      }
    }
  }

  // Enforce conditional rule: strip draft-dependent options from any model lacking `model-draft`
  for (const section of Object.values(doc.models)) {
    sanitizeDraftOptions(section);
  }

  return doc;
}

function stripWrappingQuotes(value: string): string {
  if (
    (value.startsWith('"') && value.endsWith('"')) ||
    (value.startsWith("'") && value.endsWith("'"))
  ) {
    return value.slice(1, -1);
  }
  return value;
}

function parseTypedScalar(value: string): string | number | boolean {
  const lower = value.toLowerCase();
  if (lower === 'true') return true;
  if (lower === 'false') return false;
  if (/^-?\d+(\.\d+)?$/.test(value)) {
    const num = Number(value);
    if (!Number.isNaN(num)) return num;
  }
  return value;
}

function assignCommonProperty(
  common: CommonPresetConfig,
  key: string,
  value: string,
  isValuelessLine = false
): void {
  if (KNOWN_COMMON_SET.has(key)) {
    (common as unknown as Record<string, unknown>)[key] = parseTypedScalar(value);
  } else {
    common.custom[key] = isValuelessLine ? VALUELESS_FLAG_MARKER : value;
  }
}

function assignModelProperty(
  section: ModelPresetSection,
  key: string,
  value: string,
  isValuelessLine = false
): void {
  if (KNOWN_MODEL_SET.has(key)) {
    if (key === 'model' || key === 'mmproj' || key === 'model-draft' || key === 'alias' || key === 'spec-type') {
      (section as unknown as Record<string, unknown>)[key] = value;
    } else {
      (section as unknown as Record<string, unknown>)[key] = parseTypedScalar(value);
    }
  } else {
    section.custom[key] = isValuelessLine ? VALUELESS_FLAG_MARKER : value;
  }
}

/**
 * Removes draft-dependent keys (`cache-type-k-draft`, `cache-type-v-draft`, `n-gpu-layers-draft`,
 * `spec-draft-n-max`, `spec-draft-p-min`) when `model-draft` is not present on the model section.
 */
export function sanitizeDraftOptions(section: ModelPresetSection): ModelPresetSection {
  if (!hasModelDraft(section)) {
    delete section['model-draft'];
    for (const draftKey of DRAFT_DEPENDENT_KEYS) {
      delete section[draftKey];
      delete section.custom[draftKey];
    }
  }
  return section;
}

/**
 * Serializes a `PresetConfigDocument` into a clean INI string for `llama serve --models-preset`.
 * Always emits `[*]` first for common configurations, followed by each `[<model-id>]` section.
 * Strictly omits draft-related keys when a model has no `model-draft`.
 *
 * When a parameter present in `[*]` is disabled on one or more emitted model sections:
 * - Unless `preserveCommon` is true (used for `.all_configs_available.ini`), that key is
 *   promoted out of `[*]` into every emitted model section that did NOT disable or override it,
 *   so `llama serve` truly omits the parameter for the model(s) that disabled it.
 */
export function serializePresetIni(
  doc: PresetConfigDocument,
  options: { excludeDisabled?: boolean; preserveCommon?: boolean } = {}
): string {
  const disabledSet = new Set(options.excludeDisabled ? doc.disabledSectionIds ?? [] : []);
  const preserveCommon = options.preserveCommon ?? false;

  // Collect emitted sections and determine which common [*] keys must be promoted out of [*]
  const emittedSections: Array<{ sectionId: string; section: ModelPresetSection }> = [];
  const keysDisabledByAnyEmittedSection = new Set<string>();

  for (const [sectionKey, rawSection] of Object.entries(doc.models)) {
    const sectionId = rawSection.sectionId || sectionKey;
    if (disabledSet.has(sectionId)) {
      continue;
    }
    emittedSections.push({ sectionId, section: rawSection });
    if (rawSection.disabledKeys) {
      for (const dk of rawSection.disabledKeys) {
        const norm = normalizeFlagKey(dk);
        if (norm) keysDisabledByAnyEmittedSection.add(norm);
      }
    }
  }

  // Track common keys that are promoted out of [*] so we can materialize them on non-disabled sections
  const promotedKnownCommon = new Map<string, string | number | boolean>();
  const promotedCustomCommon = new Map<string, string>();

  const lines: string[] = [
    '# Generated by llamacpp-ui-manager',
    '# Usage: llama serve --models-preset <this-file>',
    '',
    '[*]',
  ];

  // 1. Emit common [*] keys
  for (const key of KNOWN_COMMON_KEYS) {
    const val = doc.common[key as keyof CommonPresetConfig];
    if (val !== undefined && val !== '') {
      if (!preserveCommon && keysDisabledByAnyEmittedSection.has(key)) {
        promotedKnownCommon.set(key, val as string | number | boolean);
        lines.push(`# !promoted-common: ${key} = ${formatIniValue(val as string | number | boolean)}`);
      } else {
        lines.push(`${key} = ${formatIniValue(val as string | number | boolean)}`);
      }
    }
  }

  for (const [customKey, customVal] of Object.entries(doc.common.custom)) {
    const trimmedKey = customKey.trim();
    if (!trimmedKey || customVal === undefined || customVal === '') {
      continue;
    }
    const normKey = normalizeFlagKey(trimmedKey);
    if (!preserveCommon && keysDisabledByAnyEmittedSection.has(normKey)) {
      promotedCustomCommon.set(trimmedKey, customVal);
      const commentVal = isValuelessFlag(customVal)
        ? VALUELESS_FLAG_MARKER
        : formatIniValue(customVal);
      lines.push(`# !promoted-common: ${trimmedKey} = ${commentVal}`);
    } else if (isValuelessFlag(customVal)) {
      lines.push(`${trimmedKey} = true`);
    } else {
      lines.push(`${trimmedKey} = ${formatIniValue(customVal)}`);
    }
  }

  lines.push('');

  // 2. Emit per-model sections
  for (const { sectionId, section: rawSection } of emittedSections) {
    const draftActive = hasModelDraft(rawSection);
    const sectionDisabledKeys = new Set(
      (rawSection.disabledKeys ?? []).map((k) => normalizeFlagKey(k)).filter(Boolean)
    );

    lines.push(`[${sectionId}]`);

    if (sectionDisabledKeys.size > 0) {
      lines.push(`# !disabled-params: ${Array.from(sectionDisabledKeys).join(', ')}`);
    }

    const materializedInheritedKeys: string[] = [];
    const materializedLines: string[] = [];

    for (const key of KNOWN_MODEL_KEYS) {
      // CRITICAL RULE: Skip all draft-related keys if `model-draft` is not configured
      if (!draftActive && (key === 'model-draft' || DRAFT_DEPENDENT_SET.has(key))) {
        continue;
      }
      if (sectionDisabledKeys.has(key)) {
        continue;
      }

      const val = rawSection[key as keyof ModelPresetSection];
      if (val !== undefined && val !== '') {
        lines.push(`${key} = ${formatIniValue(val as string | number | boolean)}`);
      } else if (promotedKnownCommon.has(key)) {
        materializedInheritedKeys.push(key);
        materializedLines.push(`${key} = ${formatIniValue(promotedKnownCommon.get(key)!)}`);
      }
    }

    const emittedCustomNormalized = new Set<string>();
    for (const [customKey, customVal] of Object.entries(rawSection.custom)) {
      const trimmedKey = customKey.trim();
      if (!trimmedKey || customVal === undefined || customVal === '') {
        continue;
      }
      const normKey = normalizeFlagKey(trimmedKey);
      if (sectionDisabledKeys.has(normKey)) {
        continue;
      }
      if (!draftActive && (normKey === 'model-draft' || DRAFT_DEPENDENT_SET.has(normKey))) {
        continue;
      }
      emittedCustomNormalized.add(normKey);
      if (isValuelessFlag(customVal)) {
        lines.push(`${trimmedKey} = true`);
      } else {
        lines.push(`${trimmedKey} = ${formatIniValue(customVal)}`);
      }
    }

    // Materialize any promoted custom flags from [*] that this model did not disable or override
    for (const [customKey, customVal] of promotedCustomCommon.entries()) {
      const normKey = normalizeFlagKey(customKey);
      if (sectionDisabledKeys.has(normKey) || emittedCustomNormalized.has(normKey)) {
        continue;
      }
      if (!draftActive && (normKey === 'model-draft' || DRAFT_DEPENDENT_SET.has(normKey))) {
        continue;
      }
      materializedInheritedKeys.push(customKey);
      if (isValuelessFlag(customVal)) {
        materializedLines.push(`${customKey} = true`);
      } else {
        materializedLines.push(`${customKey} = ${formatIniValue(customVal)}`);
      }
    }

    if (materializedLines.length > 0) {
      lines.push(`# !inherited-from-common: ${materializedInheritedKeys.join(', ')}`);
      lines.push(...materializedLines);
    }

    lines.push('');
  }

  return lines.join('\n').trimEnd() + '\n';
}

function formatIniValue(val: string | number | boolean): string {
  if (typeof val === 'boolean' || typeof val === 'number') {
    return String(val);
  }
  const str = String(val);
  // Quote strings that contain spaces or comment characters if not already quoted
  if (/[\s#;]/.test(str) && !str.startsWith('"')) {
    return `"${str}"`;
  }
  return str;
}

/**
 * Builds a catalog of all scanned quantized base models along with their available
 * paired `mmproj` (vision) and `mtp` (`model-draft`) files.
 */
export function buildModelCatalog(
  scanResult: ScanResult,
  options: { useOrganizedPaths?: boolean } = {}
): ModelCatalogEntry[] {
  const useOrganized = options.useOrganizedPaths ?? false;
  const entries: ModelCatalogEntry[] = [];

  for (const group of scanResult.groups) {
    const primaryMmproj = group.mmprojFiles[0];
    const primaryMtp = group.mtpFiles[0];

    const primaryMmprojPath = primaryMmproj
      ? useOrganized
        ? computeTargetFilePath(
          scanResult.rootDir,
          group.family,
          group.modelName,
          primaryMmproj.fileName
        )
        : primaryMmproj.filePath
      : undefined;

    const primaryMtpPath = primaryMtp
      ? useOrganized
        ? computeTargetFilePath(
          scanResult.rootDir,
          group.family,
          group.modelName,
          primaryMtp.fileName
        )
        : primaryMtp.filePath
      : undefined;

    for (const variant of group.variants) {
      const modelPath = useOrganized
        ? computeTargetFilePath(
          scanResult.rootDir,
          group.family,
          group.modelName,
          variant.primaryFile.fileName,
          variant.quantization
        )
        : variant.primaryFile.filePath;

      const isMoe =
        variant.primaryFile.isMoe ??
        detectMoeModel(variant.primaryFile.fileName, variant.primaryFile.metadata);

      const shardFiles =
        variant.allShardFiles.length > 0 ? variant.allShardFiles : [variant.primaryFile];
      const expectedShardTotal = Math.max(
        1,
        ...shardFiles.map((f) => f.shard?.total ?? 1)
      );
      const totalFileSize =
        variant.totalFileSize ?? shardFiles.reduce((sum, f) => sum + f.fileSize, 0);

      entries.push({
        variantId: variant.id,
        family: group.family,
        modelName: group.modelName,
        quantization: variant.quantization,
        modelPath,
        isMoe,
        shardCount: shardFiles.length,
        expectedShardTotal,
        totalFileSize,
        allShardFiles: shardFiles,
        engramFiles: variant.engramFiles,
        shardsScattered: variant.shardsScattered,
        isFaulty: variant.isFaulty,
        faultMessages: variant.faultMessages,
        availableMmprojFiles: group.mmprojFiles,
        availableMtpFiles: group.mtpFiles,
        primaryMmprojPath,
        primaryMtpPath,
      });
    }
  }

  return entries;
}

/**
 * Returns all valid combination slots (mixtures of Base Model, Vision `mmproj`, and Draft `mtp`)
 * that can be enabled/disabled for a given `ModelCatalogEntry`.
 */
export function getAvailableCombinationSlots(entry: ModelCatalogEntry): ModelCombinationSlot[] {
  const hasVision = Boolean(entry.primaryMmprojPath);
  const hasDraft = Boolean(entry.primaryMtpPath);

  const slots: ModelCombinationSlot[] = [
    {
      key: 'base',
      label: 'Base Model Only (Text-only, no MTP)',
      shortBadge: 'base',
      useMmproj: false,
      useMtp: false,
      defaultSectionId:
        hasVision || hasDraft ? `${entry.variantId}-base` : entry.variantId,
    },
  ];

  if (hasVision) {
    slots.push({
      key: 'vision',
      label: 'Base Model + Vision (mmproj)',
      shortBadge: '+mmproj',
      useMmproj: true,
      useMtp: false,
      defaultSectionId: hasDraft ? `${entry.variantId}-vision` : entry.variantId,
      mmprojPath: entry.primaryMmprojPath,
    });
  }

  if (hasDraft) {
    slots.push({
      key: 'mtp',
      label: 'Base Model + MTP (model-draft)',
      shortBadge: '+mtp',
      useMmproj: false,
      useMtp: true,
      defaultSectionId: hasVision ? `${entry.variantId}-mtp` : entry.variantId,
      mtpPath: entry.primaryMtpPath,
    });
  }

  if (hasVision && hasDraft) {
    slots.push({
      key: 'vision+mtp',
      label: 'Base Model + Vision (mmproj) + MTP (model-draft)',
      shortBadge: '+mmproj+mtp',
      useMmproj: true,
      useMtp: true,
      defaultSectionId: entry.variantId,
      mmprojPath: entry.primaryMmprojPath,
      mtpPath: entry.primaryMtpPath,
    });
  }

  return slots;
}

/**
 * Determines which combination key (`'base' | 'vision' | 'mtp' | 'vision+mtp'`) a `ModelPresetSection` represents.
 */
export function getSectionCombinationKey(
  section: Pick<ModelPresetSection, 'mmproj' | 'model-draft'>
): 'base' | 'vision' | 'mtp' | 'vision+mtp' {
  const v = hasMmproj(section);
  const d = hasModelDraft(section);
  if (v && d) return 'vision+mtp';
  if (v) return 'vision';
  if (d) return 'mtp';
  return 'base';
}

/**
 * Finds all `ModelPresetSection` entries in `doc.models` that belong to a given `ModelCatalogEntry`
 * (matched by model file basename or variantId prefix).
 */
export function getSectionsForCatalogEntry(
  entry: ModelCatalogEntry,
  models: Record<string, ModelPresetSection>
): ModelPresetSection[] {
  const targetBasename = path.basename(entry.modelPath).toLowerCase();
  const targetShardBase = parseShardInfo(path.basename(entry.modelPath))?.baseFilename.toLowerCase();
  const matched: ModelPresetSection[] = [];

  for (const sec of Object.values(models)) {
    const secBasename = sec.model ? path.basename(sec.model).toLowerCase() : '';
    const secShardBase = sec.model
      ? parseShardInfo(path.basename(sec.model))?.baseFilename.toLowerCase()
      : undefined;
    if (
      secBasename === targetBasename ||
      (targetShardBase !== undefined && secShardBase === targetShardBase) ||
      sec.sectionId.toLowerCase() === entry.variantId.toLowerCase() ||
      sec.sectionId.toLowerCase().startsWith(`${entry.variantId.toLowerCase()}-`)
    ) {
      matched.push(sec);
    }
  }

  return matched;
}

/**
 * Creates a new `ModelPresetSection` for a specific combination slot (`base`, `vision`, `mtp`, or `vision+mtp`)
 * or custom configuration of a `ModelCatalogEntry`.
 */
export function createSectionForSlot(
  entry: ModelCatalogEntry,
  slot: ModelCombinationSlot,
  existingModels: Record<string, ModelPresetSection>,
  customSectionId?: string,
  templateSection?: ModelPresetSection
): ModelPresetSection {
  let sectionId = customSectionId?.trim() || slot.defaultSectionId;
  // Ensure sectionId is unique if another section already uses it
  if (existingModels[sectionId]) {
    let suffix = `${entry.variantId}-${slot.key}`;
    let counter = 2;
    while (existingModels[suffix]) {
      suffix = `${entry.variantId}-${slot.key}-${counter++}`;
    }
    sectionId = suffix;
  }

  const baseSection: ModelPresetSection = templateSection
    ? {
      ...templateSection,
      sectionId,
      model: entry.modelPath,
      custom: { ...templateSection.custom },
    }
    : {
      sectionId,
      model: entry.modelPath,
      custom: {},
    };

  if (slot.useMmproj && (slot.mmprojPath || entry.primaryMmprojPath)) {
    baseSection.mmproj = slot.mmprojPath ?? entry.primaryMmprojPath;
  } else {
    delete baseSection.mmproj;
  }

  if (slot.useMtp && (slot.mtpPath || entry.primaryMtpPath)) {
    const mtpPath = slot.mtpPath ?? entry.primaryMtpPath!;
    baseSection['model-draft'] = mtpPath;
    if (baseSection['spec-type'] === undefined) {
      const matchedDraft = entry.availableMtpFiles.find((f) => f.filePath === mtpPath);
      const detected = detectSpecDraftType(mtpPath, matchedDraft?.metadata);
      baseSection['spec-type'] = detected?.specType ?? 'draft-mtp';
    }
  } else {
    delete baseSection['model-draft'];
  }

  return sanitizeDraftOptions(baseSection);
}

/**
 * Synchronizes a `ScanResult` with an existing (or newly created) `PresetConfigDocument`.
 * - Preserves ALL existing user-defined configurations for each model (e.g. Base, +Vision, +MTP, +Vision+MTP),
 *   updating their `model`, `mmproj`, and `model-draft` paths if files were organized.
 * - If a scanned model has no existing section yet, creates its default full-featured section.
 */
export function syncPresetWithScan(
  scanResult: ScanResult,
  existingDoc?: PresetConfigDocument,
  options: { useOrganizedPaths?: boolean } = {}
): PresetConfigDocument {
  const baseDoc = existingDoc
    ? {
      common: { ...existingDoc.common, custom: { ...existingDoc.common.custom } },
      models: { ...existingDoc.models },
    }
    : createEmptyPresetDocument();

  const catalog = buildModelCatalog(scanResult, options);

  // Group all existing sections by normalized model filename (and shard baseFilename) so
  // multiple configurations of the same model are preserved even if a preset referenced another shard!
  const existingByFile = new Map<string, ModelPresetSection[]>();
  const existingByShardBase = new Map<string, ModelPresetSection[]>();
  for (const sec of Object.values(baseDoc.models)) {
    if (sec.model) {
      const base = path.basename(sec.model);
      const key = base.toLowerCase();
      const list = existingByFile.get(key) ?? [];
      list.push(sec);
      existingByFile.set(key, list);

      const shardInfo = parseShardInfo(base);
      if (shardInfo) {
        const shardKey = shardInfo.baseFilename.toLowerCase();
        const shardList = existingByShardBase.get(shardKey) ?? [];
        shardList.push(sec);
        existingByShardBase.set(shardKey, shardList);
      }
    }
  }

  const updatedModels: Record<string, ModelPresetSection> = {};

  for (const entry of catalog) {
    const entryBase = path.basename(entry.modelPath);
    const fileKey = entryBase.toLowerCase();
    const entryShardInfo = parseShardInfo(entryBase);
    const priorList = [
      ...(existingByFile.get(fileKey) ?? []),
      ...(entryShardInfo
        ? (existingByShardBase.get(entryShardInfo.baseFilename.toLowerCase()) ?? []).filter(
            (s) => !(existingByFile.get(fileKey) ?? []).includes(s)
          )
        : []),
    ];

    // Also check if there was a section keyed by `entry.variantId` without a matching basename
    if (priorList.length === 0 && baseDoc.models[entry.variantId]) {
      priorList.push(baseDoc.models[entry.variantId]);
    }

    if (priorList.length > 0) {
      // Preserve every configuration the user created for this model, updating file paths if organized
      for (const prior of priorList) {
        const merged: ModelPresetSection = {
          ...prior,
          model: entry.modelPath,
          custom: { ...prior.custom },
        };

        // If this configuration had mmproj enabled, update it to the organized mmproj path if same file
        if (hasMmproj(prior) && entry.primaryMmprojPath) {
          merged.mmproj = entry.primaryMmprojPath;
        }
        // If this configuration had model-draft enabled, update it to the organized mtp path if same file
        if (hasModelDraft(prior) && entry.primaryMtpPath) {
          merged['model-draft'] = entry.primaryMtpPath;
        }

        sanitizeDraftOptions(merged);
        updatedModels[merged.sectionId] = merged;
      }
    } else {
      // No existing configuration for this model yet: create default section with available mmproj & mtp
      const defaultSec: ModelPresetSection = {
        sectionId: entry.variantId,
        model: entry.modelPath,
        custom: {},
      };
      if (entry.primaryMmprojPath) {
        defaultSec.mmproj = entry.primaryMmprojPath;
      }
      if (entry.primaryMtpPath) {
        defaultSec['model-draft'] = entry.primaryMtpPath;
        const matchedDraft = entry.availableMtpFiles.find(
          (f) => f.filePath === entry.primaryMtpPath
        );
        const detected = detectSpecDraftType(entry.primaryMtpPath, matchedDraft?.metadata);
        defaultSec['spec-type'] = detected?.specType ?? 'draft-mtp';
      }
      sanitizeDraftOptions(defaultSec);
      updatedModels[defaultSec.sectionId] = defaultSec;
    }
  }

  return {
    common: baseDoc.common,
    models: updatedModels,
    disabledSectionIds: baseDoc.disabledSectionIds ? [...baseDoc.disabledSectionIds] : undefined,
  };
}

/**
 * Loads a preset INI file from disk if it exists, or returns a default document.
 */
export async function loadPresetFile(filePath: string): Promise<PresetConfigDocument> {
  try {
    const content = await fs.readFile(path.resolve(filePath), 'utf8');
    return parsePresetIni(content);
  } catch {
    return createEmptyPresetDocument();
  }
}

/**
 * Writes a `PresetConfigDocument` to disk as an INI file.
 * By default, excludes disabled sections when saving the user's exported preset file.
 */
export async function savePresetFile(
  filePath: string,
  doc: PresetConfigDocument,
  options: { excludeDisabled?: boolean } = { excludeDisabled: true }
): Promise<void> {
  const resolved = path.resolve(filePath);
  await fs.mkdir(path.dirname(resolved), { recursive: true });
  const serialized = serializePresetIni(doc, options);
  await fs.writeFile(resolved, serialized, 'utf8');
}

/**
 * Saves all available models and their configurations to `.all_configs_available.ini`
 * inside the models root directory, including all sections regardless of enabled/disabled state.
 */
export async function saveAllConfigsAvailableFile(
  modelsDir: string,
  doc: PresetConfigDocument
): Promise<string> {
  const allConfigsPath = getAllConfigsFilePath(modelsDir);
  await fs.mkdir(path.dirname(allConfigsPath), { recursive: true });
  // Always include all sections in .all_configs_available.ini, preserving [*] intact
  const serialized = serializePresetIni(doc, { excludeDisabled: false, preserveCommon: true });
  await fs.writeFile(allConfigsPath, serialized, 'utf8');
  return allConfigsPath;
}

export const ALL_CONFIGS_AVAILABLE_FILENAME = '.all_configs_available.ini';

export function getAllConfigsFilePath(modelsDir: string): string {
  return path.join(path.resolve(modelsDir), ALL_CONFIGS_AVAILABLE_FILENAME);
}

/**
 * Loads `.all_configs_available.ini` from the models root directory if it exists,
 * or returns an empty `PresetConfigDocument`.
 */
export async function loadAllConfigsAvailableFile(modelsDir: string): Promise<PresetConfigDocument> {
  return loadPresetFile(getAllConfigsFilePath(modelsDir));
}

/**
 * Merges `.all_configs_available.ini` (which holds all configured models, including disabled ones)
 * with the currently exported preset file (`<presetPath>`), giving precedence to `exportedDoc`
 * for any sections or common keys present in both.
 */
export function mergePresetWithAllConfigs(
  allConfigsDoc: PresetConfigDocument,
  exportedDoc: PresetConfigDocument
): PresetConfigDocument {
  return {
    common: {
      ...allConfigsDoc.common,
      ...exportedDoc.common,
      custom: {
        ...allConfigsDoc.common.custom,
        ...exportedDoc.common.custom,
      },
    },
    models: {
      ...allConfigsDoc.models,
      ...exportedDoc.models,
    },
  };
}

/**
 * Computes initial `disabledSectionIds` by comparing the synced document against
 * `.all_configs_available.ini` and the currently exported preset file:
 * - Already in `exportedDoc`: enabled (`[✓]`)
 * - Known in `allConfigsDoc` but absent from `exportedDoc`: disabled (`[✗]`)
 * - Newly discovered (not in `allConfigsDoc` and not in `exportedDoc`): enabled for next save (`[+]`)
 */
export function computeInitialDisabledSectionIds(
  syncedDoc: PresetConfigDocument,
  allConfigsDoc: PresetConfigDocument,
  exportedDoc: PresetConfigDocument
): string[] {
  const exportedIds = new Set(Object.keys(exportedDoc.models));
  const knownIds = new Set(Object.keys(allConfigsDoc.models));
  const disabled: string[] = [];

  for (const sectionId of Object.keys(syncedDoc.models)) {
    if (!exportedIds.has(sectionId) && knownIds.has(sectionId)) {
      disabled.push(sectionId);
    }
  }

  return disabled;
}

/**
 * Renames a model/configuration section (`oldSectionId` -> `updatedSection.sectionId`)
 * inside a `PresetConfigDocument` while preserving section order and updating
 * `disabledSectionIds` if the section was disabled.
 */
export function renameModelSectionInDocument(
  doc: PresetConfigDocument,
  oldSectionId: string,
  updatedSection: ModelPresetSection
): { doc: PresetConfigDocument; renamed: boolean; reason?: string } {
  const newSectionId = updatedSection.sectionId.replace(/[\[\]]/g, '').trim();
  if (!newSectionId) {
    return { doc, renamed: false, reason: 'Section name cannot be empty.' };
  }
  if (!(oldSectionId in doc.models)) {
    return { doc, renamed: false, reason: `Section [${oldSectionId}] does not exist.` };
  }
  if (newSectionId === oldSectionId) {
    return {
      doc: {
        ...doc,
        models: {
          ...doc.models,
          [oldSectionId]: { ...updatedSection, sectionId: oldSectionId },
        },
      },
      renamed: false,
    };
  }
  if (newSectionId in doc.models) {
    return {
      doc,
      renamed: false,
      reason: `Section [${newSectionId}] already exists.`,
    };
  }

  const nextModels: Record<string, ModelPresetSection> = {};
  for (const [key, value] of Object.entries(doc.models)) {
    if (key === oldSectionId) {
      nextModels[newSectionId] = { ...updatedSection, sectionId: newSectionId };
    } else {
      nextModels[key] = value;
    }
  }

  const nextDisabled = doc.disabledSectionIds
    ? doc.disabledSectionIds.map((id) => (id === oldSectionId ? newSectionId : id))
    : undefined;

  return {
    doc: {
      ...doc,
      models: nextModels,
      disabledSectionIds: nextDisabled,
    },
    renamed: true,
  };
}
