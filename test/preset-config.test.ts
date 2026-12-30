import * as fs from 'node:fs/promises';
import * as os from 'node:os';
import * as path from 'node:path';
import { describe, expect, it } from 'vitest';
import {
  ALL_CONFIGS_AVAILABLE_FILENAME,
  buildModelCatalog,
  clearDisabledKey,
  computeInitialDisabledSectionIds,
  createEmptyPresetDocument,
  createSectionForSlot,
  getAllConfigsFilePath,
  getAvailableCombinationSlots,
  getSectionCombinationKey,
  getSectionsForCatalogEntry,
  isKeyDisabled,
  loadAllConfigsAvailableFile,
  loadPresetFile,
  mergePresetWithAllConfigs,
  parsePresetIni,
  renameModelSectionInDocument,
  sanitizeDraftOptions,
  saveAllConfigsAvailableFile,
  savePresetFile,
  serializePresetIni,
  syncPresetWithScan,
  toggleDisabledKey,
} from '../src/core/preset-config.js';
import {
  isValuelessFlag,
  ModelPresetSection,
  PresetConfigDocument,
  ScanResult,
  VALUELESS_FLAG_MARKER,
} from '../src/types/index.js';
import { getInheritedValueFromCommon } from '../src/ui/components/ModelEditorView.js';
import {
  getModelHeaderExportBadge,
  getSectionExportBadge,
} from '../src/ui/components/ModelListView.js';

describe('preset-config INI parser & serializer', () => {
  it('emits [*] for common configuration and includes draft options ONLY when model-draft is present', () => {
    const doc: PresetConfigDocument = {
      common: {
        jinja: true,
        device: 'CUDA0,CUDA1',
        'split-mode': 'layer',
        'mmproj-device': 'CUDA0',
        reasoning: 'auto',
        parallel: 4,
        'top-p': 0.95,
        'top-k': 40,
        temp: 0.7,
        'flash-attn': true,
        custom: {
          'cont-batching': 'true',
        },
      },
      models: {
        'Qwen2.5-VL-7B-Instruct-Q4_K_M': {
          sectionId: 'Qwen2.5-VL-7B-Instruct-Q4_K_M',
          model: '/models/qwen2/Qwen2.5-VL-7B-Instruct/Q4_K_M/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf',
          mmproj: '/models/qwen2/Qwen2.5-VL-7B-Instruct/mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf',
          'model-draft': '/models/qwen2/Qwen2.5-VL-7B-Instruct/Qwen2.5-VL-7B-Instruct-mtp.gguf',
          'n-gpu-layers': 99,
          'ctx-size': 16384,
          'cache-type-k-draft': 'q8_0',
          'cache-type-v-draft': 'q8_0',
          'n-gpu-layers-draft': 99,
          'spec-draft-device': 'CUDA0',
          'spec-draft-n-max': 16,
          'spec-draft-p-min': 0.75,
          'spec-type': 'draft-mtp',
          custom: {
            'no-webui': 'false',
          },
        },
        'Llama-3.1-8B-Instruct-Q8_0': {
          sectionId: 'Llama-3.1-8B-Instruct-Q8_0',
          model: '/models/llama/Llama-3.1-8B-Instruct/Q8_0/Llama-3.1-8B-Instruct-Q8_0.gguf',
          'n-gpu-layers': 99,
          // Even if draft properties are accidentally populated in memory, without `model-draft` they MUST NOT be emitted!
          'cache-type-k-draft': 'q4_0',
          'cache-type-v-draft': 'q4_0',
          'n-gpu-layers-draft': 32,
          'spec-draft-device': 'CUDA1',
          'spec-draft-n-max': 8,
          'spec-draft-p-min': 0.8,
          custom: {},
        },
      },
    };

    const ini = serializePresetIni(doc);

    // 1. Verify [*] header and common settings
    expect(ini).toContain('[*]');
    expect(ini).toContain('jinja = true');
    expect(ini).toContain('device = CUDA0,CUDA1');
    expect(ini).toContain('mmproj-device = CUDA0');
    expect(ini).toContain('split-mode = layer');
    expect(ini).toContain('reasoning = auto');
    expect(ini).toContain('parallel = 4');
    expect(ini).toContain('top-p = 0.95');
    expect(ini).toContain('top-k = 40');
    expect(ini).toContain('cont-batching = true');

    // 2. Verify Qwen section (which has `model-draft`) contains all draft options
    const qwenBlock = ini.split('[Llama-3.1-8B-Instruct-Q8_0]')[0];
    expect(qwenBlock).toContain('[Qwen2.5-VL-7B-Instruct-Q4_K_M]');
    expect(qwenBlock).toContain(
      'model-draft = /models/qwen2/Qwen2.5-VL-7B-Instruct/Qwen2.5-VL-7B-Instruct-mtp.gguf'
    );
    expect(qwenBlock).toContain('cache-type-k-draft = q8_0');
    expect(qwenBlock).toContain('cache-type-v-draft = q8_0');
    expect(qwenBlock).toContain('n-gpu-layers-draft = 99');
    expect(qwenBlock).toContain('spec-draft-device = CUDA0');
    expect(qwenBlock).toContain('spec-draft-n-max = 16');
    expect(qwenBlock).toContain('spec-draft-p-min = 0.75');
    expect(qwenBlock).toContain('spec-type = draft-mtp');

    // 3. Verify Llama section (which has NO `model-draft`) omits all draft options
    const llamaBlock = ini.split('[Llama-3.1-8B-Instruct-Q8_0]')[1];
    expect(llamaBlock).toBeDefined();
    expect(llamaBlock).not.toContain('model-draft');
    expect(llamaBlock).not.toContain('cache-type-k-draft');
    expect(llamaBlock).not.toContain('cache-type-v-draft');
    expect(llamaBlock).not.toContain('n-gpu-layers-draft');
    expect(llamaBlock).not.toContain('spec-draft-device');
    expect(llamaBlock).not.toContain('spec-draft-n-max');
    expect(llamaBlock).not.toContain('spec-draft-p-min');
    expect(llamaBlock).not.toContain('spec-type');
  });

  it('round-trips INI files and strips orphan draft options when parsing a model without model-draft', () => {
    const rawIni = `
[*]
jinja = true
top-p = 0.9
top-k = 50
custom-global = "hello world"

[Model-With-Draft]
model = /path/to/main.gguf
model-draft = /path/to/draft.gguf
cache-type-k-draft = f16
cache-type-v-draft = f16
n-gpu-layers-draft = 99
spec-draft-n-max = 12
spec-draft-p-min = 0.6
spec-type = draft-mtp

[Model-Without-Draft]
model = /path/to/other.gguf
cache-type-k-draft = f16
spec-draft-n-max = 12
spec-type = draft-mtp
`;

    const parsed = parsePresetIni(rawIni);

    expect(parsed.common.jinja).toBe(true);
    expect(parsed.common['top-p']).toBe(0.9);
    expect(parsed.common['top-k']).toBe(50);
    expect(parsed.common.custom['custom-global']).toBe('hello world');

    const withDraft = parsed.models['Model-With-Draft'];
    expect(withDraft['model-draft']).toBe('/path/to/draft.gguf');
    expect(withDraft['cache-type-k-draft']).toBe('f16');
    expect(withDraft['cache-type-v-draft']).toBe('f16');
    expect(withDraft['n-gpu-layers-draft']).toBe(99);
    expect(withDraft['spec-draft-n-max']).toBe(12);
    expect(withDraft['spec-draft-p-min']).toBe(0.6);
    expect(withDraft['spec-type']).toBe('draft-mtp');

    const withoutDraft = parsed.models['Model-Without-Draft'];
    expect(withoutDraft['model-draft']).toBeUndefined();
    expect(withoutDraft['cache-type-k-draft']).toBeUndefined();
    expect(withoutDraft['spec-draft-n-max']).toBeUndefined();
    expect(withoutDraft['spec-type']).toBeUndefined();

    // Removing model-draft and calling sanitizeDraftOptions clears all draft fields
    const copy: ModelPresetSection = { ...withDraft, 'model-draft': '' };
    sanitizeDraftOptions(copy);
    expect(copy['model-draft']).toBeUndefined();
    expect(copy['cache-type-k-draft']).toBeUndefined();
    expect(copy['spec-draft-n-max']).toBeUndefined();
    expect(copy['spec-type']).toBeUndefined();
  });

  it('supports multiple mixture configurations (base, +mmproj, +mtp, +mmproj+mtp) for a single base model and preserves them across scans', () => {
    const mockScan: ScanResult = {
      rootDir: '/models',
      files: [],
      orphanAuxFiles: [],
      groups: [
        {
          family: 'qwen2',
          modelName: 'Qwen2.5-VL-7B-Instruct',
          variants: [
            {
              id: 'Qwen2.5-VL-7B-Instruct-Q4_K_M',
              family: 'qwen2',
              modelName: 'Qwen2.5-VL-7B-Instruct',
              quantization: 'Q4_K_M',
              primaryFile: {
                filePath: '/models/qwen2/Qwen2.5-VL-7B-Instruct/Q4_K_M/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf',
                fileName: 'Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf',
                fileSize: 1024,
                role: 'model',
                family: 'qwen2',
                modelName: 'Qwen2.5-VL-7B-Instruct',
                quantization: 'Q4_K_M',
                headerParsed: true,
                metadata: { rawKv: {} },
              },
              allShardFiles: [],
            },
          ],
          mmprojFiles: [
            {
              filePath: '/models/qwen2/Qwen2.5-VL-7B-Instruct/mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf',
              fileName: 'mmproj-Qwen2.5-VL-7B-Instruct-f16.gguf',
              fileSize: 512,
              role: 'mmproj',
              family: 'qwen2',
              modelName: 'Qwen2.5-VL-7B-Instruct',
              quantization: 'F16',
              headerParsed: true,
              metadata: { rawKv: {} },
            },
          ],
          mtpFiles: [
            {
              filePath: '/models/qwen2/Qwen2.5-VL-7B-Instruct/Qwen2.5-VL-7B-Instruct-mtp-Q8_0.gguf',
              fileName: 'Qwen2.5-VL-7B-Instruct-mtp-Q8_0.gguf',
              fileSize: 512,
              role: 'mtp',
              family: 'qwen2',
              modelName: 'Qwen2.5-VL-7B-Instruct',
              quantization: 'Q8_0',
              headerParsed: true,
              metadata: { rawKv: {} },
            },
          ],
        },
      ],
    };

    const catalog = buildModelCatalog(mockScan);
    expect(catalog).toHaveLength(1);
    const entry = catalog[0];

    // Should expose 4 combination slots: base, vision, mtp, vision+mtp
    const slots = getAvailableCombinationSlots(entry);
    expect(slots.map((s) => s.key)).toEqual(['base', 'vision', 'mtp', 'vision+mtp']);

    // Start with default synced doc (which creates the full vision+mtp section)
    const doc = syncPresetWithScan(mockScan);
    expect(Object.keys(doc.models)).toEqual(['Qwen2.5-VL-7B-Instruct-Q4_K_M']);

    // Enable the 'base' (no mmproj, no mtp), 'vision' (+mmproj only), and 'mtp' (+mtp only) slots for the same model
    for (const slot of slots) {
      if (slot.key === 'vision+mtp') continue;
      const newSec = createSectionForSlot(entry, slot, doc.models);
      doc.models[newSec.sectionId] = newSec;
    }

    // Configure distinct settings on each mixture
    doc.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-base']['ctx-size'] = 32768;
    doc.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-mtp']['spec-draft-n-max'] = 16;

    const entrySections = getSectionsForCatalogEntry(entry, doc.models);
    expect(entrySections).toHaveLength(4);
    expect(entrySections.map((s) => getSectionCombinationKey(s)).sort()).toEqual(
      ['base', 'mtp', 'vision', 'vision+mtp'].sort()
    );

    // Rescanning must preserve all 4 configurations of the same model!
    const resynced = syncPresetWithScan(mockScan, doc);
    expect(Object.keys(resynced.models)).toHaveLength(4);
    expect(resynced.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-base']['ctx-size']).toBe(32768);
    expect(resynced.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-base'].mmproj).toBeUndefined();
    expect(resynced.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-base']['model-draft']).toBeUndefined();
    expect(resynced.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-mtp']['spec-draft-n-max']).toBe(16);
    expect(resynced.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-mtp']['spec-type']).toBe('draft-mtp');
    expect(resynced.models['Qwen2.5-VL-7B-Instruct-Q4_K_M-mtp'].mmproj).toBeUndefined();
  });

  it('exports toggle flags as "FLAG = true" in [*] and [model] sections while preserving valueless toggle state in memory', () => {
    const doc: PresetConfigDocument = {
      common: {
        jinja: true,
        custom: {
          'no-warmup': VALUELESS_FLAG_MARKER,
          'custom-kv': 'some-value',
        },
      },
      models: {
        'Qwen3-8B-Q4_K_M': {
          sectionId: 'Qwen3-8B-Q4_K_M',
          model: '/models/qwen3/Qwen3-8B/Q4_K_M/Qwen3-8B-Q4_K_M.gguf',
          custom: {
            'no-webui': VALUELESS_FLAG_MARKER,
            'special-toggle': VALUELESS_FLAG_MARKER,
            'override-kv': 'foo=bar',
          },
        },
      },
    };

    const ini = serializePresetIni(doc);
    const lines = ini.split(/\r?\n/).map((l) => l.trim());

    // Export format expected by llama serve INI: FLAG = true
    expect(lines).toContain('no-warmup = true');
    expect(lines).not.toContain('no-warmup = __TOGGLE_FLAG__');
    expect(lines).toContain('custom-kv = some-value');
    expect(lines).toContain('no-webui = true');
    expect(lines).toContain('special-toggle = true');
    expect(lines).toContain('override-kv = foo=bar');

    const roundTripped = parsePresetIni(ini);
    // When read from INI, standard key = value is parsed (custom-kv and string 'true')
    expect(roundTripped.common.custom['no-warmup']).toBe('true');
    expect(roundTripped.common.custom['custom-kv']).toBe('some-value');
    expect(roundTripped.models['Qwen3-8B-Q4_K_M'].custom['no-webui']).toBe('true');
    expect(roundTripped.models['Qwen3-8B-Q4_K_M'].custom['special-toggle']).toBe('true');
    expect(roundTripped.models['Qwen3-8B-Q4_K_M'].custom['override-kv']).toBe('foo=bar');
    // isValuelessFlag recognises VALUELESS_FLAG_MARKER, boolean true, and string 'true'
    expect(isValuelessFlag(roundTripped.common.custom['no-warmup'])).toBe(true);
    expect(isValuelessFlag(roundTripped.models['Qwen3-8B-Q4_K_M'].custom['no-webui'])).toBe(true);
    expect(isValuelessFlag(roundTripped.models['Qwen3-8B-Q4_K_M'].custom['special-toggle'])).toBe(true);
  });

  it('resolves inherited values from [*] common configuration for unset per-model fields', () => {
    const common = {
      jinja: true,
      device: 'CUDA0',
      'split-mode': 'layer',
      reasoning: 'auto',
      parallel: 4,
      'top-p': 0.95,
      'ctx-size': 16384,
      custom: {
        'tensor-split': '3,1',
      },
    };

    expect(getInheritedValueFromCommon(common, 'jinja')).toBe(true);
    expect(getInheritedValueFromCommon(common, 'device')).toBe('CUDA0');
    expect(getInheritedValueFromCommon(common, 'split-mode')).toBe('layer');
    expect(getInheritedValueFromCommon(common, 'reasoning')).toBe('auto');
    expect(getInheritedValueFromCommon(common, 'parallel')).toBe(4);
    expect(getInheritedValueFromCommon(common, 'top-p')).toBe(0.95);
    expect(getInheritedValueFromCommon(common, 'ctx-size')).toBe(16384);
    expect(getInheritedValueFromCommon(common, 'tensor-split')).toBe('3,1');
    expect(getInheritedValueFromCommon(common, 'seed')).toBeUndefined();
    expect(getInheritedValueFromCommon(common, 'model')).toBeUndefined();
  });

  it('saves all configurations to .all_configs_available.ini and exports only enabled configurations to the user preset file', async () => {
    const doc: PresetConfigDocument = {
      common: {
        jinja: true,
        custom: {},
      },
      models: {
        'Model-A': {
          sectionId: 'Model-A',
          model: '/models/model-a.gguf',
          custom: {},
        },
        'Model-B': {
          sectionId: 'Model-B',
          model: '/models/model-b.gguf',
          custom: {},
        },
        'Model-C': {
          sectionId: 'Model-C',
          model: '/models/model-c.gguf',
          custom: {},
        },
      },
      disabledSectionIds: ['Model-B'],
    };

    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'preset-export-test-'));
    try {
      const exportPath = path.join(tmpDir, 'exported-preset.ini');

      // 1. Export user preset file (excludes disabled 'Model-B')
      await savePresetFile(exportPath, doc, { excludeDisabled: true });
      const exportedDoc = await loadPresetFile(exportPath);
      expect(Object.keys(exportedDoc.models)).toContain('Model-A');
      expect(Object.keys(exportedDoc.models)).not.toContain('Model-B');
      expect(Object.keys(exportedDoc.models)).toContain('Model-C');

      // 2. Save .all_configs_available.ini in modelsDir (contains ALL models: A, B, and C)
      const allConfigsPath = await saveAllConfigsAvailableFile(tmpDir, doc);
      expect(allConfigsPath).toBe(path.join(tmpDir, ALL_CONFIGS_AVAILABLE_FILENAME));
      expect(allConfigsPath).toBe(getAllConfigsFilePath(tmpDir));

      const allConfigsDoc = await loadPresetFile(allConfigsPath);
      expect(Object.keys(allConfigsDoc.models)).toContain('Model-A');
      expect(Object.keys(allConfigsDoc.models)).toContain('Model-B');
      expect(Object.keys(allConfigsDoc.models)).toContain('Model-C');
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('infers export status from .all_configs_available.ini + exported preset and computes 4-state UI badges', async () => {
    const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'preset-diff-state-test-'));
    try {
      const exportPath = path.join(tmpDir, 'exported-preset.ini');

      // Existing .all_configs_available.ini has Model-A (exported) and Model-B (not exported, with custom temp)
      const savedAllConfigs: PresetConfigDocument = {
        common: { temp: 0.6, custom: {} },
        models: {
          'Model-A': { sectionId: 'Model-A', model: '/models/a.gguf', custom: {} },
          'Model-B': { sectionId: 'Model-B', model: '/models/b.gguf', temp: 0.3, custom: {} },
        },
        disabledSectionIds: ['Model-B'],
      };

      await savePresetFile(exportPath, savedAllConfigs, { excludeDisabled: true });
      await saveAllConfigsAvailableFile(tmpDir, savedAllConfigs);

      const allConfigsDoc = await loadAllConfigsAvailableFile(tmpDir);
      const exportedDoc = await loadPresetFile(exportPath);
      const merged = mergePresetWithAllConfigs(allConfigsDoc, exportedDoc);

      // Model-B's custom temp from .all_configs_available.ini is preserved
      expect(merged.models['Model-B']?.temp).toBe(0.3);

      // Simulate a newly discovered Model-C added by scan
      const syncedDoc: PresetConfigDocument = {
        common: merged.common,
        models: {
          ...merged.models,
          'Model-C': { sectionId: 'Model-C', model: '/models/c.gguf', custom: {} },
        },
      };

      const disabledIds = computeInitialDisabledSectionIds(syncedDoc, allConfigsDoc, exportedDoc);
      // Model-B was known in .all_configs_available.ini and absent from exportedDoc -> disabled [✗]
      // Model-C is newly discovered -> enabled for next save [+]
      expect(disabledIds).toEqual(['Model-B']);

      const exportedIds = Object.keys(exportedDoc.models); // ['Model-A']

      // 1. Exported & staying exported -> green [✓]
      expect(getSectionExportBadge('Model-A', disabledIds, exportedIds)).toEqual({
        state: 'exported',
        symbol: '[✓]',
        color: 'green',
        isDisabled: false,
      });

      // 2. Not exported & staying not exported -> red [✗]
      expect(getSectionExportBadge('Model-B', disabledIds, exportedIds)).toEqual({
        state: 'not-exported',
        symbol: '[✗]',
        color: 'red',
        isDisabled: true,
      });

      // 3. Newly discovered (not in exportedIds, not disabled) -> yellow [+]
      expect(getSectionExportBadge('Model-C', disabledIds, exportedIds)).toEqual({
        state: 'to-add',
        symbol: '[+]',
        color: 'yellow',
        isDisabled: false,
      });

      // 4. Currently exported, toggled off before save -> orange [-]
      expect(getSectionExportBadge('Model-A', ['Model-A', 'Model-B'], exportedIds)).toEqual({
        state: 'to-remove',
        symbol: '[-]',
        color: '#FFA500',
        isDisabled: true,
      });

      // Parent header badge: mixed states show [~], uniform states show their shared symbol
      expect(
        getModelHeaderExportBadge(
          [syncedDoc.models['Model-A']!, syncedDoc.models['Model-B']!],
          disabledIds,
          exportedIds
        )
      ).toEqual({ symbol: '[~]', color: 'cyan', isAllDisabled: false });

      expect(
        getModelHeaderExportBadge([syncedDoc.models['Model-C']!], disabledIds, exportedIds)
      ).toEqual({ symbol: '[+]', color: 'yellow', isAllDisabled: false });

      // First run (neither file exists): all discovered models default to enabled -> [+]
      const emptyDoc = createEmptyPresetDocument();
      const firstRunDisabled = computeInitialDisabledSectionIds(syncedDoc, emptyDoc, emptyDoc);
      expect(firstRunDisabled).toEqual([]);
      expect(getSectionExportBadge('Model-A', firstRunDisabled, [])).toEqual({
        state: 'to-add',
        symbol: '[+]',
        color: 'yellow',
        isDisabled: false,
      });
    } finally {
      await fs.rm(tmpDir, { recursive: true, force: true });
    }
  });

  it('renames a model or custom configuration section while preserving order, disabled state, and preventing collisions', () => {
    const doc: PresetConfigDocument = {
      common: { custom: {} },
      models: {
        'Model-A': { sectionId: 'Model-A', model: '/models/a.gguf', temp: 0.7, custom: {} },
        'Model-A-custom': {
          sectionId: 'Model-A-custom',
          model: '/models/a.gguf',
          temp: 0.2,
          custom: {},
        },
        'Model-B': { sectionId: 'Model-B', model: '/models/b.gguf', custom: {} },
      },
      disabledSectionIds: ['Model-A-custom'],
    };

    // Successful rename preserves order and updates disabledSectionIds
    const res = renameModelSectionInDocument(doc, 'Model-A-custom', {
      ...doc.models['Model-A-custom']!,
      sectionId: '[Model-A-coding]',
    });
    expect(res.renamed).toBe(true);
    expect(Object.keys(res.doc.models)).toEqual(['Model-A', 'Model-A-coding', 'Model-B']);
    expect(res.doc.models['Model-A-coding']?.sectionId).toBe('Model-A-coding');
    expect(res.doc.models['Model-A-coding']?.temp).toBe(0.2);
    expect(res.doc.disabledSectionIds).toEqual(['Model-A-coding']);

    // Collision is rejected
    const collision = renameModelSectionInDocument(res.doc, 'Model-A-coding', {
      ...res.doc.models['Model-A-coding']!,
      sectionId: 'Model-B',
    });
    expect(collision.renamed).toBe(false);
    expect(collision.reason).toContain('already exists');

    // Empty name is rejected
    const empty = renameModelSectionInDocument(res.doc, 'Model-A-coding', {
      ...res.doc.models['Model-A-coding']!,
      sectionId: '   ',
    });
    expect(empty.renamed).toBe(false);
  });

  it('parses, normalizes (ncffn -> n-cpu-ffn, mg -> main-gpu), and serializes n-cpu-ffn and main-gpu', () => {
    const ini = `
[*]
jinja = true
mg = 0

[Llama-3-70B-Q4_K_M]
model = /models/llama/Llama-3-70B/Q4_K_M/llama-3-70b.gguf
n-gpu-layers = 99
ncffn = 12
main-gpu = 1
`;
    const parsed = parsePresetIni(ini);
    expect(parsed.common['main-gpu']).toBe(0);
    expect(parsed.common.custom).toEqual({});
    expect(parsed.models['Llama-3-70B-Q4_K_M']?.['n-cpu-ffn']).toBe(12);
    expect(parsed.models['Llama-3-70B-Q4_K_M']?.['main-gpu']).toBe(1);
    expect(parsed.models['Llama-3-70B-Q4_K_M']?.custom).toEqual({});

    const serialized = serializePresetIni(parsed);
    expect(serialized).toContain('main-gpu = 0');
    expect(serialized).toContain('main-gpu = 1');
    expect(serialized).toContain('n-cpu-ffn = 12');
    expect(serialized).not.toContain('ncffn');
  });

  it('parses, normalizes (fitt -> fit-target, fitc -> fit-ctx), and serializes fit options in [*] and [model]', () => {
    const ini = `
[*]
fit = on
fitt = 1024
fitc = 8192

[Dense-Model]
model = /models/llama/Dense/Q4_K_M/dense.gguf
fit = off
fit-target = 512,512
fit-ctx = 16384
`;
    const parsed = parsePresetIni(ini);
    expect(parsed.common.fit).toBe('on');
    expect(parsed.common['fit-target']).toBe(1024);
    expect(parsed.common['fit-ctx']).toBe(8192);
    expect(parsed.common.custom).toEqual({});

    expect(parsed.models['Dense-Model']?.fit).toBe('off');
    expect(parsed.models['Dense-Model']?.['fit-target']).toBe('512,512');
    expect(parsed.models['Dense-Model']?.['fit-ctx']).toBe(16384);
    expect(parsed.models['Dense-Model']?.custom).toEqual({});

    const serialized = serializePresetIni(parsed);
    expect(serialized).toContain('fit = on');
    expect(serialized).toContain('fit-target = 1024');
    expect(serialized).toContain('fit-ctx = 8192');
    expect(serialized).toContain('fit = off');
    expect(serialized).toContain('fit-target = 512,512');
    expect(serialized).toContain('fit-ctx = 16384');
  });

  it('supports load-mode (and lm alias) and migrates legacy no-mmap / mlock flags', () => {
    const ini = `
[*]
lm = auto

[Model-Explicit]
model = /models/m1.gguf
load-mode = dio

[Model-Legacy-NoMmap]
model = /models/m2.gguf
no-mmap = true

[Model-Legacy-Mlock]
model = /models/m3.gguf
mlock = true

[Model-Legacy-Both]
model = /models/m4.gguf
no-mmap = true
mlock = true
`;
    const parsed = parsePresetIni(ini);
    expect(parsed.common['load-mode']).toBe('auto');
    expect(parsed.models['Model-Explicit']?.['load-mode']).toBe('dio');
    expect(parsed.models['Model-Legacy-NoMmap']?.['load-mode']).toBe('none');
    expect(parsed.models['Model-Legacy-NoMmap']?.custom).toEqual({});
    expect(parsed.models['Model-Legacy-Mlock']?.['load-mode']).toBe('mmap+mlock');
    expect(parsed.models['Model-Legacy-Both']?.['load-mode']).toBe('mlock');

    const serialized = serializePresetIni(parsed);
    expect(serialized).toContain('load-mode = auto');
    expect(serialized).toContain('load-mode = dio');
    expect(serialized).toContain('load-mode = none');
    expect(serialized).toContain('load-mode = mmap+mlock');
    expect(serialized).toContain('load-mode = mlock');
    expect(serialized).not.toContain('no-mmap');
  });

  it('completely disables per-model parameters including skipping [*] global defaults, with lossless INI round-trip', () => {
    const baseModelB: ModelPresetSection = {
      sectionId: 'Model-B',
      model: '/models/b.gguf',
      temp: 0.9,
      custom: { 'custom-flag': 'local' },
    };

    // Disabling temp clears local temp=0.9 and marks temp disabled
    let modelB = toggleDisabledKey(baseModelB, 'temp');
    expect(modelB.temp).toBeUndefined();
    expect(isKeyDisabled(modelB, 'temp')).toBe(true);

    // Disabling custom-flag clears local custom flag and marks it disabled
    modelB = toggleDisabledKey(modelB, 'custom-flag');
    expect(modelB.custom['custom-flag']).toBeUndefined();
    expect(isKeyDisabled(modelB, 'custom-flag')).toBe(true);

    // Disabling a toggle custom flag from [*]
    modelB = toggleDisabledKey(modelB, 'no-warmup');
    expect(isKeyDisabled(modelB, 'no-warmup')).toBe(true);

    // Required identity keys cannot be disabled
    expect(isKeyDisabled(toggleDisabledKey(modelB, 'model'), 'model')).toBe(false);

    const doc: PresetConfigDocument = {
      common: {
        jinja: true,
        temp: 0.7,
        'ctx-size': 32768,
        custom: {
          'custom-flag': 'global-val',
          'no-warmup': VALUELESS_FLAG_MARKER,
        },
      },
      models: {
        'Model-A': {
          sectionId: 'Model-A',
          model: '/models/a.gguf',
          custom: {},
        },
        'Model-B': modelB,
        'Model-C': {
          sectionId: 'Model-C',
          model: '/models/c.gguf',
          temp: 0.2,
          custom: {},
        },
      },
    };

    // Exported preset promotes `temp`, `custom-flag`, and `no-warmup` out of [*]
    // so llama serve does NOT pass them to Model-B, while Model-A still receives them!
    const exportedIni = serializePresetIni(doc);

    const commonBlock = exportedIni.split('[Model-A]')[0]!;
    const modelABlock = exportedIni.split('[Model-A]')[1]!.split('[Model-B]')[0]!;
    const modelBBlock = exportedIni.split('[Model-B]')[1]!.split('[Model-C]')[0]!;
    const modelCBlock = exportedIni.split('[Model-C]')[1]!;

    // Non-disabled common keys remain active in [*]
    expect(commonBlock).toContain('\njinja = true');
    expect(commonBlock).toContain('\nctx-size = 32768');
    // Promoted keys are NOT active INI lines in [*] (only comments)
    expect(commonBlock).not.toMatch(/^temp\s*=/m);
    expect(commonBlock).not.toMatch(/^custom-flag\s*=/m);
    expect(commonBlock).not.toMatch(/^no-warmup\s*=/m);

    // Model-A receives materialized inherited values
    expect(modelABlock).toMatch(/^temp = 0\.7$/m);
    expect(modelABlock).toMatch(/^custom-flag = global-val$/m);
    expect(modelABlock).toMatch(/^no-warmup = true$/m);

    // Model-B has NONE of the disabled parameters as active INI lines
    expect(modelBBlock).not.toMatch(/^temp\s*=/m);
    expect(modelBBlock).not.toMatch(/^custom-flag\s*=/m);
    expect(modelBBlock).not.toMatch(/^no-warmup\s*=/m);

    // Model-C keeps its explicit override temp = 0.2 and receives inherited custom flags
    expect(modelCBlock).toMatch(/^temp = 0\.2$/m);
    expect(modelCBlock).toMatch(/^custom-flag = global-val$/m);
    expect(modelCBlock).toMatch(/^no-warmup = true$/m);

    // Lossless round-trip: re-parsing the exported INI restores [*] common defaults,
    // keeps Model-A inheriting (not explicit), and restores Model-B's disabledKeys!
    const reparsed = parsePresetIni(exportedIni);
    expect(reparsed.common.temp).toBe(0.7);
    expect(reparsed.common.custom['custom-flag']).toBe('global-val');
    expect(isValuelessFlag(reparsed.common.custom['no-warmup'])).toBe(true);
    expect(reparsed.models['Model-A']?.temp).toBeUndefined();
    expect(reparsed.models['Model-A']?.custom['custom-flag']).toBeUndefined();
    expect(reparsed.models['Model-C']?.temp).toBe(0.2);
    expect(isKeyDisabled(reparsed.models['Model-B']!, 'temp')).toBe(true);
    expect(isKeyDisabled(reparsed.models['Model-B']!, 'custom-flag')).toBe(true);
    expect(isKeyDisabled(reparsed.models['Model-B']!, 'no-warmup')).toBe(true);

    // Clearing disabled key re-enables inheritance
    const reEnabled = clearDisabledKey(reparsed.models['Model-B']!, 'temp');
    expect(isKeyDisabled(reEnabled, 'temp')).toBe(false);
  });

  it('syncs and serializes multi-part sharded models (e.g. Qwen4 UD-Q4_K_M) pointing strictly to shard 1', () => {
    const shard1Path =
      '/models/qwen4moe/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf';
    const shard2Path =
      '/models/qwen4moe/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf';

    const mockScan: ScanResult = {
      rootDir: '/models',
      files: [],
      orphanAuxFiles: [],
      groups: [
        {
          family: 'qwen4moe',
          modelName: 'Qwen4-35B-A3B',
          mmprojFiles: [],
          mtpFiles: [],
          variants: [
            {
              id: 'Qwen4-35B-A3B-UD-Q4_K_M',
              family: 'qwen4moe',
              modelName: 'Qwen4-35B-A3B',
              quantization: 'UD-Q4_K_M',
              totalFileSize: 2048,
              shardsScattered: false,
              primaryFile: {
                filePath: shard1Path,
                fileName: 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
                fileSize: 1024,
                role: 'model',
                family: 'qwen4moe',
                modelName: 'Qwen4-35B-A3B',
                quantization: 'UD-Q4_K_M',
                isMoe: true,
                shard: {
                  index: 1,
                  total: 2,
                  baseFilename: 'Qwen4-35B-A3B-UD-Q4_K_M.gguf',
                },
                headerParsed: true,
                metadata: { rawKv: {} },
              },
              allShardFiles: [
                {
                  filePath: shard1Path,
                  fileName: 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',
                  fileSize: 1024,
                  role: 'model',
                  family: 'qwen4moe',
                  modelName: 'Qwen4-35B-A3B',
                  quantization: 'UD-Q4_K_M',
                  isMoe: true,
                  shard: {
                    index: 1,
                    total: 2,
                    baseFilename: 'Qwen4-35B-A3B-UD-Q4_K_M.gguf',
                  },
                  headerParsed: true,
                  metadata: { rawKv: {} },
                },
                {
                  filePath: shard2Path,
                  fileName: 'Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf',
                  fileSize: 1024,
                  role: 'model',
                  family: 'qwen4moe',
                  modelName: 'Qwen4-35B-A3B',
                  quantization: 'UD-Q4_K_M',
                  isMoe: true,
                  shard: {
                    index: 2,
                    total: 2,
                    baseFilename: 'Qwen4-35B-A3B-UD-Q4_K_M.gguf',
                  },
                  headerParsed: true,
                  metadata: { rawKv: {} },
                },
              ],
            },
          ],
        },
      ],
    };

    const catalog = buildModelCatalog(mockScan);
    expect(catalog).toHaveLength(1);
    expect(catalog[0]?.shardCount).toBe(2);
    expect(catalog[0]?.expectedShardTotal).toBe(2);
    expect(catalog[0]?.totalFileSize).toBe(2048);

    // Even if an existing preset mistakenly pointed to shard 2, sync updates it to shard 1 while preserving settings
    const existingDoc: PresetConfigDocument = {
      common: { jinja: true, custom: {} },
      models: {
        'Qwen4-35B-A3B-UD-Q4_K_M': {
          sectionId: 'Qwen4-35B-A3B-UD-Q4_K_M',
          model: shard2Path,
          'ctx-size': 32768,
          custom: {},
        },
      },
    };

    const synced = syncPresetWithScan(mockScan, existingDoc);
    expect(Object.keys(synced.models)).toEqual(['Qwen4-35B-A3B-UD-Q4_K_M']);
    expect(synced.models['Qwen4-35B-A3B-UD-Q4_K_M']?.model).toBe(shard1Path);
    expect(synced.models['Qwen4-35B-A3B-UD-Q4_K_M']?.['ctx-size']).toBe(32768);

    const ini = serializePresetIni(synced);
    expect(ini).toContain('[Qwen4-35B-A3B-UD-Q4_K_M]');
    expect(ini).toContain(`model = ${shard1Path}`);
    expect(ini).not.toContain('00002-of-00002');
  });
});

