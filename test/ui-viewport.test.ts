import { describe, expect, it } from 'vitest';
import {
  computeScrollWindow,
  truncateMiddle,
  wrapTextToLines,
} from '../src/ui/hooks/useTerminalSize.js';
import { computeTextInputViewport } from '../src/ui/components/BottomTextEditorBar.js';
import {
  buildDeleteTargetForGroupRow,
  buildGroupNavRows,
  getGroupKey,
} from '../src/ui/components/ScanOrganizeView.js';
import {
  getHotkeysHelpForContext,
  HelpContextId,
} from '../src/ui/components/HotkeysHelpModal.js';
import type { ModelGroup, ScannedGgufFile } from '../src/types/index.js';

describe('UI viewport & vertical scrolling helpers', () => {
  it('returns the full range when totalItems fits within maxVisibleItems', () => {
    const win = computeScrollWindow(5, 2, 10);
    expect(win).toEqual({
      startIndex: 0,
      endIndex: 5,
      hasMoreAbove: false,
      hasMoreBelow: false,
    });
  });

  it('centers the selectedIndex and reports hasMoreAbove / hasMoreBelow when scrolling vertically', () => {
    // At top of list
    const topWin = computeScrollWindow(20, 0, 6);
    expect(topWin).toEqual({
      startIndex: 0,
      endIndex: 6,
      hasMoreAbove: false,
      hasMoreBelow: true,
    });

    // In middle of list
    const midWin = computeScrollWindow(20, 10, 6);
    expect(midWin).toEqual({
      startIndex: 7,
      endIndex: 13,
      hasMoreAbove: true,
      hasMoreBelow: true,
    });

    // At bottom of list
    const bottomWin = computeScrollWindow(20, 19, 6);
    expect(bottomWin).toEqual({
      startIndex: 14,
      endIndex: 20,
      hasMoreAbove: true,
      hasMoreBelow: false,
    });
  });

  it('middle-truncates long paths so horizontal lines never overflow the terminal width', () => {
    const shortStr = '/models/qwen2/model.gguf';
    expect(truncateMiddle(shortStr, 30)).toBe(shortStr);

    const longStr = '/home/user/models/qwen2/Qwen2.5-VL-7B-Instruct/Q4_K_M/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf';
    const truncated = truncateMiddle(longStr, 35);
    expect(truncated.length).toBe(35);
    expect(truncated).toContain('…');
    expect(truncated.startsWith('/home/user/models')).toBe(true);
    expect(truncated.endsWith('-Q4_K_M.gguf')).toBe(true);
  });

  it('computes a horizontal sliding viewport around cursorPos for BottomTextEditorBar when editing long strings', () => {
    const longPath =
      '/home/ronny/models/qwen3/Qwen3-30B-A3B-Instruct/Q4_K_M/Qwen3-30B-A3B-Instruct-Q4_K_M.gguf';

    // Cursor at end of long string in a 40-column bar
    const endVp = computeTextInputViewport(longPath, longPath.length, 40);
    expect(endVp.hasLeftOverflow).toBe(true);
    expect(endVp.hasRightOverflow).toBe(false);
    expect(endVp.beforeCursor.endsWith('Instruct-Q4_K_M.gguf')).toBe(true);
    expect(endVp.cursorChar).toBe(' ');

    // Cursor at start of long string
    const startVp = computeTextInputViewport(longPath, 0, 40);
    expect(startVp.hasLeftOverflow).toBe(false);
    expect(startVp.hasRightOverflow).toBe(true);
    expect(startVp.cursorChar).toBe('/');
    expect(startVp.afterCursor.startsWith('home/ronny/models')).toBe(true);
  });

  it('wraps long command lines and output lines into multiline arrays so no text is truncated', () => {
    const longCmd =
      'Cmd: llama cli --jinja --model /models/qwen3/Qwen3-30B-A3B/Q4_K_M/Qwen3-30B-A3B-Q4_K_M.gguf --n-gpu-layers 99 --n-cpu-moe 8 -p "why is the sky blue?" --single-turn';
    const lines = wrapTextToLines(longCmd, 50);
    expect(lines.length).toBeGreaterThan(2);
    expect(lines.every((l) => l.length <= 50)).toBe(true);
    expect(lines.join(' ').replace(/\s+/g, ' ')).toContain('--n-cpu-moe 8');
    expect(lines.join(' ').replace(/\s+/g, ' ')).toContain('--single-turn');
  });
});

function makeScannedFile(
  filePath: string,
  role: 'model' | 'mmproj' | 'mtp',
  family: string,
  modelName: string,
  quantization: string
): ScannedGgufFile {
  const fileName = filePath.split('/').pop() ?? filePath;
  return {
    filePath,
    fileName,
    fileSize: 1024,
    role,
    family,
    modelName,
    quantization,
    headerParsed: true,
    metadata: { rawKv: {} },
  };
}

describe('ScanOrganizeView collapsible group navigation & per-item deletion', () => {
  const shard1 = makeScannedFile(
    '/models/qwen2/Qwen2.5-VL-7B/Q4_K_M/qwen-q4-00001-of-00002.gguf',
    'model',
    'qwen2',
    'Qwen2.5-VL-7B',
    'Q4_K_M'
  );
  const shard2 = makeScannedFile(
    '/models/qwen2/Qwen2.5-VL-7B/Q4_K_M/qwen-q4-00002-of-00002.gguf',
    'model',
    'qwen2',
    'Qwen2.5-VL-7B',
    'Q4_K_M'
  );
  const q8File = makeScannedFile(
    '/models/qwen2/Qwen2.5-VL-7B/Q8_0/qwen-q8.gguf',
    'model',
    'qwen2',
    'Qwen2.5-VL-7B',
    'Q8_0'
  );
  const mmprojFile = makeScannedFile(
    '/models/qwen2/Qwen2.5-VL-7B/mmproj-qwen-f16.gguf',
    'mmproj',
    'qwen2',
    'Qwen2.5-VL-7B',
    'F16'
  );
  const mtpFile = makeScannedFile(
    '/models/qwen2/Qwen2.5-VL-7B/mtp-qwen.gguf',
    'mtp',
    'qwen2',
    'Qwen2.5-VL-7B',
    'Q8_0'
  );

  const sampleGroups: ModelGroup[] = [
    {
      family: 'qwen2',
      modelName: 'Qwen2.5-VL-7B',
      variants: [
        {
          id: 'Qwen2.5-VL-7B-Q4_K_M',
          family: 'qwen2',
          modelName: 'Qwen2.5-VL-7B',
          quantization: 'Q4_K_M',
          primaryFile: shard1,
          allShardFiles: [shard1, shard2],
        },
        {
          id: 'Qwen2.5-VL-7B-Q8_0',
          family: 'qwen2',
          modelName: 'Qwen2.5-VL-7B',
          quantization: 'Q8_0',
          primaryFile: q8File,
          allShardFiles: [q8File],
        },
      ],
      mmprojFiles: [mmprojFile],
      mtpFiles: [mtpFile],
    },
  ];

  it('keeps all families collapsed by default when expandedGroupKeys is empty', () => {
    const rows = buildGroupNavRows(sampleGroups, new Set());
    expect(rows).toHaveLength(1);
    expect(rows[0]!.type).toBe('group-header');
    if (rows[0]!.type === 'group-header') {
      expect(rows[0]!.isExpanded).toBe(false);
      expect(rows[0]!.childCount).toBe(4);
    }
  });

  it('expands a family into navigable variant, mmproj, and mtp rows when its key is in expandedGroupKeys', () => {
    const key = getGroupKey(sampleGroups[0]!);
    const rows = buildGroupNavRows(sampleGroups, new Set([key]));
    expect(rows.map((r) => r.type)).toEqual([
      'group-header',
      'variant',
      'variant',
      'mmproj',
      'mtp',
    ]);
    if (rows[0]!.type === 'group-header') {
      expect(rows[0]!.isExpanded).toBe(true);
    }
  });

  it('builds targeted delete payloads for individual variants (including shards), mmproj, mtp, or entire group', () => {
    const key = getGroupKey(sampleGroups[0]!);
    const rows = buildGroupNavRows(sampleGroups, new Set([key]));

    // 1. Group header deletes all files in the group
    const groupTarget = buildDeleteTargetForGroupRow(rows[0]!);
    expect(groupTarget?.filePaths).toEqual([
      shard1.filePath,
      shard2.filePath,
      q8File.filePath,
      mmprojFile.filePath,
      mtpFile.filePath,
    ]);

    // 2. Multi-shard variant deletes only its shards
    const q4Target = buildDeleteTargetForGroupRow(rows[1]!);
    expect(q4Target?.filePaths).toEqual([shard1.filePath, shard2.filePath]);
    expect(q4Target?.label).toContain('Q4_K_M');
    expect(q4Target?.label).toContain('2 shards');

    // 3. Single-file variant deletes only that model file
    const q8Target = buildDeleteTargetForGroupRow(rows[2]!);
    expect(q8Target?.filePaths).toEqual([q8File.filePath]);
    expect(q8Target?.label).toContain('Q8_0');

    // 4. mmproj row deletes only the mmproj file
    const mmprojTarget = buildDeleteTargetForGroupRow(rows[3]!);
    expect(mmprojTarget?.filePaths).toEqual([mmprojFile.filePath]);

    // 5. mtp row deletes only the mtp file
    const mtpTarget = buildDeleteTargetForGroupRow(rows[4]!);
    expect(mtpTarget?.filePaths).toEqual([mtpFile.filePath]);
  });
});

describe('HotkeysHelpModal context-aware hotkey descriptions', () => {
  const allContexts: HelpContextId[] = [
    'models-list',
    'model-editor',
    'model-editor-custom',
    'model-profiles',
    'common-config',
    'common-config-custom',
    'scan-organize',
    'app-settings',
    'llama-serve',
  ];

  it('provides non-empty view-specific and global hotkeys (including ?) for every view context', () => {
    for (const ctx of allContexts) {
      const spec = getHotkeysHelpForContext(ctx);
      expect(spec.contextId).toBe(ctx);
      expect(spec.title.length).toBeGreaterThan(0);
      expect(spec.sections.length).toBeGreaterThanOrEqual(2);
      const allKeys = spec.sections.flatMap((s) => s.items.map((item) => item.key));
      expect(allKeys).toContain('?');
      for (const sec of spec.sections) {
        expect(sec.items.length).toBeGreaterThan(0);
        for (const item of sec.items) {
          expect(item.description.trim().length).toBeGreaterThan(0);
        }
      }
    }
  });

  it('reflects custom user-configured hotkeys in models-list and documents disable/info hotkeys in model-editor', () => {
    const customSpec = getHotkeysHelpForContext('models-list', {
      toggleExport: 'z',
      mixProfiles: 'k',
      testModel: 'u',
    });
    const listKeys = customSpec.sections[0]!.items.map((i) => i.key);
    expect(listKeys).toContain('z');
    expect(listKeys).toContain('k');
    expect(listKeys).toContain('u');

    const editorSpec = getHotkeysHelpForContext('model-editor');
    const editorKeys = editorSpec.sections[0]!.items.map((i) => i.key);
    expect(editorKeys).toContain('d');
    expect(editorKeys).toContain('i');
    expect(editorKeys).toContain('t');
  });
});
