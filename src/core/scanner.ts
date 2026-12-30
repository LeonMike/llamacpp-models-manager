import * as fs from 'node:fs/promises';
import * as path from 'node:path';
import {
  ModelGroup,
  QuantizedModelVariant,
  ScannedGgufFile,
  ScanResult,
} from '../types/index.js';
import { inspectGgufFile } from './gguf-parser.js';

/**
 * Recursively finds all `.gguf` and `.gguf_file` (external engram/PLE sidecar) files under `rootDir`.
 */
export async function findGgufFiles(rootDir: string): Promise<string[]> {
  const results: string[] = [];

  async function walk(currentDir: string): Promise<void> {
    let entries;
    try {
      entries = await fs.readdir(currentDir, { withFileTypes: true });
    } catch {
      return;
    }

    for (const entry of entries) {
      if (entry.name.startsWith('.')) {
        continue;
      }
      const fullPath = path.join(currentDir, entry.name);
      if (entry.isDirectory()) {
        await walk(fullPath);
      } else if (entry.isFile()) {
        const lower = entry.name.toLowerCase();
        if (lower.endsWith('.gguf') || lower.endsWith('.gguf_file')) {
          results.push(fullPath);
        }
      }
    }
  }

  await walk(path.resolve(rootDir));
  return results.sort();
}

/**
 * Normalizes a string for fuzzy model-name comparison (lowercase alphanumeric only).
 */
function normalizeKey(str: string): string {
  return str.toLowerCase().replace(/[^a-z0-9]/g, '');
}

/**
 * Tokenizes a model name into meaningful lowercase tokens for similarity scoring.
 */
function tokenizeName(str: string): string[] {
  return str
    .toLowerCase()
    .split(/[^a-z0-9.]+/)
    .filter(
      (t) =>
        t.length > 0 &&
        !['gguf', 'gguf_file', 'model', 'mmproj', 'mtp', 'draft', 'projector', 'engram', 'ple'].includes(t)
    );
}

/**
 * Computes a similarity score between an external engram/sidecar file (`.gguf_file`)
 * and a specific `QuantizedModelVariant` inside a `ModelGroup`.
 */
function scoreEngramVariantMatch(
  engram: ScannedGgufFile,
  variant: QuantizedModelVariant,
  group: ModelGroup
): number {
  let score = 0;

  const engramFileLower = engram.fileName.toLowerCase();

  // 1. Direct GGUF metadata reference match (highest confidence)
  const referencedByShard = variant.allShardFiles.some((sf) =>
    sf.metadata.referencedFiles?.some((ref) => ref.toLowerCase() === engramFileLower)
  );
  const referencesShard = Boolean(
    engram.metadata.referencedFiles?.some((ref) =>
      variant.allShardFiles.some((sf) => sf.fileName.toLowerCase() === ref.toLowerCase())
    )
  );
  if (referencedByShard || referencesShard) {
    score += 200;
  }

  // 2. Model name similarity
  const engramNorm = normalizeKey(engram.modelName);
  const groupNorm = normalizeKey(group.modelName);
  if (engramNorm.length > 0 && engramNorm === groupNorm) {
    score += 100;
  } else if (
    engramNorm.length > 2 &&
    (groupNorm.includes(engramNorm) || engramNorm.includes(groupNorm))
  ) {
    score += 60;
  }

  // Token overlap
  const engramTokens = tokenizeName(engram.modelName);
  const groupTokens = new Set(tokenizeName(group.modelName));
  let matchedTokens = 0;
  for (const t of engramTokens) {
    if (groupTokens.has(t)) {
      matchedTokens++;
    }
  }
  if (engramTokens.length > 0) {
    score += Math.round((matchedTokens / Math.max(engramTokens.length, groupTokens.size)) * 50);
  }

  // 3. Family match bonus
  if (engram.family !== 'other' && engram.family === group.family) {
    score += 15;
  }

  // 4. Directory proximity bonus (strong signal when downloaded into the same directory as the variant)
  const engramDir = path.dirname(engram.filePath);
  const inSameDir = variant.allShardFiles.some(
    (sf) => path.dirname(sf.filePath) === engramDir
  );
  if (inSameDir) {
    score += 65;
  } else if (
    variant.allShardFiles.some((sf) => path.dirname(path.dirname(sf.filePath)) === engramDir)
  ) {
    score += 20;
  }

  // 5. Quantization / filename prefix match bonus (disambiguates when a model has multiple quants)
  if (
    engram.quantization !== 'UNKNOWN' &&
    engram.quantization.toLowerCase() === variant.quantization.toLowerCase()
  ) {
    score += 25;
  }
  const primaryStem = (variant.primaryFile.shard?.baseFilename ?? variant.primaryFile.fileName)
    .replace(/\.gguf$/i, '')
    .toLowerCase();
  if (primaryStem.length > 3 && engramFileLower.startsWith(primaryStem)) {
    score += 30;
  }

  return score;
}

/**
 * Computes a similarity score between an auxiliary file (`mmproj` or `mtp`) and a `ModelGroup`.
 */
function scoreAuxMatch(aux: ScannedGgufFile, group: ModelGroup): number {
  let score = 0;

  const auxNorm = normalizeKey(aux.modelName);
  const groupNorm = normalizeKey(group.modelName);

  // Exact normalized modelName match is highest confidence
  if (auxNorm.length > 0 && auxNorm === groupNorm) {
    score += 100;
  } else if (auxNorm.length > 2 && (groupNorm.includes(auxNorm) || auxNorm.includes(groupNorm))) {
    score += 60;
  }

  // Token overlap
  const auxTokens = tokenizeName(aux.modelName);
  const groupTokens = new Set(tokenizeName(group.modelName));
  let matchedTokens = 0;
  for (const t of auxTokens) {
    if (groupTokens.has(t)) {
      matchedTokens++;
    }
  }
  if (auxTokens.length > 0) {
    score += Math.round((matchedTokens / Math.max(auxTokens.length, groupTokens.size)) * 50);
  }

  // Family match bonus
  if (aux.family !== 'other' && aux.family === group.family) {
    score += 15;
  }

  // Directory proximity bonus: if the aux file is in the same directory or parent directory of any variant
  const auxDir = path.dirname(aux.filePath);
  for (const variant of group.variants) {
    const varDir = path.dirname(variant.primaryFile.filePath);
    if (auxDir === varDir || auxDir === path.dirname(varDir)) {
      score += 35;
      break;
    }
  }

  return score;
}

/**
 * Scans a directory tree, inspects all `.gguf` files, groups main models by
 * `<family>/<modelName>/<quantization>`, and pairs `mmproj` and `mtp` files with their parent model group.
 */
export async function scanModelsDirectory(rootDir: string): Promise<ScanResult> {
  const resolvedRoot = path.resolve(rootDir);
  const filePaths = await findGgufFiles(resolvedRoot);
  const files: ScannedGgufFile[] = [];

  for (const fp of filePaths) {
    const inspected = await inspectGgufFile(fp);
    files.push(inspected);
  }

  // Pre-group multi-part shards by normalized `baseFilename` BEFORE grouping into ModelGroups.
  // In real `llama-gguf-split` files, Shard 1 (split.no=0) holds full `general.*` metadata while
  // Shards 2..N often carry minimal headers. Propagating Shard 1's identity guarantees sibling
  // shards always stay in the exact same ModelGroup, QuantizedModelVariant, and target folder.
  const shardSets = new Map<string, ScannedGgufFile[]>();
  for (const file of files) {
    if (file.shard) {
      const shardKey = file.shard.baseFilename.toLowerCase();
      const list = shardSets.get(shardKey) ?? [];
      list.push(file);
      shardSets.set(shardKey, list);
    }
  }

  for (const set of shardSets.values()) {
    if (set.length <= 1) continue;
    const sorted = [...set].sort((a, b) => {
      const idxA = a.shard?.index ?? Number.MAX_SAFE_INTEGER;
      const idxB = b.shard?.index ?? Number.MAX_SAFE_INTEGER;
      if (idxA !== idxB) return idxA - idxB;
      if (a.headerParsed !== b.headerParsed) return a.headerParsed ? -1 : 1;
      return a.fileName.localeCompare(b.fileName);
    });

    const authoritative =
      sorted.find((f) => f.shard?.index === 1 && f.headerParsed) ??
      sorted.find((f) => f.shard?.index === 1) ??
      sorted.find((f) => f.headerParsed) ??
      sorted[0]!;

    const effectiveFamily =
      authoritative.family !== 'other'
        ? authoritative.family
        : set.find((f) => f.family !== 'other')?.family ?? authoritative.family;
    const effectiveQuant =
      authoritative.quantization !== 'UNKNOWN'
        ? authoritative.quantization
        : set.find((f) => f.quantization !== 'UNKNOWN')?.quantization ??
          authoritative.quantization;
    const effectiveModelName = authoritative.modelName;
    const effectiveRole = authoritative.role;
    const effectiveIsMoe = set.some((f) => Boolean(f.isMoe));

    for (const sibling of set) {
      sibling.family = effectiveFamily;
      sibling.modelName = effectiveModelName;
      sibling.quantization = effectiveQuant;
      sibling.role = effectiveRole;
      if (effectiveRole === 'model') {
        sibling.isMoe = effectiveIsMoe;
      }
    }
  }

  const mainFiles = files.filter((f) => f.role === 'model');
  const auxFiles = files.filter((f) => f.role === 'mmproj' || f.role === 'mtp');
  const engramFiles = files.filter((f) => f.role === 'engram');

  // Group main model files by (family + normalized modelName)
  const groupMap = new Map<string, { family: string; modelName: string; files: ScannedGgufFile[] }>();

  for (const file of mainFiles) {
    const groupKey = `${file.family.toLowerCase()}::${normalizeKey(file.modelName)}`;
    const existing = groupMap.get(groupKey);
    if (existing) {
      existing.files.push(file);
    } else {
      groupMap.set(groupKey, {
        family: file.family,
        modelName: file.modelName,
        files: [file],
      });
    }
  }

  const groups: ModelGroup[] = [];
  const usedVariantIds = new Set<string>();

  for (const { family, modelName, files: groupFiles } of groupMap.values()) {
    // Sub-group by (quantization + shard baseFilename) so multi-part shards stay together
    // without accidentally merging two distinct files that happen to share a quantization label.
    const variantMap = new Map<string, { quantization: string; files: ScannedGgufFile[] }>();
    for (const f of groupFiles) {
      const q = f.quantization || 'UNKNOWN';
      const variantKey = f.shard
        ? `shard::${q}::${f.shard.baseFilename.toLowerCase()}`
        : `single::${q}::${f.fileName.toLowerCase()}`;
      const existing = variantMap.get(variantKey);
      if (existing) {
        existing.files.push(f);
      } else {
        variantMap.set(variantKey, { quantization: q, files: [f] });
      }
    }

    const variants: QuantizedModelVariant[] = [];
    for (const { quantization, files: qFiles } of variantMap.values()) {
      // Sort shards so shard 1 (`00001-of-XXXXX`) is first
      qFiles.sort((a, b) => {
        const idxA = a.shard?.index ?? 1;
        const idxB = b.shard?.index ?? 1;
        if (idxA !== idxB) return idxA - idxB;
        return a.fileName.localeCompare(b.fileName);
      });

      const primaryFile = qFiles[0]!;
      let baseId = `${modelName}-${quantization}`;
      let uniqueId = baseId;
      let counter = 2;
      while (usedVariantIds.has(uniqueId.toLowerCase())) {
        uniqueId = `${baseId}-${counter++}`;
      }
      usedVariantIds.add(uniqueId.toLowerCase());

      // Validate multi-part shard completeness, primary shard presence, duplicates, and co-location
      const expectedTotal = Math.max(
        1,
        ...qFiles.map((f) => f.shard?.total ?? 1)
      );
      const totalFileSize = qFiles.reduce((sum, f) => sum + f.fileSize, 0);
      const faultMessages: string[] = [];
      let shardsScattered = false;
      let shardDirectories: string[] | undefined;

      if (expectedTotal > 1) {
        const indexCounts = new Map<number, number>();
        for (const qf of qFiles) {
          const idx = qf.shard?.index ?? 1;
          indexCounts.set(idx, (indexCounts.get(idx) ?? 0) + 1);
        }

        const missing: number[] = [];
        for (let i = 1; i <= expectedTotal; i++) {
          if (!indexCounts.has(i)) {
            missing.push(i);
          }
        }
        const duplicates = Array.from(indexCounts.entries())
          .filter(([, count]) => count > 1)
          .map(([idx]) => idx)
          .sort((a, b) => a - b);

        if (!indexCounts.has(1)) {
          const padTotal = String(expectedTotal).padStart(5, '0');
          const msg = `Missing primary shard 1/${expectedTotal} (00001-of-${padTotal}) — llama.cpp requires shard 1 to load this model`;
          faultMessages.push(msg);
          for (const qf of qFiles) {
            if (!qf.isFaulty) {
              qf.isFaulty = true;
              qf.faultReason = 'missing-primary-shard';
              qf.faultMessage = msg;
            }
          }
        } else if (missing.length > 0) {
          const missingMsg = `Incomplete sharded model (${indexCounts.size}/${expectedTotal} shards, missing shard ${missing.join(', ')}) — re-download or delete`;
          faultMessages.push(missingMsg);
          for (const qf of qFiles) {
            if (!qf.isFaulty) {
              qf.isFaulty = true;
              qf.faultReason = 'missing-shards';
              qf.faultMessage = missingMsg;
            }
          }
        }

        if (duplicates.length > 0) {
          const dupMsg = `Duplicate shard files detected for shard ${duplicates.join(', ')} (${qFiles.length} files for ${expectedTotal}-shard model)`;
          faultMessages.push(dupMsg);
          for (const qf of qFiles) {
            if (!qf.isFaulty) {
              qf.isFaulty = true;
              qf.faultReason = 'duplicate-shards';
              qf.faultMessage = dupMsg;
            }
          }
        }

        const uniqueDirs = Array.from(new Set(qFiles.map((f) => path.dirname(f.filePath))));
        if (uniqueDirs.length > 1) {
          shardsScattered = true;
          shardDirectories = uniqueDirs;
          const scatteredMsg = `Shards are scattered across ${uniqueDirs.length} folders — run Organize to place all shards in the same folder`;
          faultMessages.push(scatteredMsg);
          for (const qf of qFiles) {
            if (!qf.isFaulty) {
              qf.isFaulty = true;
              qf.faultReason = 'scattered-shards';
              qf.faultMessage = scatteredMsg;
            }
          }
        }
      }

      for (const qf of qFiles) {
        if (qf.isFaulty && qf.faultMessage && !faultMessages.includes(qf.faultMessage)) {
          faultMessages.push(`${qf.fileName}: ${qf.faultMessage}`);
        }
      }

      variants.push({
        id: uniqueId,
        family,
        modelName,
        quantization,
        primaryFile,
        allShardFiles: qFiles,
        engramFiles: [],
        totalFileSize,
        shardsScattered,
        shardDirectories,
        isFaulty: faultMessages.length > 0,
        faultMessages,
      });
    }

    variants.sort((a, b) => {
      const qCmp = a.quantization.localeCompare(b.quantization);
      return qCmp !== 0 ? qCmp : a.id.localeCompare(b.id);
    });

    groups.push({
      family,
      modelName,
      variants,
      mmprojFiles: [],
      mtpFiles: [],
    });
  }

  // Sort groups deterministically by family then modelName
  groups.sort((a, b) => {
    const famCmp = a.family.localeCompare(b.family);
    return famCmp !== 0 ? famCmp : a.modelName.localeCompare(b.modelName);
  });

  // Pair auxiliary files (`mmproj` and `mtp`) to the best matching ModelGroup
  const orphanAuxFiles: ScannedGgufFile[] = [];

  for (const aux of auxFiles) {
    let bestGroup: ModelGroup | null = null;
    let bestScore = 0;

    for (const group of groups) {
      const score = scoreAuxMatch(aux, group);
      if (score > bestScore) {
        bestScore = score;
        bestGroup = group;
      }
    }

    // Require a minimum confidence score of 35 (e.g., same directory or matching name tokens)
    if (bestGroup && bestScore >= 35) {
      // Align aux file's family & modelName with its paired group so organizer moves it cleanly
      aux.family = bestGroup.family;
      aux.modelName = bestGroup.modelName;
      if (aux.role === 'mmproj') {
        bestGroup.mmprojFiles.push(aux);
      } else {
        bestGroup.mtpFiles.push(aux);
      }
    } else {
      orphanAuxFiles.push(aux);
    }
  }

  // Pair external engram / sidecar `.gguf_file` files to their exact `QuantizedModelVariant`
  // so organizer keeps `.gguf` and `.gguf_file` together in the exact same directory.
  for (const engram of engramFiles) {
    let bestMatch: { group: ModelGroup; variant: QuantizedModelVariant } | null = null;
    let bestScore = 0;

    for (const group of groups) {
      for (const variant of group.variants) {
        const score = scoreEngramVariantMatch(engram, variant, group);
        if (score > bestScore) {
          bestScore = score;
          bestMatch = { group, variant };
        }
      }
    }

    if (bestMatch && bestScore >= 45) {
      engram.family = bestMatch.group.family;
      engram.modelName = bestMatch.group.modelName;
      bestMatch.variant.engramFiles = bestMatch.variant.engramFiles ?? [];
      bestMatch.variant.engramFiles.push(engram);

      // Verify co-location: engram `.gguf_file` MUST reside in the same directory as the model `.gguf`
      const allVariantPaths = [
        ...bestMatch.variant.allShardFiles.map((f) => f.filePath),
        ...bestMatch.variant.engramFiles.map((f) => f.filePath),
      ];
      const uniqueDirs = Array.from(new Set(allVariantPaths.map((p) => path.dirname(p))));
      if (uniqueDirs.length > 1) {
        const scatteredMsg = `Engram file (${engram.fileName}) is in a different folder than ${bestMatch.variant.primaryFile.fileName} — run Organize to store .gguf and .gguf_file in the same directory`;
        bestMatch.variant.shardsScattered = true;
        bestMatch.variant.shardDirectories = uniqueDirs;
        bestMatch.variant.faultMessages = bestMatch.variant.faultMessages ?? [];
        if (!bestMatch.variant.faultMessages.includes(scatteredMsg)) {
          bestMatch.variant.faultMessages.push(scatteredMsg);
        }
        bestMatch.variant.isFaulty = true;
        if (!engram.isFaulty) {
          engram.isFaulty = true;
          engram.faultReason = 'scattered-engram';
          engram.faultMessage = scatteredMsg;
        }
      }
    } else {
      orphanAuxFiles.push(engram);
    }
  }

  for (const group of groups) {
    let faultyCount = 0;
    for (const v of group.variants) {
      for (const sf of v.allShardFiles) {
        if (sf.isFaulty) faultyCount++;
      }
      for (const ef of v.engramFiles ?? []) {
        if (ef.isFaulty) faultyCount++;
      }
    }
    for (const mm of group.mmprojFiles) {
      if (mm.isFaulty) faultyCount++;
    }
    for (const mtp of group.mtpFiles) {
      if (mtp.isFaulty) faultyCount++;
    }
    group.faultyFileCount = faultyCount;
    group.hasFaultyFiles = faultyCount > 0;
  }

  const faultyFiles = files.filter((f) => Boolean(f.isFaulty));

  return {
    rootDir: resolvedRoot,
    files,
    groups,
    orphanAuxFiles,
    faultyFiles,
  };
}

