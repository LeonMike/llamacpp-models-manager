import * as path from 'node:path';
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Box, Text, useApp, useInput } from 'ink';
import {
  AppTestSettings,
  CommonPresetConfig,
  ModelDeletionResult,
  ModelPresetSection,
  OrganizationExecutionController,
  OrganizationPlan,
  OrganizationProgressState,
  OrganizationResult,
  PresetConfigDocument,
  ScanResult,
  SectionTestStatus,
} from '../types/index.js';
import { scanModelsDirectory } from '../core/scanner.js';
import {
  applySkippedSourcePaths,
  createOrganizationController,
  createOrganizationPlan,
  deleteModelFiles,
  executeOrganizationPlan,
} from '../core/organizer.js';
import {
  ALL_CONFIGS_AVAILABLE_FILENAME,
  computeInitialDisabledSectionIds,
  createEmptyPresetDocument,
  loadAllConfigsAvailableFile,
  loadPresetFile,
  mergePresetWithAllConfigs,
  renameModelSectionInDocument,
  sanitizeDraftOptions,
  saveAllConfigsAvailableFile,
  savePresetFile,
  syncPresetWithScan,
} from '../core/preset-config.js';
import {
  DEFAULT_APP_TEST_SETTINGS,
  loadAppTestSettings,
  loadSectionTestStatuses,
  saveAppTestSettings,
  saveSectionTestStatuses,
} from '../core/model-tester.js';
import { ActiveTab, Header, HEADER_HEIGHT } from './components/Header.js';
import { ScanOrganizeView } from './components/ScanOrganizeView.js';
import { CommonConfigView } from './components/CommonConfigView.js';
import { ModelListView } from './components/ModelListView.js';
import { AppSettingsView } from './components/AppSettingsView.js';
import { ServerView } from './components/ServerView.js';
import {
  HelpContextId,
  HelpOverlayContext,
  HotkeysHelpModal,
} from './components/HotkeysHelpModal.js';
import {
  ORGANIZE_PROGRESS_BAR_HEIGHT,
  OrganizeProgressBar,
} from './components/OrganizeProgressBar.js';
import {
  appendBoundedLogLines,
  DEFAULT_MAX_SERVER_LOG_LINES,
  DEFAULT_SERVE_HOST,
  DEFAULT_SERVE_PORT,
  RunningLlamaServeController,
  ServerLogVerbosity,
  ServerStateSnapshot,
  startLlamaServeProcess,
} from '../core/server-runner.js';
import { useTerminalSize } from './hooks/useTerminalSize.js';

export interface AppProps {
  modelsDir: string;
  presetPath: string;
  initialTab?: ActiveTab;
}

export const App: React.FC<AppProps> = ({
  modelsDir,
  presetPath,
  initialTab = 'models-config',
}) => {
  const { exit } = useApp();
  const { columns, rows } = useTerminalSize();
  const [activeTab, setActiveTabState] = useState<ActiveTab>(initialTab);
  const [scanResult, setScanResult] = useState<ScanResult | null>(null);
  const [plan, setPlan] = useState<OrganizationPlan | null>(null);
  const [presetDoc, setPresetDoc] = useState<PresetConfigDocument>(createEmptyPresetDocument());
  const [exportedSectionIds, setExportedSectionIds] = useState<string[]>([]);
  const [testSettings, setTestSettings] = useState<AppTestSettings>(DEFAULT_APP_TEST_SETTINGS);
  const [testStatuses, setTestStatuses] = useState<Record<string, SectionTestStatus>>({});
  const [hasUnsavedChanges, setHasUnsavedChanges] = useState(false);
  const [isBusy, setIsBusy] = useState(true);
  const [isEditingText, setIsEditingText] = useState(false);
  const [isInSubScreen, setIsInSubScreen] = useState(false);
  const [isHelpModalOpen, setIsHelpModalOpen] = useState(false);
  const [subHelpContext, setSubHelpContext] = useState<HelpContextId | null>(null);
  const [statusMessage, setStatusMessage] = useState<string | null>('Scanning models directory...');

  // Background file-by-file organization progress & pause/cancel controller
  const [organizeProgress, setOrganizeProgress] = useState<OrganizationProgressState | null>(null);
  const [lastOrganizeResult, setLastOrganizeResult] = useState<OrganizationResult | null>(null);
  const organizeControllerRef = useRef<OrganizationExecutionController | null>(null);
  const presetDocRef = useRef<PresetConfigDocument>(presetDoc);
  presetDocRef.current = presetDoc;

  const isOrganizing =
    organizeProgress !== null &&
    (organizeProgress.status === 'running' ||
      organizeProgress.status === 'paused' ||
      organizeProgress.status === 'cleaning-dirs');

  // Background llama serve state (persists across tab switches during this session)
  const [serverState, setServerState] = useState<ServerStateSnapshot>({ status: 'stopped' });
  const [serverLogs, setServerLogs] = useState<string[]>([]);
  const [serverVerbosity, setServerVerbosity] = useState<ServerLogVerbosity>('minimal');
  const serverVerbosityRef = useRef<ServerLogVerbosity>('minimal');
  serverVerbosityRef.current = serverVerbosity;
  const serverControllerRef = useRef<RunningLlamaServeController | null>(null);

  useEffect(() => {
    return () => {
      serverControllerRef.current?.killImmediate();
      serverControllerRef.current = null;
    };
  }, []);

  const handleStartServer = useCallback(() => {
    if (
      serverState.status === 'running' ||
      serverState.status === 'starting' ||
      serverState.status === 'stopping'
    ) {
      return;
    }
    setServerLogs([]);
    const ctrl = startLlamaServeProcess({
      presetPath,
      serveCommand: testSettings.serveCommand ?? 'llama serve',
      serveHost: testSettings.serveHost ?? DEFAULT_SERVE_HOST,
      servePort: testSettings.servePort ?? DEFAULT_SERVE_PORT,
      verbosity: serverVerbosityRef.current,
      maxLogLines: DEFAULT_MAX_SERVER_LOG_LINES,
      onStateChange: (snapshot) => {
        setServerState(snapshot);
        if (snapshot.status === 'stopped' || snapshot.status === 'error') {
          serverControllerRef.current = null;
        }
      },
      onLogLine: (line) => {
        setServerLogs((prev) =>
          appendBoundedLogLines(
            prev,
            line,
            serverVerbosityRef.current,
            DEFAULT_MAX_SERVER_LOG_LINES
          )
        );
      },
    });
    serverControllerRef.current = ctrl;
    setStatusMessage(`Starting llama serve with ${presetPath}...`);
  }, [
    presetPath,
    serverState.status,
    testSettings.serveCommand,
    testSettings.serveHost,
    testSettings.servePort,
  ]);

  const handleStopServer = useCallback(async () => {
    const ctrl = serverControllerRef.current;
    if (!ctrl) return;
    setStatusMessage(`Stopping llama serve (PID: ${ctrl.pid ?? '?'})...`);
    await ctrl.stop();
    serverControllerRef.current = null;
    setStatusMessage('llama serve stopped.');
  }, []);

  const handleRestartServer = useCallback(async () => {
    const ctrl = serverControllerRef.current;
    if (ctrl) {
      setStatusMessage('Restarting llama serve...');
      await ctrl.stop();
      serverControllerRef.current = null;
    }
    setServerLogs([]);
    const nextCtrl = startLlamaServeProcess({
      presetPath,
      serveCommand: testSettings.serveCommand ?? 'llama serve',
      serveHost: testSettings.serveHost ?? DEFAULT_SERVE_HOST,
      servePort: testSettings.servePort ?? DEFAULT_SERVE_PORT,
      verbosity: serverVerbosityRef.current,
      maxLogLines: DEFAULT_MAX_SERVER_LOG_LINES,
      onStateChange: (snapshot) => {
        setServerState(snapshot);
        if (snapshot.status === 'stopped' || snapshot.status === 'error') {
          serverControllerRef.current = null;
        }
      },
      onLogLine: (line) => {
        setServerLogs((prev) =>
          appendBoundedLogLines(
            prev,
            line,
            serverVerbosityRef.current,
            DEFAULT_MAX_SERVER_LOG_LINES
          )
        );
      },
    });
    serverControllerRef.current = nextCtrl;
    setStatusMessage(`Restarted llama serve with ${presetPath}.`);
  }, [presetPath, testSettings.serveCommand, testSettings.serveHost, testSettings.servePort]);

  const setActiveTab = (nextTab: ActiveTab) => {
    setActiveTabState(nextTab);
    setIsInSubScreen(false);
    setSubHelpContext(null);
  };

  const refreshScanAndPreset = useCallback(
    async (preserveUnsavedDoc?: PresetConfigDocument) => {
      setIsBusy(true);
      setStatusMessage('Scanning GGUF headers and building organization plan...');
      try {
        const [scanned, allConfigsDoc, exportedDoc, loadedSettings, loadedStatuses] =
          await Promise.all([
            scanModelsDirectory(modelsDir),
            preserveUnsavedDoc
              ? Promise.resolve(createEmptyPresetDocument())
              : loadAllConfigsAvailableFile(modelsDir),
            preserveUnsavedDoc
              ? Promise.resolve(createEmptyPresetDocument())
              : loadPresetFile(presetPath),
            loadAppTestSettings(presetPath),
            loadSectionTestStatuses(presetPath),
          ]);
        const orgPlan = await createOrganizationPlan(scanned);
        const baseDoc = preserveUnsavedDoc
          ? preserveUnsavedDoc
          : mergePresetWithAllConfigs(allConfigsDoc, exportedDoc);
        const syncedDoc = syncPresetWithScan(scanned, baseDoc, { useOrganizedPaths: false });
        if (!preserveUnsavedDoc) {
          syncedDoc.disabledSectionIds = computeInitialDisabledSectionIds(
            syncedDoc,
            allConfigsDoc,
            exportedDoc
          );
          setExportedSectionIds(Object.keys(exportedDoc.models));
        }

        setScanResult(scanned);
        setPlan(orgPlan);
        setPresetDoc(syncedDoc);
        if (!preserveUnsavedDoc) {
          setTestSettings(loadedSettings);
          setTestStatuses(loadedStatuses);
        }
        setStatusMessage(
          `Found ${scanned.files.length} GGUF file(s) across ${scanned.groups.length} model group(s).`
        );
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setStatusMessage(`Error scanning directory: ${msg}`);
      } finally {
        setIsBusy(false);
      }
    },
    [modelsDir, presetPath]
  );

  useEffect(() => {
    void refreshScanAndPreset();
  }, [refreshScanAndPreset]);

  const handleSavePreset = useCallback(async () => {
    try {
      const disabledSet = new Set(presetDoc.disabledSectionIds ?? []);
      const allSectionIds = Object.keys(presetDoc.models);
      const nextExportedIds = allSectionIds.filter((id) => !disabledSet.has(id));
      const totalCount = allSectionIds.length;
      const exportedCount = nextExportedIds.length;

      await Promise.all([
        savePresetFile(presetPath, presetDoc, { excludeDisabled: true }),
        saveAllConfigsAvailableFile(modelsDir, presetDoc),
        saveAppTestSettings(presetPath, testSettings),
      ]);
      setExportedSectionIds(nextExportedIds);
      setHasUnsavedChanges(false);
      setStatusMessage(
        `Saved ${exportedCount}/${totalCount} active model(s) to ${presetPath} and all ${totalCount} configs to ${ALL_CONFIGS_AVAILABLE_FILENAME}`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setStatusMessage(`Failed to save preset: ${msg}`);
    }
  }, [modelsDir, presetPath, presetDoc, testSettings]);

  const handleStartOrganize = useCallback(
    (skippedSourcePaths?: ReadonlySet<string>) => {
      if (!plan || organizeControllerRef.current) {
        return;
      }
      const workingPlan =
        skippedSourcePaths && skippedSourcePaths.size > 0
          ? applySkippedSourcePaths(plan, skippedSourcePaths)
          : plan;
      const ctrl = createOrganizationController();
      organizeControllerRef.current = ctrl;
      setLastOrganizeResult(null);
      setPlan(workingPlan);
      setStatusMessage(
        'Organizing GGUF files in-place... ([p] Pause/Continue │ [c] Cancel)'
      );

      void executeOrganizationPlan(workingPlan, {
        controller: ctrl,
        interFileDelayMs: 25,
        onProgress: (prog) => {
          setOrganizeProgress({ ...prog });
        },
      })
        .then(async (result) => {
          organizeControllerRef.current = null;
          setOrganizeProgress(null);
          setLastOrganizeResult(result);

          const rescanned = await scanModelsDirectory(modelsDir);
          const newPlan = await createOrganizationPlan(rescanned);
          const synced = syncPresetWithScan(rescanned, presetDocRef.current, {
            useOrganizedPaths: false,
          });

          setScanResult(rescanned);
          setPlan(newPlan);
          setPresetDoc(synced);
          if (result.movedCount > 0) {
            setHasUnsavedChanges(true);
          }
          setStatusMessage(
            result.cancelled
              ? `Organization cancelled after moving ${result.movedCount} file(s).`
              : `Organized ${result.movedCount} file(s)${
                  result.skippedCount > 0 ? ` (${result.skippedCount} skipped)` : ''
                }. Press Ctrl+S to save updated paths to ${presetPath}.`
          );
        })
        .catch((err) => {
          organizeControllerRef.current = null;
          setOrganizeProgress(null);
          const msg = err instanceof Error ? err.message : String(err);
          setStatusMessage(`Organization error: ${msg}`);
        });
    },
    [plan, modelsDir, presetPath]
  );

  const handleDeleteModelFiles = useCallback(
    async (filePaths: string[], label: string): Promise<ModelDeletionResult> => {
      const deletedSet = new Set(filePaths.map((p) => path.resolve(p)));
      const res = await deleteModelFiles(modelsDir, filePaths);

      // Clean up any preset sections referencing deleted model/mmproj/model-draft files
      const currentDoc = presetDocRef.current;
      const nextModels: Record<string, ModelPresetSection> = {};
      const removedSectionIds: string[] = [];

      for (const [secId, sec] of Object.entries(currentDoc.models)) {
        if (sec.model && deletedSet.has(path.resolve(sec.model))) {
          removedSectionIds.push(secId);
          continue;
        }
        const copy: ModelPresetSection = { ...sec, custom: { ...sec.custom } };
        if (copy.mmproj && deletedSet.has(path.resolve(copy.mmproj))) {
          delete copy.mmproj;
        }
        if (copy['model-draft'] && deletedSet.has(path.resolve(copy['model-draft']))) {
          delete copy['model-draft'];
          sanitizeDraftOptions(copy);
        }
        nextModels[secId] = copy;
      }

      const nextDisabled = currentDoc.disabledSectionIds
        ? currentDoc.disabledSectionIds.filter((id) => !removedSectionIds.includes(id))
        : undefined;

      const cleanedDoc: PresetConfigDocument = {
        ...currentDoc,
        models: nextModels,
        disabledSectionIds: nextDisabled,
      };

      if (removedSectionIds.length > 0) {
        setTestStatuses((prev) => {
          const next = { ...prev };
          for (const id of removedSectionIds) {
            delete next[id];
          }
          void saveSectionTestStatuses(presetPath, next);
          return next;
        });
      }

      const rescanned = await scanModelsDirectory(modelsDir);
      const newPlan = await createOrganizationPlan(rescanned);
      const synced = syncPresetWithScan(rescanned, cleanedDoc, {
        useOrganizedPaths: false,
      });

      setScanResult(rescanned);
      setPlan(newPlan);
      setPresetDoc(synced);
      if (res.deletedCount > 0) {
        setHasUnsavedChanges(true);
      }
      setStatusMessage(
        `Deleted ${label}: ${res.deletedCount} file(s) removed (${res.removedDirsCount} empty folder(s) cleaned).`
      );
      return res;
    },
    [modelsDir, presetPath]
  );

  useInput((input, key) => {
    // Allow Ctrl+S from anywhere to save the preset file and app settings
    if (key.ctrl && input === 's') {
      void handleSavePreset();
      return;
    }

    // When a text input is active, it grabs the keyboard so organizing cannot be paused/cancelled by accident
    if (isEditingText) {
      return;
    }

    // While Hotkeys Help modal is open, let HotkeysHelpModal handle all navigation & close keys
    if (isHelpModalOpen) {
      return;
    }

    // Global `?` hotkey opens the context-sensitive Hotkeys Help modal for the current view
    if (input === '?' && !key.ctrl && !key.meta && !isBusy) {
      setIsHelpModalOpen(true);
      return;
    }

    // Note: key.escape NEVER stops or affects the organization process
    if (isOrganizing && organizeControllerRef.current && !key.ctrl && !key.meta) {
      if (input === 'p' || input === 'P') {
        organizeControllerRef.current.togglePause();
        const nowPaused = organizeControllerRef.current.isPaused;
        setOrganizeProgress((prev) =>
          prev ? { ...prev, status: nowPaused ? 'paused' : 'running' } : prev
        );
        setStatusMessage(
          nowPaused
            ? 'Organization paused between files. Press [p] to continue or [c] to cancel.'
            : 'Resumed organizing GGUF files...'
        );
        return;
      }
      if (input === 'c' || input === 'C') {
        organizeControllerRef.current.cancel();
        setStatusMessage('Cancelling organization after current file completes...');
        return;
      }
    }

    // Only exit the application on 'q' when at the top-level menu (not inside a sub-screen)
    if (input === 'q') {
      if (!isInSubScreen) {
        exit();
      }
      return;
    }

    if (key.tab) {
      const order: ActiveTab[] = [
        'models-config',
        'common-config',
        'scan-organize',
        'app-settings',
        'llama-serve',
      ];
      const step = key.shift ? -1 : 1;
      const nextIdx = (order.indexOf(activeTab) + step + order.length) % order.length;
      setActiveTab(order[nextIdx]);
      return;
    }

    if (!isInSubScreen) {
      if (input === '1') {
        setActiveTab('models-config');
      } else if (input === '2') {
        setActiveTab('common-config');
      } else if (input === '3') {
        setActiveTab('scan-organize');
      } else if (input === '4') {
        setActiveTab('app-settings');
      } else if (input === '5') {
        setActiveTab('llama-serve');
      }
    }
  });

  const handleUpdateCommon = (updatedCommon: CommonPresetConfig) => {
    setPresetDoc((prev) => ({
      ...prev,
      common: updatedCommon,
    }));
    setHasUnsavedChanges(true);
  };

  const handleUpdateModel = (sectionId: string, updatedSection: ModelPresetSection) => {
    const sanitizedId = updatedSection.sectionId.replace(/[\[\]]/g, '').trim();
    if (sanitizedId !== sectionId) {
      if (!sanitizedId) {
        setStatusMessage('Cannot rename: model/configuration name cannot be empty.');
        return;
      }
      if (sanitizedId in presetDoc.models) {
        setStatusMessage(
          `Cannot rename [${sectionId}] to [${sanitizedId}]: name already exists.`
        );
        return;
      }
      setPresetDoc((prev) => renameModelSectionInDocument(prev, sectionId, updatedSection).doc);
      setTestStatuses((prev) => {
        if (!(sectionId in prev)) return prev;
        const next = { ...prev };
        next[sanitizedId] = next[sectionId]!;
        delete next[sectionId];
        void saveSectionTestStatuses(presetPath, next);
        return next;
      });
      setHasUnsavedChanges(true);
      setStatusMessage(`Renamed [${sectionId}] → [${sanitizedId}].`);
      return;
    }

    setPresetDoc((prev) => ({
      ...prev,
      models: {
        ...prev.models,
        [sectionId]: updatedSection,
      },
    }));
    setHasUnsavedChanges(true);
  };

  const handleToggleSectionEnabled = (sectionId: string) => {
    setPresetDoc((prev) => {
      const disabledSet = new Set(prev.disabledSectionIds ?? []);
      if (disabledSet.has(sectionId)) {
        disabledSet.delete(sectionId);
      } else {
        disabledSet.add(sectionId);
      }
      return {
        ...prev,
        disabledSectionIds: Array.from(disabledSet),
      };
    });
    setHasUnsavedChanges(true);
  };

  const handleToggleModelEnabled = (sectionIds: string[], targetState?: boolean) => {
    if (sectionIds.length === 0) return;
    setPresetDoc((prev) => {
      const disabledSet = new Set(prev.disabledSectionIds ?? []);
      // If targetState is provided: true = enable all (remove from disabledSet), false = disable all (add to disabledSet)
      // Otherwise toggle: if any is enabled, disable all; if all are disabled, enable all
      const allDisabled = sectionIds.every((id) => disabledSet.has(id));
      const shouldEnable = targetState !== undefined ? targetState : allDisabled;

      for (const id of sectionIds) {
        if (shouldEnable) {
          disabledSet.delete(id);
        } else {
          disabledSet.add(id);
        }
      }
      return {
        ...prev,
        disabledSectionIds: Array.from(disabledSet),
      };
    });
    setHasUnsavedChanges(true);
  };

  const handleDeleteModel = (sectionId: string) => {
    setPresetDoc((prev) => {
      const nextModels = { ...prev.models };
      delete nextModels[sectionId];
      return {
        ...prev,
        models: nextModels,
      };
    });
    setTestStatuses((prev) => {
      if (!(sectionId in prev)) return prev;
      const next = { ...prev };
      delete next[sectionId];
      return next;
    });
    setHasUnsavedChanges(true);
  };

  const handleUpdateTestStatus = useCallback(
    (
      sectionId: string,
      statusOrUpdater:
        | SectionTestStatus
        | ((prevStatus: SectionTestStatus | undefined) => SectionTestStatus)
    ) => {
      setTestStatuses((prev) => {
        const nextEntry =
          typeof statusOrUpdater === 'function'
            ? statusOrUpdater(prev[sectionId])
            : statusOrUpdater;
        const next = {
          ...prev,
          [sectionId]: nextEntry,
        };
        if (nextEntry.status === 'passed' || nextEntry.status === 'failed') {
          void saveSectionTestStatuses(presetPath, next);
        }
        return next;
      });
    },
    [presetPath]
  );

  const handleUpdateTestSettings = (updatedSettings: AppTestSettings) => {
    setTestSettings(updatedSettings);
    void saveAppTestSettings(presetPath, updatedSettings);
    setStatusMessage(
      `Updated test runner settings (Command: "${updatedSettings.testCommand}", Prompt: "${updatedSettings.defaultPrompt}")`
    );
  };

  // Reserve 1 row safety margin at bottom so terminal doesn't auto-scroll the fixed top Header off-screen
  const viewportRows = Math.max(12, rows - 1);
  const contentHeight = Math.max(6, viewportRows - HEADER_HEIGHT);
  const showExternalBottomProgressBar =
    isOrganizing && activeTab !== 'scan-organize' && organizeProgress !== null;
  const activeViewHeight = showExternalBottomProgressBar
    ? Math.max(6, contentHeight - ORGANIZE_PROGRESS_BAR_HEIGHT)
    : contentHeight;

  const disabledIds = presetDoc.disabledSectionIds ?? [];
  const totalModelCount = Object.keys(presetDoc.models).length;
  const enabledModelCount = Math.max(0, totalModelCount - disabledIds.length);

  const tabHelpContext: HelpContextId =
    activeTab === 'models-config'
      ? 'models-list'
      : activeTab === 'common-config'
      ? 'common-config'
      : activeTab === 'scan-organize'
      ? 'scan-organize'
      : activeTab === 'app-settings'
      ? 'app-settings'
      : 'llama-serve';
  const activeHelpContext: HelpContextId = subHelpContext ?? tabHelpContext;

  return (
    <HelpOverlayContext.Provider
      value={{
        isHelpOpen: isHelpModalOpen,
        setSubHelpContext,
      }}
    >
      <Box
        flexDirection="column"
        width={columns}
        height={viewportRows}
        overflowY="hidden"
        overflowX="hidden"
      >
        <Header
          activeTab={activeTab}
          modelsDir={modelsDir}
          presetPath={presetPath}
          modelCount={enabledModelCount}
          totalModelCount={totalModelCount}
          hasUnsavedChanges={hasUnsavedChanges}
          isServerRunning={serverState.status === 'running' || serverState.status === 'starting'}
          statusMessage={statusMessage}
          columns={columns}
        />

        {isBusy || !scanResult || !plan ? (
          <Box padding={1} width={columns} height={contentHeight}>
            <Text color="yellow" wrap="truncate-end">
              ⏳ Working... {statusMessage}
            </Text>
          </Box>
        ) : (
          <Box
            flexDirection="column"
            width={columns}
            height={contentHeight}
            overflowY="hidden"
            overflowX="hidden"
          >
            {isHelpModalOpen && (
              <HotkeysHelpModal
                contextId={activeHelpContext}
                customListHotkeys={testSettings.hotkeys}
                contentHeight={activeViewHeight}
                columns={columns}
                onClose={() => setIsHelpModalOpen(false)}
              />
            )}

            <Box
              display={isHelpModalOpen ? 'none' : 'flex'}
              width={columns}
              height={activeViewHeight}
              overflowY="hidden"
              overflowX="hidden"
            >
            {activeTab === 'scan-organize' && (
              <ScanOrganizeView
                scanResult={scanResult}
                plan={plan}
                isBusy={isBusy}
                confirmBeforeDelete={testSettings.confirmBeforeDelete ?? true}
                organizeProgress={organizeProgress}
                lastResult={lastOrganizeResult}
                onClearLastResult={() => setLastOrganizeResult(null)}
                onRescan={() => refreshScanAndPreset(presetDoc)}
                onStartOrganize={handleStartOrganize}
                onDeleteModelFiles={handleDeleteModelFiles}
                onSubScreenChange={setIsInSubScreen}
                contentHeight={activeViewHeight}
                columns={columns}
              />
            )}

            {activeTab === 'common-config' && (
              <CommonConfigView
                common={presetDoc.common}
                onChange={handleUpdateCommon}
                onEditingTextChange={setIsEditingText}
                onSubScreenChange={setIsInSubScreen}
                contentHeight={activeViewHeight}
                columns={columns}
              />
            )}

            {activeTab === 'models-config' && (
              <ModelListView
                scanResult={scanResult}
                common={presetDoc.common}
                models={presetDoc.models}
                disabledSectionIds={presetDoc.disabledSectionIds ?? []}
                exportedSectionIds={exportedSectionIds}
                testSettings={testSettings}
                onUpdateTestSettings={handleUpdateTestSettings}
                testStatuses={testStatuses}
                onUpdateTestStatus={handleUpdateTestStatus}
                onToggleSectionEnabled={handleToggleSectionEnabled}
                onToggleModelEnabled={handleToggleModelEnabled}
                onUpdateModel={handleUpdateModel}
                onDeleteModel={handleDeleteModel}
                onEditingTextChange={setIsEditingText}
                onSubScreenChange={setIsInSubScreen}
                contentHeight={activeViewHeight}
                columns={columns}
              />
            )}

            {activeTab === 'app-settings' && (
              <AppSettingsView
                settings={testSettings}
                onChange={handleUpdateTestSettings}
                onEditingTextChange={setIsEditingText}
                contentHeight={activeViewHeight}
                columns={columns}
              />
            )}

            {activeTab === 'llama-serve' && (
              <ServerView
                presetPath={presetPath}
                serveCommand={testSettings.serveCommand ?? 'llama serve'}
                serveHost={testSettings.serveHost ?? DEFAULT_SERVE_HOST}
                servePort={testSettings.servePort ?? DEFAULT_SERVE_PORT}
                hasUnsavedChanges={hasUnsavedChanges}
                serverState={serverState}
                logLines={serverLogs}
                verbosity={serverVerbosity}
                onStart={handleStartServer}
                onStop={() => void handleStopServer()}
                onRestart={() => void handleRestartServer()}
                onToggleVerbosity={() =>
                  setServerVerbosity((prev) => (prev === 'minimal' ? 'all' : 'minimal'))
                }
                onClearLogs={() => setServerLogs([])}
                contentHeight={activeViewHeight}
                columns={columns}
              />
            )}
          </Box>

            {showExternalBottomProgressBar && organizeProgress && (
              <Box paddingX={1} width={columns} flexShrink={0}>
                <OrganizeProgressBar progress={organizeProgress} columns={columns} />
              </Box>
            )}
          </Box>
        )}
      </Box>
    </HelpOverlayContext.Provider>
  );
};
