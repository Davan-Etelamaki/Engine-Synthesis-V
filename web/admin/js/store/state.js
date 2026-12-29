// Unidirectional shared state store and narrow DOM locator adapters (UI-MOD-01).
// Views -> Actions -> dispatch() -> state -> subscribers -> Views.

export const IMG_STUDIO_PREPROCESSORS = [
    'none', 'canny', 'scribble', 'sketch', 'softedge', 'lineart', 'tile',
    'invert', 'threshold', 'mlsd', 'normal', 'depth', 'openpose', 'seg',
    'palette', 'patch_shuffle', 'xdog',
];

export const Actions = Object.freeze({
    PATCH: 'PATCH',
    SET_NVML: 'SET_NVML',
    SET_CUDA_VRAM: 'SET_CUDA_VRAM',
    SET_SM_INFO: 'SET_SM_INFO',
    SET_STATUS: 'SET_STATUS',
    SET_METRICS: 'SET_METRICS',
    SET_ACTIVE_TAB: 'SET_ACTIVE_TAB',
    SET_LAYOUT_MODE: 'SET_LAYOUT_MODE',
});

export const state = {
    activeTab: 'overview',
    layoutMode: 'auto',
    smCount: 0,
    smPhaseMode: 'unknown',
    imgStudioAgentApplyQueue: Promise.resolve(),
    statusClockTimer: 0,
    loadedVals: {},
    bootDefaultVals: {},
    loadedDescs: {},
    servedModelName: 'engine-synthesis',
    surfaceDown: false,
    activeKnobCat: 'All',
    currentProfileStages: false,
    activeDebugEndpoint: '/debug/traces/recent',
    lastTs: 0,
    lastMetrics: null,
    lastMetricsPrev: null,
    lastMetricsDt: 0,
    lastStatus: null,
    lastBench: null,
    timer: 0,
    POLL_MS: 2000,
    pollInFlight: false,
    lastOkAt: 0,
    downSince: 0,
    paused: false,
    lastIdle: false,
    downNote: 'never reachable',
    lastNvml: null,
    lastCudaVram: null,
    benchDvrHistory: [],
    activeConnectAgent: 'claude',
    connectRevealKey: false,
    chatHistory: [],
    pendingImages: [],
    pendingDocs: [],
    activeChatAbort: null,
    currentArtifactCode: '',
    currentArtifactLang: 'html',
    imgStudioNextShortLayerId: 0,
    imgStudioSelection: { active: false, coverage: 0, bbox: null, maskB64: '' },
    imgStudioAutoSelectionApplied: false,
    imgStudioPcTool: 'mask',
    imgStudioPcSelImg: null,
    imgStudioPcSelImgSrc: '',
    imgStudioPcCropRect: null,
    imgStudioPcPerspCorners: [[0, 0], [1, 0], [1, 1], [0, 1]],
    imgStudioPcLassoPts: [],
    imgStudioPcCloneSrc: null,
    imgStudioLoras: [],
    imgStudioCns: [],
    imgStudioCnUnits: [],
    imgStudioNextCnId: 1,
    imgStudioPreprocessorsList: IMG_STUDIO_PREPROCESSORS.slice(),
    imgStudioPreprocessorsMeta: {},
    imgStudioAssets: { models: [], loras: [], embeddings: [], controlnets: [], active_model: '', active_arch: '', resident_bytes: 0, budget_bytes: 0, free_disk_bytes: 0, dirs: {} },
    imgStudioAssetTab: 'model',
    imgStudioUploadAbort: null,
    imgStudioUploadCancelMeta: null,
    imgStudioDroppedFile: null,
    imgStudioCanvasMode: 'sketch',
    imgStudioTool: 'draw',
    imgStudioDrawing: false,
    imgStudioLastPt: null,
    imgStudioShapeStart: null,
    imgStudioMaskBuf: null,
    imgStudioMaskCtx: null,
    imgStudioUndoStack: [],
    imgStudioRedoStack: [],
    imgStudioSnapshots: new Map(),
    imgStudioUserEditedSinceAgent: false,
    imgStudioAgentApplyingAction: false,
    imgStudioMaskDirty: true,
    imgStudioMaskHasContentCache: false,
    imgStudioTokenSeq: 0,
    imgStudioCatalogSeq: 0,
    imgStudioAssistSeq: 0,
    imgStudioAiEditAbortController: null,
    imgStudioCanvasLoadSeq: 0,
    imgStudioManualEditRev: 0,
    imgStudioCanvasRev: 0,
    imgStudioCnThumbCache: { rev: -1, uri: '' },
    imgStudioActiveModal: null,
    imgStudioActiveModalClose: null,
    imgStudioInitialPresetDone: false,
    imgStudioGallery: [],
    imgStudioSelectedGalleryIdx: -1,
    imgStudioLastSeed: null,
    imgStudioSeedLocked: false,
    imgStudioAdjPickerOpenLayerId: '',
    imgStudioLastOutputUri: '',
    imgStudioLastOutputB64: '',
    imgStudioLastOutputMime: 'image/png',
    imgStudioLastParams: null,
    imgStudioGenerating: false,
    imgStudioGenerate: null,
    imgStudioGenStartMs: 0,
    imgStudioElapsedTimer: null,
    imgStudioLoadingResidency: false,
    imgStudioWorkflow: 'txt2img',
    imgStudioCanvasExpandedInTxt2Img: false,
    imgStudioCanvasZoom: 'fit',
    imgStudioUserEditedStrength: false,
    imgStudioUserEditedFeather: false,
    imgStudioUserEditedDims: false,
    imgStudioUserEditedSteps: false,
    imgStudioUserEditedCfg: false,
    imgStudioUserEditedSampler: false,
    imgStudioUserEditedScheduler: false,
    imgStudioUserEditedNegPrompt: false,
    imgStudioUserEditedClipSkip: false,
    imgStudioUserEditedGuidanceMode: false,
    imgStudioOutpaintApplied: false,
    imgStudioAutoMaskApplied: false,
    imgStudioMaskRawScratch: null,
    imgStudioMaskRingScratch: null,
    imgStudioMaskOverlayRaf: 0,
    imgStudioBeforeCompareActive: false,
    imgStudioSetCanvasMode: null,
    imgStudioLastGenError: false,
    imgStudioSourceAlphaMask: null,
    imgStudioSourceAlphaW: 0,
    imgStudioSourceAlphaH: 0,
    imgStudioMaskOpacity: 0.55,
    imgStudioAssistStatus: { configured: false, model: '', supports_vision: false },
    imgStudioAssistPrevPrompt: '',
    imgStudioAssistLastPlan: null,
    imgStudioBatchCancelled: false,
    imgStudioBatchLabel: '',
    imgStudioCompareMode: 'off',
    imgStudioCompareSplit: 50,
    imgStudioGridRunning: false,
    imgStudioGridCancel: false,
    imgStudioGridSelected: null,
    imgStudioPngInfo: null,
    imgStudioViewZoom: 1.0,
    imgStudioViewPanX: 0,
    imgStudioViewPanY: 0,
    imgStudioSpaceHeld: false,
    imgStudioPanning: false,
    imgStudioPanStart: null,
    imgStudioLayers: [],
    imgStudioActiveLayerId: '',
    imgStudioNextLayerId: 1,
    imgStudioLassoPts: [],
    imgStudioLassoHoverPt: null,
    imgStudioZones: [],
    imgStudioNextZoneId: 1,
    imgStudioZoneDrawing: false,
    imgStudioZoneStart: null,
    imgStudioGridCellsData: [],
    imgStudioGallerySearch: '',
    imgStudioGalleryFavOnly: false,
    imgStudioGalleryPersist: false,
    imgStudioRecipes: [],
    imgStudioTokenTimer: null,
    imgStudioAcMatches: [],
    imgStudioAcIndex: -1,
    imgStudioAcTarget: null,
    imgStudioAcRange: null,
    imgStudioBatchQueue: [],
    imgStudioBatchQueueRunning: false,
    imgStudioBatchQueueCancel: false,
    imgStudioPosePeople: [],
    imgStudioPoseActivePerson: 0,
    imgStudioPoseDragIdx: -1,
    imgStudioPoseTargetUnitId: null,
    imgStudioPoseW: 512,
    imgStudioPoseH: 512,
    imgStudioExtraRefs: [],
    imgStudioNextExtraRefId: 1,
    imgStudioAiEditChat: {
        active: false,
        round: 0,
        originalInstruction: '',
        originalPrompt: '',
        originalSourceUri: '',
        originalSourceManualRev: 0,
        latestOutputUri: '',
        composedPreviewUri: '',
        lastComposeMeta: null,
        iterations: [],
        namedRefs: [],
        workflowPlan: [],
        currentStepIndex: 0,
        pendingPlan: null,
        turns: [],
    },
    imgStudioAgentErrSeq: 0,
};

const listeners = new Set();

export function getState() {
    return state;
}

export function subscribe(listener) {
    if (typeof listener !== 'function') {
        return () => {};
    }
    listeners.add(listener);
    return () => {
        listeners.delete(listener);
    };
}

function notifySubscribers(action) {
    for (const fn of listeners) {
        try {
            fn(state, action);
        }
        catch (err) {
            if (typeof console !== 'undefined' && typeof console.error === 'function') {
                console.error('store subscriber error:', err);
            }
        }
    }
}

export function dispatch(actionOrType, payload) {
    const action = (typeof actionOrType === 'string')
        ? { type: actionOrType, payload }
        : (actionOrType || { type: Actions.PATCH, payload: null });
    const data = action.payload;
    switch (action.type) {
        case Actions.SET_NVML:
            state.lastNvml = data !== undefined ? data : null;
            break;
        case Actions.SET_CUDA_VRAM:
            state.lastCudaVram = data !== undefined ? data : null;
            break;
        case Actions.SET_SM_INFO:
            if (data && typeof data === 'object') {
                if (typeof data.smCount === 'number' && Number.isFinite(data.smCount) && data.smCount > 0) {
                    state.smCount = Math.floor(data.smCount);
                }
                if (typeof data.smPhaseMode === 'string' && data.smPhaseMode.length > 0) {
                    state.smPhaseMode = data.smPhaseMode;
                }
            }
            break;
        case Actions.SET_STATUS:
            state.lastStatus = data !== undefined ? data : null;
            break;
        case Actions.SET_METRICS:
            if (data && typeof data === 'object') {
                state.lastMetricsPrev = state.lastMetrics;
                state.lastMetrics = data.cur !== undefined ? data.cur : null;
                state.lastMetricsDt = typeof data.dt === 'number' ? data.dt : state.lastMetricsDt;
            }
            break;
        case Actions.SET_ACTIVE_TAB:
            if (typeof data === 'string' && data.length > 0) {
                state.activeTab = data;
            }
            break;
        case Actions.SET_LAYOUT_MODE:
            if (typeof data === 'string' && data.length > 0) {
                state.layoutMode = data;
            }
            break;
        case Actions.PATCH:
        default:
            if (data && typeof data === 'object') {
                Object.assign(state, data);
            }
            break;
    }
    notifySubscribers(action);
    return state;
}

export function setState(patch) {
    return dispatch(Actions.PATCH, patch);
}

// Narrow DOM locator adapters so views avoid scattered document queries where convenient.
export function byId(id) {
    return document.getElementById(id);
}

export function qs(selector, root) {
    return (root || document).querySelector(selector);
}

export function qsa(selector, root) {
    return Array.from((root || document).querySelectorAll(selector));
}
