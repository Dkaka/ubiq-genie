import { ApplicationController } from '../../components/application';
import { MediaReceiver } from '../../components/media_receiver';
import { MessageReader } from '../../components/message_reader';
import { NetworkId } from '@ucl-vr/ubiq';
import { spawn, type ChildProcessWithoutNullStreams } from 'child_process';
import path from 'path';
import { fileURLToPath } from 'url';
import crypto from 'crypto';
import nconf from 'nconf';

interface VideoFrame {
    width: number;
    height: number;
    data: Uint8Array;
    frame?: VideoFrame;
}

interface StoredFrame {
    width: number;
    height: number;
    data: Buffer;
    receivedAtMs: number;
}

interface NormalizedPoint {
    x: number;
    y: number;
}

interface PolygonResult {
    label?: string;
    confidence?: number;
    points: NormalizedPoint[];
}

interface Sam2InputMessage {
    type?: string;
    action?: string;
    key?: string;
    data?: string;
    x?: number;
    y?: number;
    label?: number;
}

interface PythonResponse {
    requestId?: string;
    peerId?: string;
    source?: string;
    trackId?: string;
    polygons?: unknown[];
    polygon?: unknown[];
    label?: string;
    confidence?: number;
    [key: string]: unknown;
}

interface PipelineConfig {
    name: string;
    source: string;
    trackId: string;
    mode: string;
    pythonCommand: string;
    scriptPath?: string;
    maxDispatchFps: number;
    preview: boolean;
}

interface PreviewState {
    process: ChildProcessWithoutNullStreams;
    width: number;
    height: number;
    ready: boolean;
    frameCount: number;
    dropCount: number;
    backpressureCount: number;
}

interface InFlightRequest {
    requestId: string;
    peerId: string;
    source: string;
    trackId: string;
    timestampMs: number;
}

interface PipelineState {
    config: PipelineConfig;
    latestByPeer: Map<string, StoredFrame>;
    pendingByPeer: Set<string>;
    process?: ChildProcessWithoutNullStreams;
    stdoutBuffer: string;
    inFlight?: InFlightRequest;
    preview?: PreviewState;
    lastDispatchAtMs: number;
    receivedFrames: number;
    processedFrames: number;
    droppedFrames: number;
}

const DEFAULT_RESULT_NETWORK_ID = 101;

class Sam2Bridge extends ApplicationController {
    components: {
        mediaReceiver?: MediaReceiver;
        sam2InputReader?: MessageReader;
        sam2LegacyInputReader?: MessageReader;
    } = {};

    private pipelines: PipelineState[] = [];
    private shuttingDown = false;
    private statsStartedAtMs = Date.now();
    private lastStatsAtMs = Date.now();

    private get resultNetworkId(): number {
        return Number(nconf.get('resultNetworkId') ?? nconf.get('sam2:networkId') ?? DEFAULT_RESULT_NETWORK_ID);
    }

    private get inputNetworkId(): number {
        return Number(nconf.get('inputNetworkId') ?? nconf.get('sam2:inputNetworkId') ?? this.resultNetworkId);
    }

    start(): void {
        this.registerComponents();
        this.log(`Components registered: ${Object.keys(this.components).join(', ')}`);

        this.definePipeline();
        this.log('Pipeline defined');

        this.joinRoom();
    }

    registerComponents(): void {
        this.components.mediaReceiver = new MediaReceiver(this.scene);
        this.components.sam2InputReader = new MessageReader(this.scene, this.inputNetworkId);
        if (this.inputNetworkId !== this.resultNetworkId) {
            this.components.sam2LegacyInputReader = new MessageReader(this.scene, this.resultNetworkId);
        }
    }

    definePipeline(): void {
        this.pipelines = [
            this.createPipeline(this.readPipelineConfig('sam2', 'sam2', 'ar_video')),
            this.createPipeline(this.readPipelineConfig('virtualProgram', 'virtual', 'virtual_video')),
        ];

        for (const pipeline of this.pipelines) {
            if (pipeline.config.mode === 'python') {
                this.startPython(pipeline);
            } else if (pipeline.config.mode === 'dummy') {
                this.log(`${pipeline.config.name} is running in dummy mode.`, 'warning');
            } else {
                this.log(`${pipeline.config.name} is disabled.`, 'warning');
            }
        }

        this.components.mediaReceiver?.on(
            'video',
            (trackId: string, uuid: string, rawFrame: any) => {
                const frame: VideoFrame = rawFrame?.frame ?? rawFrame;
                if (!frame || !frame.width || !frame.height || !frame.data) {
                    return;
                }

                const pipeline = this.pipelines.find((candidate) => candidate.config.trackId === trackId);
                if (!pipeline || pipeline.config.mode === 'disabled') {
                    return;
                }

                pipeline.receivedFrames++;
                const storedFrame = this.copyFrame(frame);
                pipeline.latestByPeer.set(uuid, storedFrame);
                this.writePreviewFrame(pipeline, uuid, storedFrame);
                this.tryDispatch(pipeline, uuid);
                this.logStats();
            },
        );

        this.components.mediaReceiver?.peerConnectionManager.addListener(
            'OnPeerConnectionRemoved',
            (component: any) => {
                if (component?.uuid) {
                    for (const pipeline of this.pipelines) {
                        pipeline.latestByPeer.delete(component.uuid);
                        pipeline.pendingByPeer.delete(component.uuid);
                    }
                    this.log(`Peer removed ${component.uuid}; cleared pending bridge frames.`);
                }
            },
        );

        this.components.sam2InputReader?.on('data', (msg: { message: Buffer }) => {
            this.log(`SAM2 input reader received ${msg.message?.byteLength ?? 0} byte(s) on NetworkId ${this.inputNetworkId}.`);
            this.handleSam2Input(msg);
        });

        this.components.sam2LegacyInputReader?.on('data', (msg: { message: Buffer }) => {
            this.log(`SAM2 legacy input reader received ${msg.message?.byteLength ?? 0} byte(s) on NetworkId ${this.resultNetworkId}.`);
            this.handleSam2Input(msg);
        });

        this.scene.on('OnMessage', (msg: { networkId?: { a: number; b: number }; message?: Buffer }) => {
            if (msg.networkId?.a !== 0) {
                return;
            }

            if (msg.networkId.b === this.inputNetworkId) {
                this.log(`SAM2 raw input message observed on NetworkId ${this.inputNetworkId}.`);
            } else if (msg.networkId.b === this.resultNetworkId) {
                this.log(`SAM2 raw legacy/result message observed on NetworkId ${this.resultNetworkId}.`);
            }
        });

        this.log(`SAM2 input listener registered on NetworkId ${this.inputNetworkId}.`);
        if (this.inputNetworkId !== this.resultNetworkId) {
            this.log(`SAM2 legacy input fallback registered on NetworkId ${this.resultNetworkId}.`);
        }

        const shutdown = () => {
            if (this.shuttingDown) {
                return;
            }
            this.shuttingDown = true;
            this.log('Shutting down SAM2 bridge.');
            for (const pipeline of this.pipelines) {
                pipeline.process?.kill();
                pipeline.preview?.process.kill();
            }
            process.exit(0);
        };

        process.on('SIGINT', shutdown);
        process.on('SIGTERM', shutdown);
    }

    private handleSam2Input(msg: { message: Buffer }): void {
        let input: Sam2InputMessage;
        try {
            const raw = JSON.parse(msg.message.toString());
            input = typeof raw.data === 'string' && raw.data.startsWith('{')
                ? JSON.parse(raw.data)
                : raw;
        } catch (err) {
            this.log(`Ignoring invalid SAM2 input message: ${err}`, 'warning');
            return;
        }

        const pipeline = this.pipelines.find((candidate) => candidate.config.source === 'sam2');
        if (!pipeline?.process?.stdin.writable) {
            this.log('SAM2 input received but Python stdin is not writable.', 'warning');
            return;
        }

        const control = {
            type: 'input',
            action: input.action ?? input.type ?? input.data,
            key: input.key,
            data: input.data,
            x: input.x,
            y: input.y,
            label: input.label,
            timestampMs: Date.now(),
        };

        pipeline.process.stdin.write(JSON.stringify(control) + '\n');
        this.log(`Forwarded SAM2 input action=${control.action ?? 'unknown'} key=${control.key ?? ''}`);
    }

    private readPipelineConfig(configKey: string, defaultSource: string, defaultTrackId: string): PipelineConfig {
        const prefix = `${configKey}:`;
        const mode = nconf.get(`${prefix}mode`) ?? 'python';
        const trackId = nconf.get(`${prefix}trackId`) ?? nconf.get(`tracks:${defaultSource}`) ?? defaultTrackId;
        const maxDispatchFps = Number(nconf.get(`${prefix}maxDispatchFps`) ?? 10);

        return {
            name: configKey,
            source: nconf.get(`${prefix}source`) ?? defaultSource,
            trackId,
            mode,
            pythonCommand: nconf.get(`${prefix}pythonCommand`) ?? 'python3',
            scriptPath: nconf.get(`${prefix}scriptPath`),
            maxDispatchFps: Number.isFinite(maxDispatchFps) && maxDispatchFps > 0 ? maxDispatchFps : 10,
            preview: nconf.get(`${prefix}preview`) === true,
        };
    }

    private createPipeline(config: PipelineConfig): PipelineState {
        return {
            config,
            latestByPeer: new Map<string, StoredFrame>(),
            pendingByPeer: new Set<string>(),
            stdoutBuffer: '',
            lastDispatchAtMs: 0,
            receivedFrames: 0,
            processedFrames: 0,
            droppedFrames: 0,
        };
    }

    private writePreviewFrame(pipeline: PipelineState, peerId: string, frame: StoredFrame): void {
        if (!pipeline.config.preview) {
            return;
        }

        if (!pipeline.preview ||
            pipeline.preview.width !== frame.width ||
            pipeline.preview.height !== frame.height) {
            this.closePreview(pipeline);
            pipeline.preview = this.startPreview(pipeline, peerId, frame.width, frame.height);
        }

        const preview = pipeline.preview;
        if (!preview?.process.stdin.writable) {
            return;
        }

        if (!preview.ready) {
            preview.dropCount++;
            return;
        }

        preview.ready = preview.process.stdin.write(frame.data);
        preview.frameCount++;
        if (!preview.ready) {
            preview.backpressureCount++;
            preview.process.stdin.once('drain', () => {
                preview.ready = true;
            });
        }
    }

    private startPreview(
        pipeline: PipelineState,
        peerId: string,
        width: number,
        height: number,
    ): PreviewState | undefined {
        this.log(`Opening ffplay preview for ${pipeline.config.source}/${pipeline.config.trackId} from ${peerId.slice(0, 8)} (${width}x${height})`);

        const process = spawn('ffplay', [
            '-loglevel', 'warning',
            '-probesize', '32',
            '-analyzeduration', '0',
            '-fflags', 'nobuffer',
            '-avioflags', 'direct',
            '-flags', 'low_delay',
            '-framedrop',
            '-sync', 'ext',
            '-f', 'rawvideo',
            '-pixel_format', 'yuv420p',
            '-video_size', `${width}x${height}`,
            '-framerate', '30',
            '-i', 'pipe:0',
            '-window_title', `SAM2 Bridge ${pipeline.config.trackId} ${peerId.slice(0, 8)}`,
        ], {
            stdio: ['pipe', 'ignore', 'pipe'],
        });

        process.stderr.on('data', (data: Buffer) => {
            const msg = data.toString().trim();
            if (msg.length > 0) {
                this.log(`ffplay ${pipeline.config.trackId}: ${msg}`, 'warning');
            }
        });
        process.on('error', (err) => {
            this.log(`Unable to start ffplay for ${pipeline.config.trackId}: ${err}`, 'warning');
            pipeline.preview = undefined;
        });
        process.on('close', (code) => {
            if (code !== 0 && code !== null) {
                this.log(`ffplay exited with code ${code} for ${pipeline.config.trackId}`, 'warning');
            }
            pipeline.preview = undefined;
        });

        return {
            process,
            width,
            height,
            ready: true,
            frameCount: 0,
            dropCount: 0,
            backpressureCount: 0,
        };
    }

    private closePreview(pipeline: PipelineState): void {
        if (!pipeline.preview) {
            return;
        }

        try {
            pipeline.preview.process.stdin.end();
        } catch {
            // Preview may already be closed.
        }
        pipeline.preview = undefined;
    }

    private copyFrame(frame: VideoFrame): StoredFrame {
        return {
            width: frame.width,
            height: frame.height,
            data: Buffer.from(frame.data.buffer, frame.data.byteOffset, frame.data.byteLength),
            receivedAtMs: Date.now(),
        };
    }

    private tryDispatch(pipeline: PipelineState, peerId: string): void {
        const frame = pipeline.latestByPeer.get(peerId);
        if (!frame) {
            return;
        }

        if (pipeline.inFlight || pipeline.pendingByPeer.has(peerId)) {
            pipeline.droppedFrames++;
            return;
        }

        const now = Date.now();
        const minIntervalMs = 1000 / pipeline.config.maxDispatchFps;
        if (now - pipeline.lastDispatchAtMs < minIntervalMs) {
            pipeline.droppedFrames++;
            return;
        }

        pipeline.lastDispatchAtMs = now;
        pipeline.pendingByPeer.add(peerId);

        const requestId = crypto.randomUUID();
        const request = {
            type: 'frame',
            requestId,
            peerId,
            source: pipeline.config.source,
            trackId: pipeline.config.trackId,
            timestampMs: now,
            format: 'i420',
            width: frame.width,
            height: frame.height,
            byteLength: frame.data.byteLength,
            receivedAtMs: frame.receivedAtMs,
        };

        if (pipeline.config.mode === 'dummy') {
            this.publishResult({
                requestId,
                peerId,
                source: pipeline.config.source,
                trackId: pipeline.config.trackId,
                timestampMs: now,
                polygons: [{
                    label: `${pipeline.config.source}_dummy`,
                    confidence: 1,
                    points: this.dummyPolygon(),
                }],
            });
            pipeline.pendingByPeer.delete(peerId);
            pipeline.processedFrames++;
            this.tryDispatch(pipeline, peerId);
            return;
        }

        if (!pipeline.process?.stdin.writable) {
            pipeline.pendingByPeer.delete(peerId);
            pipeline.droppedFrames++;
            this.log(`${pipeline.config.name} stdin is not writable; dropping frame.`, 'warning');
            return;
        }

        try {
            pipeline.inFlight = {
                requestId,
                peerId,
                source: pipeline.config.source,
                trackId: pipeline.config.trackId,
                timestampMs: now,
            };
            pipeline.process.stdin.write(JSON.stringify(request) + '\n');
            pipeline.process.stdin.write(frame.data);
            pipeline.processedFrames++;
        } catch (err) {
            pipeline.pendingByPeer.delete(peerId);
            pipeline.inFlight = undefined;
            this.log(`Failed to send ${pipeline.config.name} frame to Python: ${err}`, 'error');
        }
    }

    private startPython(pipeline: PipelineState): void {
        const { pythonCommand, scriptPath } = pipeline.config;

        if (!scriptPath) {
            pipeline.config.mode = 'disabled';
            this.log(`${pipeline.config.name} has no scriptPath; disabling pipeline.`, 'warning');
            return;
        }

        this.log(`Launching ${pipeline.config.name}: ${pythonCommand} ${scriptPath}`);
        pipeline.process = spawn(pythonCommand, [scriptPath], {
            stdio: ['pipe', 'pipe', 'pipe'],
        });

        pipeline.process.stdout.on('data', (data: Buffer) => this.handlePythonStdout(pipeline, data));
        pipeline.process.stderr.on('data', (data: Buffer) => {
            const msg = data.toString().trim();
            if (msg.length > 0) {
                this.log(`${pipeline.config.name}: ${msg}`, 'warning');
            }
        });
        pipeline.process.on('error', (err) => {
            this.log(`${pipeline.config.name} process error: ${err}`, 'error');
        });
        pipeline.process.on('close', (code) => {
            this.log(`${pipeline.config.name} exited with code ${code}`, code === 0 ? 'info' : 'error');
            pipeline.process = undefined;
            pipeline.inFlight = undefined;
            pipeline.pendingByPeer.clear();
        });
    }

    private handlePythonStdout(pipeline: PipelineState, data: Buffer): void {
        pipeline.stdoutBuffer += data.toString();

        let newlineIdx: number;
        while ((newlineIdx = pipeline.stdoutBuffer.indexOf('\n')) !== -1) {
            const line = pipeline.stdoutBuffer.slice(0, newlineIdx).trim();
            pipeline.stdoutBuffer = pipeline.stdoutBuffer.slice(newlineIdx + 1);

            if (!line) {
                continue;
            }

            let response: PythonResponse;
            try {
                response = JSON.parse(line) as PythonResponse;
            } catch {
                this.log(`Ignoring non-JSON ${pipeline.config.name} output: ${line}`, 'warning');
                continue;
            }

            const request = pipeline.inFlight;
            const requestId = response.requestId ?? request?.requestId ?? crypto.randomUUID();
            const peerId = request?.peerId ?? String(response.peerId ?? '');
            const timestampMs = request?.timestampMs ?? Date.now();
            const source = request?.source ?? response.source ?? pipeline.config.source;
            const trackId = request?.trackId ?? response.trackId ?? pipeline.config.trackId;

            this.publishResult({
                ...response,
                requestId,
                peerId,
                source,
                trackId,
                timestampMs,
                polygons: this.normalizePolygons(response),
            });

            if (request) {
                pipeline.pendingByPeer.delete(request.peerId);
                pipeline.inFlight = undefined;
                this.tryDispatch(pipeline, request.peerId);
            } else {
                pipeline.inFlight = undefined;
            }
        }
    }

    private normalizePolygons(response: PythonResponse): PolygonResult[] {
        if (Array.isArray(response.polygons)) {
            return response.polygons
                .map((polygon) => this.normalizePolygon(polygon))
                .filter((polygon): polygon is PolygonResult => polygon !== undefined);
        }

        if (Array.isArray(response.polygon)) {
            const points = this.normalizePoints(response.polygon);
            return points.length >= 3
                ? [{
                    label: response.label,
                    confidence: response.confidence,
                    points,
                }]
                : [];
        }

        return [];
    }

    private normalizePolygon(value: unknown): PolygonResult | undefined {
        if (Array.isArray(value)) {
            const points = this.normalizePoints(value);
            return points.length >= 3 ? { points } : undefined;
        }

        if (!value || typeof value !== 'object') {
            return undefined;
        }

        const obj = value as {
            label?: string;
            confidence?: number;
            points?: unknown[];
            polygon?: unknown[];
        };
        const points = this.normalizePoints(obj.points ?? obj.polygon ?? []);

        return points.length >= 3
            ? {
                label: obj.label,
                confidence: obj.confidence,
                points,
            }
            : undefined;
    }

    private normalizePoints(points: unknown[]): NormalizedPoint[] {
        return points
            .map((point) => {
                if (Array.isArray(point) && point.length >= 2) {
                    return {
                        x: Number(point[0]),
                        y: Number(point[1]),
                    };
                }

                if (point && typeof point === 'object') {
                    const obj = point as { x?: unknown; y?: unknown };
                    return {
                        x: Number(obj.x),
                        y: Number(obj.y),
                    };
                }

                return undefined;
            })
            .filter((point): point is NormalizedPoint =>
                point !== undefined &&
                Number.isFinite(point.x) &&
                Number.isFinite(point.y),
            )
            .map((point) => ({
                x: Math.min(1, Math.max(0, point.x)),
                y: Math.min(1, Math.max(0, point.y)),
            }));
    }

    private publishResult(result: {
        requestId: string;
        peerId: string;
        source: string;
        trackId: string;
        timestampMs: number;
        polygons: PolygonResult[];
        [key: string]: unknown;
    }): void {
        const processedAtMs = Date.now();
        const payload = {
            ...result,
            processedAtMs,
            latencyMs: Math.max(0, processedAtMs - result.timestampMs),
        };

        this.scene.send(new NetworkId(this.resultNetworkId), {
            data: JSON.stringify(payload),
        });

        this.log(
            `Result ${payload.source}/${payload.trackId} ${payload.requestId} -> ` +
            `${payload.peerId.slice(0, 8)} polygons=${payload.polygons.length} ` +
            `latency=${payload.latencyMs}ms`,
        );
    }

    private dummyPolygon(): NormalizedPoint[] {
        return [
            { x: 0.25, y: 0.25 },
            { x: 0.75, y: 0.25 },
            { x: 0.75, y: 0.75 },
            { x: 0.25, y: 0.75 },
        ];
    }

    private logStats(): void {
        const now = Date.now();
        if (now - this.lastStatsAtMs < 5000) {
            return;
        }

        const elapsedSec = Math.max((now - this.statsStartedAtMs) / 1000, 0.001);
        const parts = this.pipelines.map((pipeline) =>
            `${pipeline.config.source}: received=${pipeline.receivedFrames}, ` +
            `processed=${pipeline.processedFrames}, dropped=${pipeline.droppedFrames}, ` +
            `avg=${(pipeline.processedFrames / elapsedSec).toFixed(1)} fps, ` +
            `inFlight=${pipeline.inFlight ? pipeline.inFlight.requestId : 'none'}, ` +
            `previewFrames=${pipeline.preview?.frameCount ?? 0}, ` +
            `previewDrops=${pipeline.preview?.dropCount ?? 0}, ` +
            `previewBackpressure=${pipeline.preview?.backpressureCount ?? 0}`,
        );

        this.log(`Bridge stats: ${parts.join(' | ')}`);
        this.lastStatsAtMs = now;
    }
}

export { Sam2Bridge };

if (fileURLToPath(import.meta.url) === path.resolve(process.argv[1])) {
    const configPath = './config.json';
    const __dirname = path.dirname(fileURLToPath(import.meta.url));
    const absConfigPath = path.resolve(__dirname, configPath);
    const app = new Sam2Bridge(absConfigPath);
    app.start();
}
