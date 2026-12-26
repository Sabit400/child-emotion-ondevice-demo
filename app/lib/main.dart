import 'dart:async';

import 'package:camera/camera.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';

import 'emotion_classifier.dart';
import 'face_crop.dart';
import 'face_detector.dart';
import 'latency_run.dart';

void main() => runApp(const EmotionApp());

class EmotionApp extends StatelessWidget {
  const EmotionApp({super.key});

  @override
  Widget build(BuildContext context) => MaterialApp(
    title: 'Emotion demo',
    debugShowCheckedModeBanner: false,
    theme: ThemeData.dark(useMaterial3: true),
    home: const DemoPage(),
  );
}

class DemoPage extends StatefulWidget {
  const DemoPage({super.key});

  @override
  State<DemoPage> createState() => _DemoPageState();
}

class _DemoPageState extends State<DemoPage> with WidgetsBindingObserver {
  final _detector = FaceDetector();
  EmotionClassifier? _classifier;
  CameraController? _camera;
  bool _loading = true;
  bool _opening = false;
  bool _busy = false;
  String? _problem;
  String _status = 'Starting...';
  Rect? _face;
  double? _latencyMs;
  LatencyRun? _run;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    unawaited(_start());
  }

  Future<void> _start() async {
    try {
      _classifier = await EmotionClassifier.load();
    } catch (e) {
      _problem = 'Model failed to load: $e';
    }
    if (!mounted) return;
    setState(() => _loading = false);
    if (_classifier != null) await _openCamera();
  }

  Future<void> _openCamera() async {
    if (_opening || _camera != null) return;
    _opening = true;
    CameraController? controller;
    try {
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        _problem = 'No camera on this device (normal in the iOS Simulator).';
        return;
      }
      controller = CameraController(
        cameras.firstWhere(
          (c) => c.lensDirection == CameraLensDirection.front,
          orElse: () => cameras.first,
        ),
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: ImageFormatGroup.bgra8888,
      );
      await controller.initialize();
      await controller.startImageStream(_onFrame);
      if (!mounted) {
        await controller.dispose();
        return;
      }
      _camera = controller;
      _problem = null;
    } on CameraException catch (e) {
      await controller?.dispose();
      _problem = 'Camera unavailable: ${e.description ?? e.code}';
    } finally {
      _opening = false;
      if (mounted) setState(() {});
    }
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state == AppLifecycleState.paused) {
      final camera = _camera;
      if (camera == null) return;
      setState(() {
        _camera = null;
        _face = null;
      });
      unawaited(camera.dispose());
    } else if (state == AppLifecycleState.resumed && _classifier != null) {
      unawaited(_openCamera());
    }
  }

  /// Frames arriving while one is being processed are dropped, not queued.
  Future<void> _onFrame(CameraImage image) async {
    if (_busy || !mounted) return;
    _busy = true;
    try {
      final plane = image.planes.first;
      await _process(
        plane.bytes,
        width: image.width,
        height: image.height,
        bytesPerRow: plane.bytesPerRow,
      );
    } catch (e) {
      if (mounted) setState(() => _status = 'Error: $e');
    } finally {
      _busy = false;
    }
  }

  /// Face detection -> crop -> CNN. The frame stays in memory only.
  Future<void> _process(
    Uint8List bgra, {
    required int width,
    required int height,
    required int bytesPerRow,
  }) async {
    final watch = Stopwatch()..start();
    final face = await _detector.detect(
      bgra,
      width: width,
      height: height,
      bytesPerRow: bytesPerRow,
    );
    EmotionResult? result;
    if (face != null) {
      result = _classifier!.classify(
        cropFaceToGray(
          bgra,
          width: width,
          height: height,
          bytesPerRow: bytesPerRow,
          face: face,
        ),
      );
    }
    watch.stop();
    if (!mounted) return;
    final run = _run;
    if (run != null && !run.isDone && face != null) {
      run.add(watch.elapsedMicroseconds / 1000);
      if (run.isDone) debugPrint('LATENCY $_buildMode ${run.summary}');
    }
    setState(() {
      _face = face;
      _latencyMs = watch.elapsedMicroseconds / 1000;
      _status = result == null
          ? 'No face detected'
          : '${result.label}  ${(result.confidence * 100).toStringAsFixed(0)}%';
    });
  }

  static const _buildMode = kReleaseMode
      ? 'release'
      : kProfileMode
      ? 'profile'
      : 'debug';

  String get _runText {
    final run = _run;
    if (run == null) return '';
    if (run.isDone) return '$_buildMode build: ${run.summary}';
    return 'Measuring ${run.count}/${run.target}: keep your face in view';
  }

  /// Checks each stage on a generated gradient; there is no face in it.
  Future<void> _selfTest() async {
    const width = 480, height = 640;
    final frame = Uint8List(width * height * 4);
    for (var i = 0; i < width * height; i++) {
      final v = (i % width) * 255 ~/ width;
      frame.fillRange(i * 4, i * 4 + 3, v);
      frame[i * 4 + 3] = 255;
    }
    String detector;
    try {
      final face = await _detector.detect(
        frame,
        width: width,
        height: height,
        bytesPerRow: width * 4,
      );
      detector = face == null ? 'ran, no face (expected)' : 'unexpected face';
    } catch (e) {
      detector = 'FAILED: $e';
    }
    String cnn;
    try {
      final result = _classifier!.classify(
        cropFaceToGray(
          frame,
          width: width,
          height: height,
          bytesPerRow: width * 4,
          face: const Rect.fromLTWH(0.25, 0.25, 0.5, 0.375),
        ),
      );
      cnn = 'ran, output "${result.label}" (meaningless)';
    } catch (e) {
      cnn = 'FAILED: $e';
    }
    if (!mounted) return;
    setState(() => _status = 'Face detector: $detector\nCNN: $cnn');
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    unawaited(_camera?.dispose());
    _classifier?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final classifier = _classifier;
    return Scaffold(
      appBar: AppBar(title: const Text('On-device emotion demo')),
      body: SafeArea(
        child: Column(
          children: [
            if (classifier != null && !classifier.isTrained)
              Container(
                width: double.infinity,
                color: Colors.orange.shade900,
                padding: const EdgeInsets.all(12),
                child: const Text(
                  'UNTRAINED DEMO MODEL: labels are random, not predictions.',
                  textAlign: TextAlign.center,
                ),
              ),
            Expanded(child: Center(child: _body())),
            const Padding(
              padding: EdgeInsets.all(12),
              child: Text(
                'Research prototype. Not a clinical or diagnostic tool. '
                'Frames are not saved or sent.',
                textAlign: TextAlign.center,
                style: TextStyle(fontSize: 12, color: Colors.white70),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _body() {
    if (_loading) return const CircularProgressIndicator();
    final camera = _camera;
    if (camera != null) return _cameraView(camera);
    if (_classifier == null) {
      return Padding(
        padding: const EdgeInsets.all(24),
        child: Text(
          _problem ?? 'No model bundled. See README to add one.',
          textAlign: TextAlign.center,
        ),
      );
    }
    return Padding(
      padding: const EdgeInsets.all(24),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Text(_problem ?? 'Opening camera...', textAlign: TextAlign.center),
          const SizedBox(height: 24),
          FilledButton(
            onPressed: _selfTest,
            child: const Text('Run self-test (no face)'),
          ),
          const SizedBox(height: 24),
          Text(_status, textAlign: TextAlign.center),
        ],
      ),
    );
  }

  Widget _cameraView(CameraController camera) {
    final face = _face;
    final latency = _latencyMs;
    return Column(
      children: [
        Expanded(
          child: Center(
            child: CameraPreview(
              camera,
              child: LayoutBuilder(
                builder: (context, size) => Stack(
                  children: [
                    if (face != null)
                      Positioned(
                        left: face.left * size.maxWidth,
                        top: face.top * size.maxHeight,
                        width: face.width * size.maxWidth,
                        height: face.height * size.maxHeight,
                        child: DecoratedBox(
                          decoration: BoxDecoration(
                            border: Border.all(
                              color: Colors.greenAccent,
                              width: 3,
                            ),
                          ),
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ),
        ),
        const SizedBox(height: 12),
        Text(_status, style: Theme.of(context).textTheme.headlineSmall),
        if (latency != null)
          Text('${latency.toStringAsFixed(1)} ms per processed frame'),
        TextButton(
          onPressed: _run != null && !_run!.isDone
              ? null
              : () => setState(() => _run = LatencyRun()),
          child: const Text('Measure speed'),
        ),
        Text(_runText, textAlign: TextAlign.center),
      ],
    );
  }
}
