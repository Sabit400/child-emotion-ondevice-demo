import 'dart:typed_data';

import 'package:flutter/services.dart';
import 'package:flutter_litert/flutter_litert.dart';

import 'face_crop.dart';

class EmotionResult {
  const EmotionResult(this.label, this.confidence);
  final String label;
  final double confidence;
}

/// Runs the TFLite CNN on the phone.
class EmotionClassifier {
  EmotionClassifier._(this._interpreter, this._labels, this.isTrained);

  static const trainedAsset = 'assets/emotion_model.tflite';
  static const untrainedAsset = 'assets/demo_untrained.tflite';

  final Interpreter _interpreter;
  final List<String> _labels;

  /// False for the random-weight demo model, whose output is meaningless.
  final bool isTrained;

  /// Loads the trained model if bundled, else the untrained demo model.
  /// Returns null when neither file is bundled.
  static Future<EmotionClassifier?> load() async {
    final manifest = await AssetManifest.loadFromAssetBundle(rootBundle);
    final assets = manifest.listAssets();
    final trained = assets.contains(trainedAsset);
    if (!trained && !assets.contains(untrainedAsset)) return null;
    final data = await rootBundle.load(trained ? trainedAsset : untrainedAsset);
    final labels = (await rootBundle.loadString('assets/labels.txt'))
        .split('\n')
        .map((line) => line.trim())
        .where((line) => line.isNotEmpty)
        .toList();
    final interpreter = Interpreter.fromBuffer(
      data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
    );
    final outputs = interpreter.getOutputTensor(0).shape.last;
    if (outputs != labels.length) {
      interpreter.close();
      throw StateError('Model has $outputs outputs, labels: ${labels.length}');
    }
    return EmotionClassifier._(interpreter, labels, trained);
  }

  EmotionResult classify(Float32List gray) {
    final input = gray.reshape([1, modelSize, modelSize, 1]);
    final output = [List<double>.filled(_labels.length, 0)];
    _interpreter.run(input, output);
    final scores = output[0];
    var best = 0;
    for (var i = 1; i < scores.length; i++) {
      if (scores[i] > scores[best]) best = i;
    }
    return EmotionResult(_labels[best], scores[best]);
  }

  void close() => _interpreter.close();
}
