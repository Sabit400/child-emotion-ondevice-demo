import 'package:flutter/services.dart';

/// Finds the largest face using Apple's on-device Vision framework
/// (see ios/Runner/FaceDetector.swift).
class FaceDetector {
  static const _channel = MethodChannel('child_emotion_demo/face_detector');

  /// Returns a normalized (0-1), top-left-origin box, or null if no face.
  Future<Rect?> detect(
    Uint8List bgra, {
    required int width,
    required int height,
    required int bytesPerRow,
  }) async {
    final box = await _channel.invokeListMethod<double>('detect', {
      'bytes': bgra,
      'width': width,
      'height': height,
      'bytesPerRow': bytesPerRow,
    });
    if (box == null) return null;
    return Rect.fromLTWH(box[0], box[1], box[2], box[3]);
  }
}
