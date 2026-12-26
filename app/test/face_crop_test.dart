import 'dart:typed_data';
import 'dart:ui';

import 'package:child_emotion_demo/face_crop.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  const width = 100, height = 80, stride = width * 4 + 16;

  Uint8List frame(List<int> Function(int x, int y) bgr) {
    final bytes = Uint8List(stride * height)..fillRange(0, stride * height, 7);
    for (var y = 0; y < height; y++) {
      for (var x = 0; x < width; x++) {
        bytes.setRange(y * stride + x * 4, y * stride + x * 4 + 3, bgr(x, y));
      }
    }
    return bytes;
  }

  Float32List crop(Uint8List f, Rect face) => cropFaceToGray(
    f,
    width: width,
    height: height,
    bytesPerRow: stride,
    face: face,
  );

  test('uses BGR order and ignores row padding', () {
    final red = crop(
      frame((x, y) => [0, 0, 255]),
      const Rect.fromLTWH(0, 0, 1, 1),
    );
    expect(red.length, modelSize * modelSize);
    for (final v in red) {
      expect(v, closeTo(0.299 * 255, 0.01));
    }
  });

  test('crops the requested region, not mirrored or flipped', () {
    // Only the top-left quadrant of the face box is white.
    final f = frame((x, y) => x < 50 && y < 40 ? [255, 255, 255] : [0, 0, 0]);
    final out = crop(f, const Rect.fromLTWH(0.3, 0.25, 0.4, 0.5));
    expect(out[0], closeTo(255, 0.01));
    expect(out[modelSize - 1], 0);
    expect(out[(modelSize - 1) * modelSize], 0);
  });

  test('face box past the frame edge does not crash', () {
    final f = frame((x, y) => [50, 50, 50]);
    final out = crop(f, const Rect.fromLTWH(-0.2, 0.8, 0.5, 0.5));
    expect(out.every((v) => (v - 50).abs() < 0.01), isTrue);
  });
}
